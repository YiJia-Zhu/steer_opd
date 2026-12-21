"""Frozen step-one counterfactuals. No rollout, checkpoint write or change to the learner."""
import argparse
import inspect
from pathlib import Path
import time

import torch

from v77_stage import BASE, MODELS, ROOT, bound, read, save
from v77_train import advance, fingerprint
from v77_worker import admitted
from v78_baseline import moments
from v78_influence import describe
from v78_report import verify_support
from v78_stage import outcome


def check_optimizer(expected):
    """Old workers may register fewer experiments. Require identical AdamW source."""
    import v77_train
    current = Path(v77_train.__file__)
    if fingerprint(current) == expected:
        return
    for archive in ("src", "src_transfer"):
        frozen = BASE/"u78_half"/archive/"v77_train.py"
        if frozen.is_file() and fingerprint(frozen) == expected:
            if inspect.getsource(advance) in frozen.read_text():
                return
    raise ValueError("Unverified optimizer implementation")


def alternatives(flags, batch):
    original, denom = outcome(flags, batch["rows"])
    if denom != batch["denominator"] or not all(
            torch.equal(a, b) for a, b in zip(original, batch["weights"], strict=True)):
        raise ValueError("Original outcome or denominator changed")
    stats = moments(flags, [len(a) for a in original])
    valid = []
    for j, ((q, good, bad), w) in enumerate(zip(flags, original, strict=True)):
        if not (good or bad) and j in batch["support"]:
            raise ValueError("Invalid row in JS support")
        v = 2*(int(good)-stats[q]["valid"]) if good or bad else 0.
        valid.append(torch.full_like(w, v))
    return dict(repeat=original, valid=valid, teacher=[torch.zeros_like(w) for w in original])


@torch.no_grad()
def block(u, grads, lr):
    """Rows are gradients, master displacements and BF16 displacements in identical order."""
    end = [u.clone() for _ in grads]
    for p, g in zip(end, grads, strict=True):
        advance(p, g, lr)
    rounded = [p.bfloat16().float() for p in end]
    origin = u.bfloat16().float()
    changed = torch.stack([(p != origin).sum() for p in rounded] +
                          [(p != rounded[0]).sum() for p in rounded])
    values = torch.stack([*grads, *(p-u for p in end), *(p-origin for p in rounded)]).double()
    return values @ values.T, changed, rounded[0]


def summarize(matrix, counts):
    labels = ("archived", "repeat", "valid", "teacher")
    if matrix.shape != (12, 12) or counts.shape != (8,) or not torch.isfinite(matrix).all():
        raise ValueError("Bad accumulated moments")
    out = {}
    for i, kind in enumerate(("gradient", "master", "actor")):
        j = i*4
        out[kind] = {label: describe(float(matrix[j, j]), float(matrix[j, j+k]), float(matrix[j+k, j+k]))
                     for k, label in enumerate(labels) if k}
    out["changed"] = dict(zip(labels, counts[:4].tolist(), strict=True))
    out["different"] = dict(zip(labels, counts[4:].tolist(), strict=True))
    # Decompose the two paired gradients measured in this replay. Subtraction includes
    # roundoff and nondeterminism, which can be compared to the archived/repeat gap.
    for kind, start in (("master", 4), ("actor", 8)):
        slope = -matrix[:4, start:start+4]
        out[kind+"_descent"] = dict(valid_G=(slope[2]-slope[3]).tolist(),
                                    missing=(slope[1]-slope[2]).tolist(), js_half=slope[3].tolist())
    return out


@torch.no_grad()
def compare(model, directory, gradients, lr):
    from safetensors import safe_open
    index = directory/"model.safetensors.index.json"
    shards = read(index)["weight_map"] if index.exists() else {}
    matrix = torch.zeros((12, 12), dtype=torch.double, device="cuda")
    counts = torch.zeros(8, dtype=torch.long, device="cuda")
    if any(g.keys() != dict(model.named_parameters()).keys() for g in gradients):
        raise ValueError("Parameters changed")
    for name, p in model.named_parameters():
        with safe_open(directory/shards.get(name, "model.safetensors"), framework="pt") as f:
            arrays = (p, *(g[name] for g in gradients), f.get_tensor(name))
            if any(a.shape != p.shape for a in arrays):
                raise ValueError(name)
            for u, *gs, ref in zip(*(a.flatten().split(1 << 20) for a in arrays), strict=True):
                dots, delta, actual = block(u, [g.cuda() for g in gs], lr)
                if not torch.equal(actual, ref.cuda().float()):
                    raise ValueError(f"Archived update differs at {name}")
                matrix += dots
                counts += delta
    return summarize(matrix.cpu(), counts.cpu())


def measure(key, fraction):
    from actor_linear_backward import configure_actor_rope
    from transformers import AutoModelForCausalLM
    from steer_opd.checkpoint_identity import checkpoint_content_id
    import v78_shared_loss
    d = BASE/key/"u78_half"
    path = ROOT/"assets/models"/MODELS[key]
    ref = bound(d/"step1.pt", d/"update1.json", checkpoint_content_id(path))
    verify_support(ref, d, 1)
    batch = torch.load(d/"step1.pt", weights_only=True, map_location="cpu")
    assert batch["arm"] == ref["arm"] == "u78_half" and batch["step"] == ref["step"] == 1
    assert batch["lr"] == ref["lr"] and batch["denominator"] == ref["denominator"]
    assert batch["support_sources"] == ref["support_sources"] and 0 < ref["norm"] < .999
    check_optimizer(ref["optimizer_source"])
    assert checkpoint_content_id(d/"model1") == ref["updated_model"]
    assert fingerprint(d/"gradient1.pt") == ref["gradient_sha256"]
    assert fingerprint(d.parent/"grades1.json") == batch["grades"]
    variants = alternatives(read(d.parent/"grades1.json")["flags"], batch)
    gradients = [torch.load(d/"gradient1.pt", map_location="cpu", weights_only=True, mmap=True)]
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == ref["gpu"]
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, device_map="cuda:0", local_files_only=True,
        attn_implementation="flash_attention_2")
    configure_actor_rope(model)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    runs = {}
    for name, weights in variants.items():
        start = time.monotonic()
        v78_shared_loss.backward(model, batch["rows"], weights, batch["denominator"],
                                 batch["support"], criterion="js_half")
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
        if not 0 < norm < .999:
            raise ValueError("Need unclipped, nonzero gradients")
        gradients.append({n: p.grad.detach().cpu() for n, p in model.named_parameters()})
        runs[name] = dict(norm=norm, seconds=time.monotonic()-start)
        print(name, runs[name], flush=True)
    model.zero_grad(set_to_none=True)
    results = compare(model, d/"model1", gradients, batch["lr"])
    return dict(binding=ref["binding"], gradient=ref["gradient_sha256"], gpu=ref["gpu"],
                updated_model=ref["updated_model"], worker=fingerprint(Path(__file__)),
                runs=runs, results=results, peak_gib=torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key", choices=MODELS)
    ap.add_argument("--fraction", default=.32, type=float)
    args = ap.parse_args()
    output = BASE/args.key/"u78_half/centering1.json"
    if output.exists():
        raise FileExistsError(output)
    with admitted(args.fraction) as job:
        record = measure(args.key, args.fraction)
        save(output, dict(record, job=job))
        print(record)

"""Compare deleting entire training questions without changing the actual training run."""
import argparse
from collections import defaultdict
import inspect
import json
import math
from pathlib import Path
import time

import torch

from v77_train import advance, fingerprint
from v77_worker import admitted


def cases(flags, rows):
    grouped = defaultdict(list)
    for i, (q, good, bad) in enumerate(flags):
        if good and bad:
            raise ValueError("Conflicting result")
        grouped[q].append(i)
    if len(flags) != len(rows) or any(len(ii) != 4 for ii in grouped.values()):
        raise ValueError("Invalid batch")
    mixed = []
    for q, ii in grouped.items():
        if sum(flags[i][1] for i in ii) == sum(flags[i][2] for i in ii) == 2:
            mixed.append((sum(len(rows[i]["token_ids"]) for i in ii), q, ii))
    if len(mixed) < 3:
        raise ValueError("Need distinct long and median matched groups")
    mixed.sort()
    return {"long": mixed[-1], "median": mixed[(len(mixed)-1)//2]}


def describe(xx, xy, yy):
    if not (xx > 0 and yy > 0 and xy*xy <= xx*yy*(1+1e-9)):
        raise ValueError("Invalid Gram matrix")
    return dict(full=math.sqrt(xx), without=math.sqrt(yy), cosine=xy/math.sqrt(xx*yy),
                relative=math.sqrt(max(0., (xx+yy-2*xy)/xx)), projection=(xx-xy)/xx)


def gram(x, y):
    a, b = x.double(), y.double()
    return torch.stack((a @ a, a @ b, b @ b))


@torch.no_grad()
def compare(model, full, first, lr):
    """Both gradients are already clipped independently. Never mutate the master."""
    sums = torch.zeros((3, 3), device=next(model.parameters()).device, dtype=torch.float64)
    changes = torch.zeros(3, device=sums.device, dtype=torch.int64)
    for name, p in model.named_parameters():
        arrays = (p, full[name], p.grad, first[name])
        if any(t.shape != p.shape or t.dtype != torch.float32 for t in arrays):
            raise ValueError(name)
        for u, a, b, g1 in zip(*(t.flatten().split(1 << 21) for t in arrays), strict=True):
            a, g1 = a.to(u.device), g1.to(u.device)
            sums[0] += gram(a, b)
            x, y = u.clone(), u.clone()
            advance(x, a, lr, g1)
            advance(y, b, lr, g1)
            sums[1] += gram(x-u, y-u)
            start, end, other = (t.bfloat16().float() for t in (u, x, y))
            sums[2] += gram(end-start, other-start)
            changes += torch.stack(((end != start).sum(), (other != start).sum(), (end != other).sum()))
    return dict(zip(("gradient", "master_motion", "actor_motion"),
                    (describe(*v) for v in sums.tolist()), strict=True), changed_counts=changes.tolist())


@torch.no_grad()
def actor_replay(model, directory, first, lr):
    from safetensors import safe_open
    index = directory/"model.safetensors.index.json"
    shards = json.loads(index.read_text())["weight_map"] if index.exists() else {}
    sums = torch.zeros(3, device="cuda", dtype=torch.float64)
    mismatch = torch.zeros((), device="cuda", dtype=torch.int64)
    for name, p in model.named_parameters():
        with safe_open(directory/shards.get(name, "model.safetensors"), framework="pt") as reader:
            arrays = (p, p.grad, first[name], reader.get_tensor(name))
            for u, g, g1, orig in zip(*(t.flatten().split(1 << 21) for t in arrays), strict=True):
                v = u.clone()
                advance(v, g, lr, g1)
                base, replay, actual = u.bfloat16().float(), v.bfloat16().float(), orig.cuda().float()
                sums += gram(actual-base, replay-base)
                mismatch += (actual != replay).sum()
    return dict(**describe(*sums.tolist()), changed=int(mismatch))


def measure(folder, path, fraction):
    from actor_linear_backward import configure_actor_rope
    from rt_core.ckpt_hash import checkpoint_content_id
    from transformers import AutoModelForCausalLM
    from v7_gradient import backward

    packet = folder / "step2.pt"
    task = torch.load(packet, map_location="cpu", weights_only=True)
    identity = checkpoint_content_id(path)
    assert task["step"] == 2 and task["arm"] == "u77_hint" and torch.cuda.device_count() == 1
    assert identity in task["originals"] and checkpoint_content_id(folder/"model1") == task["parent"]
    assert fingerprint(folder/"gradient1.pt") == task["first_grad"]
    assert fingerprint(folder/"grades2.json") == task["grades"]
    rows, weights = task["rows"], task["weights"]
    groups = cases(json.loads((folder/"grades2.json").read_text())["flags"], rows)
    ref = json.loads((folder/"update2.json").read_text())
    assert fingerprint(packet) == ref["binding"] and ref["model"] == identity
    assert ref["updated_model"] == checkpoint_content_id(folder/"model2")
    assert ref["backward_source"] == fingerprint(Path(backward.__code__.co_filename))
    assert ref["optimizer_source"] == fingerprint(Path(inspect.unwrap(advance).__code__.co_filename))
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, device_map="cuda:0", local_files_only=True,
        attn_implementation="flash_attention_2")
    configure_actor_rope(model)
    first = torch.load(folder/"gradient1.pt", map_location="cpu", weights_only=True, mmap=True)
    for name, p in model.named_parameters():
        advance(p, first[name], task["lr"])
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def compute(excluded):
        active = [(r, w) for i, (r, w) in enumerate(zip(rows, weights, strict=True)) if i not in excluded]
        backward(model, *zip(*active), task["denominator"])
        return float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))

    started = time.monotonic()
    norm = compute([])
    if not math.isclose(norm, ref["norm"], rel_tol=1e-3):
        raise ValueError(("Cannot reproduce update", norm, ref["norm"]))
    replay = actor_replay(model, folder/"model2", first, task["lr"])
    print("Official versus replay", replay, flush=True)
    full = {n: p.grad.detach().cpu() for n, p in model.named_parameters()}
    print("Full", norm, groups, flush=True)
    comparisons = {}
    for key, (tokens, q, ids) in {"repeat": (0, None, []), **groups}.items():
        after = compute(ids)
        result = compare(model, full, first, task["lr"])
        comparisons[key] = dict(question=q, indices=ids, tokens=tokens, raw_norm=after, **result)
        print(key, comparisons[key], flush=True)
    return dict(binding=ref["binding"], model=identity, parent=task["parent"], gradient=task["first_grad"],
                worker=fingerprint(Path(__file__)), denominator=task["denominator"], raw_norm=norm,
                seconds=time.monotonic()-started, comparisons=comparisons, replay=replay,
                peak_gib=torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--fraction", type=float, default=.9)
    opts = parser.parse_args()
    out = opts.folder / "influence2.json"
    if out.exists():
        raise FileExistsError(out)
    with admitted(opts.fraction) as job:
        result = measure(opts.folder, opts.model, opts.fraction)
        tmp = out.with_suffix(".part")
        tmp.write_text(json.dumps(dict(result, job=job), allow_nan=False))
        tmp.replace(out)

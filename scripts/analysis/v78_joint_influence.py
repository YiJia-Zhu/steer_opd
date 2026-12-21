"""Replay Granite without saving checkpoints. Apply deletions to batch two only."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch
import v77_train
import v78_shared_loss
from v77_worker import admitted
from v77_train import advance, fingerprint, gradient_products
from v78_influence import compare, describe


def selected(flags, weights):
    grouped = defaultdict(list)
    if len(flags) != len(weights):
        raise ValueError("Missing verdict")
    for i, (q, pos, neg) in enumerate(flags):
        if (pos and neg) or (not pos and not neg and weights[i].any()):
            raise ValueError("Invalid reward")
        grouped[q].append(i)
    mixed = []
    for q, ids in grouped.items():
        if len(ids) != 4:
            raise ValueError("Incomplete group")
        if any(flags[i][1] for i in ids) and any(flags[i][2] for i in ids):
            tokens = sum(len(weights[i]) for i in ids if any(flags[i][1:]))
            energy = sum(float(weights[i].double().square().sum()) for i in ids)
            mixed.append((tokens, q, ids, energy))
    mixed.sort()
    if len(mixed) < 3:
        raise ValueError("Too few controls")
    return {"long": mixed[-1], "median": mixed[(len(mixed)-1)//2]}


def removed(task, ids, reward_only):
    weights = [torch.zeros_like(w) if i in ids else w for i, w in enumerate(task["weights"])]
    support = {i: col for i, col in task["support"].items() if reward_only or i not in ids}
    return weights, support


@torch.no_grad()
def align_rounding(master, ref):
    """Keep all matching master values. Only replace entries outside the stored BF16 cell."""
    if master.dtype != torch.float32 or ref.dtype != torch.bfloat16 or master.shape != ref.shape:
        raise ValueError("Invalid replay dtype or shape")
    restored = ref.to(master.device)
    mismatch = master.bfloat16() != restored
    master.copy_(torch.where(mismatch, restored.float(), master))
    assert torch.equal(master.bfloat16(), restored)
    return int(mismatch.sum())


@torch.no_grad()
def replay(model, directory, original, lr, first=None, *, frozen=False):
    """Compare every parameter to the archived BF16 tensor. Only step one advances the master."""
    params = dict(model.named_parameters())
    mismatch = 0
    with ZipFile(directory/"model.bf16delta.zip") as archive:
        header = archive.read("header")
        digest = hashlib.sha256(header)
        keys = json.loads(header[8:])
        keys.pop("__metadata__", None)
        assert params.keys() == keys.keys() == original.keys()
        for name in sorted(keys, key=lambda k: keys[k]["data_offsets"][0]):
            p = params[name]
            content = archive.read(name)
            raw = np.frombuffer(content, dtype=np.uint8) ^ original[name].view(torch.uint8).numpy().reshape(-1)
            digest.update(raw)
            ref = torch.from_numpy(raw).view(torch.bfloat16).view(p.shape)
            if frozen:
                p.copy_(ref)
                assert torch.equal(p.cpu(), ref.float())
            else:
                v = p if first is None else p.detach().clone()
                advance(v, p.grad, lr, None if first is None else first[name])
                mismatch += align_rounding(v, ref) if first is None else int((v.bfloat16().cpu() != ref).sum())
        assert digest.hexdigest() == archive.read("sha256").decode()
        assert digest.hexdigest() == (directory/"original.sha256").read_text().split()[0]
    return dict(different=mismatch, realigned=not frozen and first is None, frozen=frozen, sha=digest.hexdigest())


def measure(folder, path, *, frozen=False):
    from rt_core.ckpt_hash import checkpoint_content_id
    from transformers import AutoModelForCausalLM
    from actor_linear_backward import configure_actor_rope

    ident = checkpoint_content_id(path)
    tasks, refs = [], []
    for step in (1, 2):
        packet = folder/f"step{step}.pt"
        task = torch.load(packet, map_location="cpu", weights_only=True)
        ref = json.loads((folder/f"update{step}.json").read_text())
        assert ref["step"] == step == task["step"] and ref["binding"] == fingerprint(packet)
        assert ref["model"] == ident and ident in task["originals"]
        assert ref["arm"] == task["arm"] == "u78_token" and ref["criterion"] == "js"
        assert ref["backward_source"] == fingerprint(Path(v78_shared_loss.__file__))
        assert ref["optimizer_source"] == fingerprint(Path(v77_train.__file__))
        assert ref["lr"] == task["lr"] and ref["support_sources"] == task["support_sources"]
        tasks.append(task)
        refs.append(ref)
    assert tasks[1]["parent"] == refs[0]["updated_model"]
    assert tasks[1]["first_grad"] == refs[0]["gradient_sha256"] == refs[1]["gradient_sha256"]
    assert fingerprint(folder/"grades2.json") == tasks[1]["grades"]
    flags = json.loads((folder/"grades2.json").read_text())["flags"]
    controls = selected(flags, tasks[1]["weights"])
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(.94)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, device_map="cuda:0", local_files_only=True,
        attn_implementation="flash_attention_2")
    configure_actor_rope(model)
    original = {n: p.detach().bfloat16().cpu() for n, p in model.named_parameters()}
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def compute(task, ids=(), reward_only=False):
        w, support = removed(task, ids, reward_only)
        v78_shared_loss.backward(model, task["rows"], w, task["denominator"], support, criterion="js")
        if frozen:
            return float(torch.nn.utils.get_total_norm([p.grad for p in model.parameters()], error_if_nonfinite=True))
        return float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))

    start = time.monotonic()
    norms, checks, first = [], [], None
    if frozen:
        checks.append(replay(model, folder/"model1", original, None, frozen=True))
        task = tasks[1]
        norms.append(compute(task))
        print("Fixed BF16 actor, raw gradient only", norms, checks, flush=True)
    else:
        for step, task in enumerate(tasks, 1):
            norm = compute(task)
            norms.append(norm)
            if abs(norm/refs[step-1]["norm"]-1) > .002:
                raise ValueError(("Replay drift", norm, refs[step-1]["norm"]))
            check = replay(model, folder/f"model{step}", original, task["lr"], first)
            checks.append(check)
            print("Replay", step, norm, check, flush=True)
            if step == 1:
                first = {n: p.grad.detach().cpu() for n, p in model.named_parameters()}
    del original
    full = {n: p.grad.detach().cpu() for n, p in model.named_parameters()}
    result = {}
    for label, (tokens, q, ids, energy) in {"repeat": (0, None, [], 0.), **controls}.items():
        for only in ((False, True) if ids else (False,)):
            norm = compute(task, ids, only)
            diff = (dict(gradient=describe(*gradient_products(model, full))) if frozen else
                    compare(model, full, first, task["lr"]))
            key = label+("_reward" if only else "")
            result[key] = dict(question=q, ids=ids, tokens=tokens, energy=energy, norm=norm, **diff)
            print(key, result[key], flush=True)
    return dict(bindings=[r["binding"] for r in refs], worker=fingerprint(Path(__file__)),
                seconds=time.monotonic()-start, norms=norms, checks=checks, results=result,
                peak_gib=torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    folder = Path("local/v77/granite/u78_token")
    if sys.argv[1:] not in ([], ["--frozen"]):
        raise ValueError("Expected --frozen or no arguments")
    frozen = bool(sys.argv[1:])
    target = folder/("bf16_gradient.json" if frozen else "joint_influence.json")
    assert not target.exists()
    with admitted(.94) as job:
        run = measure(folder, Path.home()/"data/huggingface_models/granite-4.1-3b", frozen=frozen)
        tmp = target.with_suffix(".part")
        tmp.write_text(json.dumps(dict(run, job=job), allow_nan=False))
        tmp.replace(target)

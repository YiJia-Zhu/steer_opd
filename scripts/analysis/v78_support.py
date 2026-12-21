"""Inspect small shared candidate sets at common student/teacher byte boundaries."""
import argparse
from pathlib import Path

import torch

from v77_stage import (BASE, TEACHER, TRAIN, MODELS, ByteLevelCodec, tokenizer, read, sha,
                       prompt_ids, bound, rows_for, activate_verl, SHARED_ARMS)
from v78_support_worker import collect, top_shared as top_shared
from v78_stage import first, shared_outcome


def shared_ids(student, teacher):
    def unique(codec):
        by_bytes = {}
        for i, raw in codec.raw.items():
            if raw and i not in codec.eos and i not in codec.special:
                by_bytes[raw] = i if raw not in by_bytes else None
        return {r: i for r, i in by_bytes.items() if i is not None}
    s, t = unique(student), unique(teacher)
    return torch.tensor(sorted((s[r], t[r]) for r in s.keys() & t.keys()), dtype=torch.long)


def slots(plan, horizon):
    # At any common boundary we can ask about the next token, regardless of the
    # segmentation of the actual rollout AFTER this point.
    starts = [(u["ranges"]["student"][0], u["ranges"]["teacher"][0]) for u in plan["units"]
              if u["valid"] and u["ranges"]["student"][0] < horizon]
    return torch.tensor(starts, dtype=torch.long).reshape(-1, 2)


def batch(k, step, arm="u78_shared"):
    if arm not in SHARED_ARMS or step not in (1, 2):
        raise ValueError((arm, step))
    # All divergence comparisons share exactly the same first-batch scoring files.
    folder = BASE/k/("u78_shared" if step == 1 and arm != "u78_full" else arm)
    if step == 1:
        rows, flags, _, _, _ = first(k)
        path = Path("assets/models")/MODELS[k]
        source = sha(BASE/k/"vanilla/step1.pt")
    else:
        activate_verl()
        rows, _ = rows_for(k, tokenizer(MODELS[k]), arm)
        flags = read(folder/"grades2.json")["flags"]
        path = folder/"model1"
        source = sha(folder/"second.json")
    g, denom = shared_outcome(flags, rows, arm)
    return folder, rows, flags, g, denom, path, source


def prepare(k, step, arm="u78_shared"):
    from steer_opd.checkpoint_identity import checkpoint_content_id
    from steer_opd.compass_alignment import align_response

    folder, rows, flags, _, _, path, source = batch(k, step, arm)
    folder.mkdir(exist_ok=True, parents=True)
    train = {r["id"]: r for r in read(TRAIN)[32*(step-1):32*step]}
    student = ByteLevelCodec(tokenizer(MODELS[k]))
    teacher = ByteLevelCodec(tokenizer(TEACHER))
    identity = (checkpoint_content_id(path) if step == 1 else
                bound(folder/"step1.pt", folder/"update1.json")["updated_model"])
    inputs = {}
    extend = arm == "u78_full" and step == 2 and (folder/"reuse.json").exists()
    if extend:
        from v78_full import reuse
        reuse(k)
    for i, ((q, good, bad), r) in enumerate(zip(flags, rows, strict=True)):
        if not (good or bad):
            continue
        y = r["token_ids"]
        assert y[-1] in student.eos
        plan = align_response(y, student, {"teacher": teacher}, invalid_utf8="mask")
        pos = slots(plan, len(y)-1 if arm == "u78_full" else 8192)
        if extend:
            pos = pos[pos[:, 0] >= 8192]
        if not len(pos):
            continue
        inputs[i] = dict(pos=pos, p=r["prompt_token_ids"], y=y,
                         tp=list(prompt_ids(teacher.tokenizer, train[q]["question"], False)),
                         ty=plan["native_response_ids"]["teacher"][:int(pos[-1, 1])+1])
    prepared = dict(key=k, step=step, source=source, model=identity,
                    vocab=shared_ids(student, teacher), inputs=inputs)
    if arm == "u78_fisher" and step == 2:
        prepared["fisher"] = True
    return folder, path, prepared


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("k", choices=MODELS)
    p.add_argument("--step", type=int, choices=(1, 2), default=1)
    p.add_argument("--arm", choices=SHARED_ARMS, default="u78_shared")
    p.add_argument("--fraction", type=float, default=.25)
    p.add_argument("--prepare-only", action="store_true")
    opts = p.parse_args()
    torch.set_num_threads(2)
    folder, path, prepared = prepare(opts.k, opts.step, opts.arm)
    if opts.prepare_only:
        from steer_opd.resumable_core import atomic_torch
        dest = folder/f"choose{opts.step}.pt"
        assert not dest.exists()
        atomic_torch(dest, prepared)
    else:
        collect(prepared, path, folder, opts.fraction)

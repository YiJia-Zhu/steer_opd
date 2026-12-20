"""Audit the sign and mass of external corrections on the frozen V7.7 rollouts."""
import argparse
import csv
from pathlib import Path

import torch

from v77_context import diagnostics, load
from v77_stage import BASE, MODELS, TEACHER, ByteLevelCodec, read, sha, tokenizer
from steer_opd.training.losses import training_alignment


def totals(scores):
    x = torch.cat(scores).double()
    positive, negative = float(x.clamp_min(0).sum()), float(-x.clamp_max(0).sum())
    return dict(tokens=x.numel(), positive=positive, negative=negative,
                ratio=negative/positive if positive else None)


def first_batch(k, teacher, *, caps=False):
    folder = BASE / k
    flags = read(folder / "grades1.json")["flags"]
    arms = ("surprisal", "readcap") if caps else ("difficulty", "neutral")
    baseline, first, second = [load(folder / a / "step1.pt") for a in ("grpo", *arms)]
    assert baseline["rows"] == first["rows"] == second["rows"]
    assert baseline["grades"] == first["grades"] == second["grades"] == sha(folder / "grades1.json")
    assert first["denominator"] == second["denominator"]
    if caps:
        assert all(bad or torch.equal(a, b) for (_, _, bad), a, b in
                   zip(flags, first["weights"], second["weights"], strict=True))
    solved = {q for q, good, _ in flags if good}
    student = ByteLevelCodec(tokenizer(MODELS[k]))
    masks, single, groups = [], {}, []
    for i, ((q, good, bad), r) in enumerate(zip(flags, baseline["rows"], strict=True)):
        y = r["token_ids"]
        masks.append(torch.full((len(y),), bad, dtype=torch.bool))
        group = "solved_correct" if good else "solved_wrong" if q in solved else "unsolved"
        groups.append(group if bad or (good and baseline["weights"][i].any()) else None)
        if groups[-1] is None:
            continue
        assert y[-1] in student.eos
        plan = training_alignment(y, student, teacher, sampled_stop_id=y[-1])
        keep = torch.zeros(len(y), dtype=torch.bool)
        for unit in plan["units"]:
            a, b = unit["ranges"]["student"]
            c, d = unit["ranges"]["teacher"]
            if unit["valid"] and b == a+1 and d == c+1 and 10 <= a < len(y)-1:
                keep[a] = True
        single[i] = keep
    for arm, data in zip(arms, (first, second), strict=True):
        assert data["arm"] == arm
        corr = [x-y for x, y in zip(data["weights"], baseline["weights"], strict=True)]
        assert all(x[-1] == 0 and (group is not None or not x.any())
                   for group, x in zip(groups, corr, strict=True))
        if arm == "neutral":
            assert all(abs(float(x.double().mean())) < 1e-6 for x in corr)
        for group in ("solved_correct", "solved_wrong", "unsolved"):
            idx = [i for i, v in enumerate(groups) if v == group]
            full = totals([corr[i][:-1] for i in idx])
            paired = totals([corr[i][single[i]] for i in idx])
            yield dict(student=k, arm=arm, group=group, responses=len(idx), **full,
                       **{"single_" + key: value for key, value in paired.items()})
        marks = diagnostics(k, corr, masks, signed=True)
        print(k, arm, "style", marks["style"]["mean_abs"], "error", marks["error"]["mean"],
              "negative errors", marks["error"]["negative"], "/", marks["error"]["n"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--caps", action="store_true", help="Compare surprisal with and without a reference")
    args = p.parse_args()
    torch.set_num_threads(2)
    teacher = ByteLevelCodec(tokenizer(TEACHER))
    rows = [row for student in MODELS for row in first_batch(student, teacher, caps=args.caps)]
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

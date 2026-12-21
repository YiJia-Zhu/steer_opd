"""One question-wide multiplier on the original four-slot outcome term."""
import math
from pathlib import Path

import torch

from v77_stage import BASE, read, sha
from v78_baseline import moments
from v78_stage import outcome


def scaled(flags, rows, traces):
    original, denominator = outcome(flags, rows)
    groups = moments(flags, [len(w) for w in original])
    if set(traces) != {j for j, (_, good, bad) in enumerate(flags) if good or bad}:
        raise ValueError("Missing usable trajectory or unexpected invalid trace")
    totals = {q: 0. for q in groups}
    for j, v in traces.items():
        if v.shape != original[j].shape or not torch.isfinite(v).all() or (v < 0).any() or (v > 1).any():
            raise ValueError("Invalid per-action Fisher trace")
        totals[flags[j][0]] += float(v.double().sum())
    if not traces or any(totals[q] <= 0 for q, group in groups.items() if group["n"]):
        raise ValueError("Degenerate Fisher trace")
    mean = sum(totals.values()) / len(traces)
    scale = {q: math.sqrt(mean*group["n"]/totals[q]) if group["n"] else 1. for q, group in groups.items()}
    weights = [w*scale[q] for (q, _, _), w in zip(flags, original, strict=True)]
    return weights, denominator, scale


def derive(k, step, rows):
    root = BASE/k
    folder = root/"u78_fisher"
    flags = read((root if step == 1 else folder)/f"grades{step}.json")["flags"]
    scores = (root/"u78_shared" if step == 1 else folder)/f"support{step}.pt"
    s = torch.load(scores, map_location="cpu", weights_only=True)
    if step == 1:
        src = folder/"energy1.pt"
        energy = torch.load(src, map_location="cpu", weights_only=True)
        if not (energy["model"] == s["model"] and energy["grades"] == sha(root/"grades1.json")
                and energy["binding"] == s["source"] == sha(root/"vanilla/step1.pt")
                and energy["source"] == sha(Path(__file__).with_name("v78_score_energy.py"))):
            raise ValueError("Wrong first-batch Fisher source")
        traces = {i: v[:, 2] for i, v in energy["scores"].items()}
    else:
        src = scores
        if step != 2 or s["source"] != sha(folder/"second.json") or s["model"] != read(
                folder/"update1.json")["updated_model"]:
            raise ValueError("Wrong on-policy Fisher source")
        traces = {i: v["trace"] for i, v in s["inputs"].items()}
    weights, denom, factors = scaled(flags, rows, traces)
    print("Fisher", k, step, "observations", len(traces), "range", min(factors.values()), max(factors.values()))
    return weights, denom, sha(src)


def verify(folder, step):
    task = torch.load(folder/f"step{step}.pt", map_location="cpu", weights_only=True)
    expected, denom, src = derive(folder.parent.name, step, task["rows"])
    grades = (folder.parent if step == 1 else folder)/f"grades{step}.json"
    if not (task["arm"] == "u78_fisher" and task["step"] == step and task["fisher_source"] == src
            and task["denominator"] == denom and task["grades"] == sha(grades)
            and all(torch.equal(x, y) for x, y in zip(expected, task["weights"], strict=True))):
        raise ValueError("Fisher weights or sources changed")
    return expected, denom

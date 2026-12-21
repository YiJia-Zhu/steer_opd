"""Counterfactual question-level rescaling on already sampled training answers."""
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np
import torch

from v77_context import native_scores
from v77_stage import BASE, read, save, sha
from v78_baseline import moments
from v78_stage import shared_outcome


def factors(flags, lengths):
    """One factor per question, regardless of reward. Invalid answers have no weight."""
    info = moments(flags, lengths)
    n = sum(row["n"] for row in info.values())
    if not n:
        raise ValueError("No usable answers")
    mean = sum(row["length"] for row in info.values()) / n
    return {q: math.sqrt(mean*x["n"]/x["length"]) if x["n"] else 1. for q, x in info.items()}


def profile(flags, weights, scores=None):
    lengths = [len(w) for w in weights]
    scale = factors(flags, lengths)
    values = defaultdict(float)
    for (q, good, bad), w, lp in zip(flags, weights, [None]*len(flags) if scores is None else scores, strict=True):
        if not (good or bad) and w.any():
            raise ValueError("Nonzero invalid row")
        g = w.double()
        if lp is not None:
            if lp.shape != w.shape or not torch.isfinite(lp).all() or (lp > 0).any():
                raise ValueError("Bad native score")
            g = g * (-lp.double().expm1())
        values[q] += float(g.square().sum())
    total = sum(values.values())
    if not total:
        raise ValueError("No outcome signal")
    results = {}
    for tag, multipliers in (("original", {q: 1. for q in values}), ("root", scale)):
        energy = {q: v*multipliers[q]**2 for q, v in values.items()}
        new = sum(energy.values())
        top = max(energy, key=energy.get)
        results[tag] = dict(total=new, peak=energy[top]/new, question=top, shares={q: v/new for q, v in energy.items()},
                            effective=new**2/sum(v**2 for v in energy.values()), norm_ratio=math.sqrt(new/total),
                            cosine=sum(v*multipliers[q] for q, v in values.items())/math.sqrt(total*new))
    return results


def run(k, arm, step):
    folder = BASE/k/arm
    packet = folder/f"step{step}.pt"
    batch = torch.load(packet, map_location="cpu", weights_only=True)
    grades = (folder.parent if step == 1 else folder)/f"grades{step}.json"
    assert batch["grades"] == sha(grades) and batch["arm"] == arm and batch["step"] == step
    flags = read(grades)["flags"]
    w, denom = shared_outcome(flags, batch["rows"], arm)
    assert batch["denominator"] == denom
    assert all(torch.equal(x, y) for x, y in zip(w, batch["weights"], strict=True))
    scores = None
    if step == 1:
        scores = [lp for lp, _ in native_scores(k, folder.parent, [len(v) for v in w])]
    output = {}
    for name, mode in (("four", "u78_half"), ("valid", "u78_valid")):
        g, _ = shared_outcome(flags, batch["rows"], mode)
        stat = {"coeff": profile(flags, g)}
        if scores is not None:
            stat["observed"] = profile(flags, g, scores)
        for kind, result in stat.items():
            a, b = result["original"], result["root"]
            print(k, arm, step, name, kind, *[round(x, 4) for x in
                  (a["peak"], b["peak"], a["effective"], b["effective"], b["norm_ratio"], b["cosine"])])
        output[name] = stat
    save(folder/f"group_length{step}.json", dict(binding=sha(packet), sources=sha(grades), results=output))


def reweighted(flags, weights, scores):
    """Evaluate each scaling on the full logit gradient, even for a sampled-word scale."""
    if set(scores) != {i for i, (_, a, b) in enumerate(flags) if a or b}:
        raise ValueError("Scores must cover exactly the usable answers")
    counts = defaultdict(int)
    energy = defaultdict(float)
    sizes = defaultdict(lambda: torch.zeros(4, dtype=torch.double))
    for i, ((q, _, _), w) in enumerate(zip(flags, weights, strict=True)):
        if i not in scores:
            if w.any():
                raise ValueError("Invalid row should have zero weight")
            continue
        values = scores[i].double()
        if values.shape != (len(w), 3) or not torch.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid moment")
        counts[q] += 1
        sizes[q][0] += len(w)
        sizes[q][1:] += values.sum(0)
        energy[q] += float(values[:, 1] @ w.double().square())
    if sum(energy.values()) <= 0:
        raise ValueError("Empty reward")
    mean = sum(sizes.values()) / sum(counts.values())
    table = {}
    for i, key in enumerate(("length", "observed", "full", "fisher", "base")):
        ratio = {q: 1. if key == "base" else float(mean[i]*counts[q]/sizes[q][i])
                 for q in energy if energy[q]}
        if not all(math.isfinite(v) and v > 0 for v in ratio.values()):
            raise ValueError("Degenerate scale")
        new = {q: energy[q]*r for q, r in ratio.items()}
        total = sum(new.values())
        top = max(new, key=new.get)
        table[key] = dict(peak=new[top]/total, question=top,
                          effective=total**2/sum(x*x for x in new.values()),
                          norm_ratio=math.sqrt(total/sum(energy.values())),
                          smallest=math.sqrt(min(ratio.values())), largest=math.sqrt(max(ratio.values())))
    return table


def full_check(k):
    folder = BASE/k/"u78_observed"
    packet = BASE/k/"vanilla/step1.pt"
    src = folder/"energy1.pt"
    job, log = (torch.load(p, weights_only=True, map_location="cpu") for p in (packet, src))
    assert log["binding"] == sha(packet) and log["model"] in job["originals"]
    assert log["source"] == sha(Path(__file__).with_name("v78_score_energy.py"))
    flags = folder.parent/"grades1.json"
    assert log["grades"] == job["grades"] == sha(flags)
    verdicts = read(flags)["flags"]
    result = {}
    print(k, log["seconds"], log["peak_gib"], log["gpu"])
    for arm in ("u78_half", "u78_valid"):
        g, _ = shared_outcome(verdicts, job["rows"], arm)
        table = reweighted(verdicts, g, log["scores"])
        result[arm] = table
        for key, t in table.items():
            print(k, arm, key, *(round(t[n], 4) for n in ("peak", "effective", "norm_ratio", "largest")))
    save(folder/"scales1.json", dict(source=sha(src), binding=sha(packet), results=result))
    folds = predict_sibling(verdicts, log["scores"])
    print(k, folds)
    save(folder/"siblings1.json", dict(source=sha(src), binding=sha(packet), results=folds))


def predict_sibling(flags, scores):
    """Calibrate on other problems. Hold out each answer when computing the problem mean."""
    grouped = defaultdict(list)
    for i, (q, good, bad) in enumerate(flags):
        if good or bad:
            s = scores[i]
            grouped[q].append([1., len(s), *s.double().sum(0).tolist()])
    total = np.array([x for rows in grouped.values() for x in rows]).sum(0)
    errors = []
    for rows in grouped.values():
        if len(rows) < 2:
            continue
        x = np.array(rows)
        train = total-x.sum(0)
        if (train <= 0).any() or (x <= 0).any():
            raise ValueError("Insufficient independent questions or zero energy")
        calibration = train[3]/train
        pred = (x.sum(0)-x)/(len(x)-1) * calibration
        errors.append(abs(np.log(pred/x[:, 3:4])))
    if len(errors) < 2:
        raise ValueError("Need at least two matched groups")
    each = np.stack([u.mean(0) for u in errors])
    bootstrap = np.random.default_rng(42).integers(0, len(each), size=(10000, len(each)))
    improvement = each[:, 0:1]-each
    ci = np.quantile(improvement[bootstrap].mean(1), [.025, .975], axis=0).T
    return dict(groups=len(each), rows=sum(map(len, errors)), keys=["constant", "length", "observed", "full", "fisher"],
                mae=each.mean(0).tolist(), ci=ci.tolist())


if __name__ == "__main__":
    torch.set_num_threads(2)
    for arg in sys.argv[1:]:
        if "/" not in arg:
            full_check(arg)
            continue
        student, experiment, index = arg.split("/")
        run(student, experiment, int(index))

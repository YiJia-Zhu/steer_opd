"""Measure outcome supervision that falls outside the shared teacher support."""
from collections import Counter

import torch

from v77_stage import BASE, MODELS, read, save, sha
from v78_stage import outcome


def regions(length, positions, limit=8192):
    """Disjoint assignment for every supervised action, including sampled EOS."""
    if (length < 1 or limit <= 0 or positions.ndim != 1 or (positions < 0).any()
            or (positions >= min(length-1, limit)).any() or (positions.diff() <= 0).any()):
        raise ValueError("Noncausal support or wrong position limit")
    ix = torch.arange(length)
    active = torch.zeros(length, dtype=torch.bool)
    active[positions.long()] = True
    text = ix < length - 1
    return dict(shared=active, unshared=text & (ix < limit) & ~active,
                suffix=text & (ix >= limit), eos=~text)


def profile(key, step):
    root = BASE/key
    folder = root/"u78_half"
    packet = folder/f"step{step}.pt"
    job = torch.load(packet, weights_only=True, map_location="cpu")
    grades = (root if step == 1 else folder)/f"grades{step}.json"
    assert job["arm"] == "u78_half" and job["grades"] == sha(grades)
    flags = read(grades)["flags"]
    g, denom = outcome(flags, job["rows"])
    assert denom == job["denominator"]
    extra = {}
    if step == 1:
        path = root/"u78_fisher/energy1.pt"
        if not path.exists():
            path = root/"u78_observed/energy1.pt"
        energy = torch.load(path, weights_only=True, map_location="cpu")
        assert energy["binding"] == sha(root/"vanilla/step1.pt") and energy["grades"] == job["grades"]
        assert energy["model"] in job["originals"]
        extra.update(source=sha(path), model=energy["model"])
    report, tails = {}, []
    stops = Counter()
    for i, ((q, good, bad), w) in enumerate(zip(flags, g, strict=True)):
        assert torch.equal(w, job["weights"][i])
        if not (good or bad):
            assert i not in job["support"]
            continue
        y = job["rows"][i]["token_ids"]
        stops[y[-1]] += 1
        pos = job["support"][i]["positions"]
        masks = regions(len(y), pos)
        sq = w.double().square()
        if step == 1:
            scores = energy["scores"][i].double()
            assert scores.shape == (len(y), 3) and torch.isfinite(scores).all()
        for name, mask in masks.items():
            item = report.setdefault(name, Counter())
            item["n"] += int(mask.sum())
            item["correct"] += int(good)*int(mask.sum())
            item["coeff"] += float(sq[mask].sum())
            if step == 1:
                item["score"] += float((sq[mask]*scores[mask, 1]).sum())
                item["trace"] += float(scores[mask, 2].sum())
        if masks["suffix"].any():
            tails.append(dict(index=i, q=q, n=len(y)-1-8192, good=good, g=float(w[0])))
    total = sum(report.values(), Counter())
    assert max(40000, total["n"]) == job["denominator"]
    data = dict(packet=sha(packet), groups=report, total=total, eos=dict(stops), tails=tails, **extra)
    save(folder/f"horizon{step}.json", data)
    print(key, step, dict(stops), len(tails), "suffix", dict(report["suffix"]),
          "EOS", dict(report["eos"]), "total", dict(total))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for key in MODELS:
        for step in (1, 2):
            profile(key, step)

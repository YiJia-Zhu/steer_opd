"""Question exposure in both objectives, with the same length multiplier on each term."""
from collections import Counter, defaultdict
from math import sqrt

import torch

from v77_stage import BASE, MODELS, read, save, sha
from v78_stage import outcome
from v78_temperature import softened


def exposure(flags, lengths):
    if not flags or set(Counter(q for q, _, _ in flags).values()) != {4}:
        raise ValueError("Each prompt requires four observations")
    size, n = Counter(), Counter()
    for (q, ok, bad), length in zip(flags, lengths, strict=True):
        if length <= 0 or (ok and bad):
            raise ValueError("Invalid length or verdict")
        if ok or bad:
            size[q] += length
            n[q] += 1
    if not size:
        raise ValueError("Empty batch")
    mean = sum(size.values())/sum(n.values())
    # Return squared factors since the diagnostic aggregates sums of squares.
    return dict(original={q: 1. for q in size},
                root={q: mean*n[q]/length for q, length in size.items()},
                mean={q: (mean*n[q]/length)**2 for q, length in size.items()})


def profile(energy, factors, wins, losses):
    transformed = {q: e*factors[q] for q, e in energy.items()}
    total = sum(transformed.values())
    if total <= 0:
        raise ValueError("No signal")
    def share(predicate):
        return sum(v for q, v in transformed.items() if predicate(q))/total
    return dict(peak=max(transformed.values())/total, effective=total**2/sum(x*x for x in transformed.values()),
                scale=sqrt(total/sum(energy.values())), solved=share(lambda q: wins[q] == 4),
                no_win=share(lambda q: not wins[q]), unpaired=share(lambda q: 0 < wins[q] < 4 and not losses[q]))


def audit(k, step):
    root = BASE/k
    folder = root/"u78_cold"
    packet = folder/f"step{step}.pt"
    src = (root/"u78_shared" if step == 1 else folder)/f"support{step}.pt"
    grade = (root if step == 1 else folder)/f"grades{step}.json"
    job, data = (torch.load(p, weights_only=True, map_location="cpu") for p in (packet, src))
    assert job["step"] == step and job["arm"] == "u78_cold"
    assert job["grades"] == sha(grade) and job["support_sources"]["student"] == sha(src)
    flags = read(grade)["flags"]
    g, denom = outcome(flags, job["rows"])
    assert denom == job["denominator"] and all(torch.equal(w, z) for w, z in zip(g, job["weights"], strict=True))
    scale = exposure(flags, [len(w) for w in g])
    wins = Counter(q for q, ok, _ in flags if ok)
    losses = Counter(q for q, _, bad in flags if bad)
    if step == 1:
        full = torch.load(root/"u78_observed/energy1.pt", weights_only=True, map_location="cpu")
        assert full["grades"] == job["grades"] and full["binding"] == sha(root/"vanilla/step1.pt")
        assert full["model"] in job["originals"]
    measures = defaultdict(Counter)
    for i, (q, ok, bad) in enumerate(flags):
        if not (ok or bad):
            assert i not in job["support"] and not g[i].any()
            continue
        x, z = data["inputs"][i], job["support"][i]
        assert torch.equal(x["ids"], z["ids"]) and torch.equal(x["pos"][:, 0], z["positions"])
        teacher = softened(x["lp"], z["teacher"], .7, .7)
        measures["teacher"][q] += float(teacher.square().sum())
        measures["coefficient"][q] += float(g[i].square().sum())
        if step == 1:
            measures["score"][q] += float(full["scores"][i][:, 1].double() @ g[i].double().square())
    ref = read(folder/f"positions{step}.json")
    assert ref["binding"] == sha(packet)
    assert abs(sum(measures["teacher"].values())-ref["report"]["all"]["energy"]) < 1.e-5
    summary = {}
    for key, energy in measures.items():
        summary[key] = {mode: profile(energy, vals, wins, losses) for mode, vals in scale.items()}
        print(k, step, key, *[[round(x[name], 3) for name in ("peak", "effective", "scale", "solved", "unpaired")]
                              for x in summary[key].values()], flush=True)
    save(folder/f"joint_length{step}.json", dict(binding=sha(packet), metrics=summary, factors_squared=scale))


if __name__ == "__main__":
    torch.set_num_threads(3)
    for student in MODELS:
        for batch in (1, 2):
            audit(student, batch)

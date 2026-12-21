"""Bound the effect of temperature on the sampled logit using saved full-vocabulary moments."""
from collections import Counter, defaultdict

import torch

from v77_stage import BASE, DEST, MODELS, ByteLevelCodec, read, save, sha, tokenizer
from v78_offsets import cases
from v78_stage import outcome
from v78_temperature import softened


def coordinate_bounds(scores, temperature=.7):
    """Bounds on 1-softmax(z/T)[y]. Ignore top-k and top-p as in the training loss."""
    if (not .5 <= temperature <= 1 or scores.ndim != 2 or scores.shape[1] != 3
            or not torch.isfinite(scores).all()):
        raise ValueError("Expected a sharpening power in [1,2] and three finite score moments")
    a, b, _ = scores.double().T
    if (a < 0).any() or (a > 1).any() or (b < a).any() or (b-2*a > 1.e-6).any():
        raise ValueError("Impossible sampled probability or squared tail mass")
    mass = a.sqrt()
    other2 = torch.minimum(b-a, a)
    power = 1./temperature
    # Monotonicity of the l_p norm below 2 and log-convexity of the power sum.
    lower = other2.pow(power/2)
    upper = mass.pow(2-power)*other2.pow(power-1)
    peak = (1-mass).pow(power)
    if ((peak+lower) == 0).any():
        raise ValueError("Inconsistent tail moments")
    return torch.stack((mass, lower/(peak+lower), upper/(peak+upper)), dim=1)


def signed_interval(bounds, weight, teacher):
    x = weight[:, None]*bounds+teacher[:, None]
    lo, hi = x[:, 1:].sort(-1).values.T
    absolute_min = torch.where((lo <= 0) & (hi >= 0), 0., torch.minimum(lo.abs(), hi.abs()))
    return torch.stack((x[:, 0], lo, hi, x[:, 0].abs(), absolute_min, torch.maximum(lo.abs(), hi.abs())), 1)


def audit(k):
    root = BASE/k
    folder = root/"u78_half"
    paths = [folder/"step1.pt", root/"u78_shared/support1.pt", root/"u78_observed/energy1.pt"]
    job, data, energy = (torch.load(p, weights_only=True, map_location="cpu") for p in paths)
    assert job["arm"] == "u78_half" and job["support_sources"]["student"] == sha(paths[1])
    assert job["grades"] == energy["grades"] == sha(root/"grades1.json")
    assert energy["binding"] == sha(root/"vanilla/step1.pt")
    # Qwen has two approved copies with the same weights and different tokenizer sidecars.
    assert {energy["model"], data["model"]} <= set(job["originals"])
    assert k == "qwen" or energy["model"] == data["model"]
    assert set(energy["scores"]) == set(job["support"])
    flags = read(root/"grades1.json")["flags"]
    g, denom = outcome(flags, job["rows"])
    assert denom == job["denominator"] and all(torch.equal(w, z) for w, z in zip(g, job["weights"], strict=True))
    fails = Counter(q for q, ok, bad in flags if bad)
    transcript = read(DEST/f"{k}_text.json")
    codec = ByteLevelCodec(tokenizer(MODELS[k]))
    groups = defaultdict(list)
    marks = defaultdict(list)
    for i, z in job["support"].items():
        q, ok, bad = flags[i]
        y = torch.tensor(job["rows"][i]["token_ids"])
        assert (ok or bad) and y.tolist() == transcript[i]["y"]
        bounds = coordinate_bounds(energy["scores"][i])
        assert bounds.shape == (len(y), 3)
        w = g[i].double()
        if w.any():
            strength = (w[:, None]*bounds).square()
            groups["all"].append(strength)
            groups["eos"].append(strength[-1:])
            groups["mixed" if fails[q] else "no_wrong"].append(strength)
        j = z["positions"].long()
        x = data["inputs"][i]
        assert torch.equal(x["ids"], z["ids"]) and torch.equal(x["pos"][:, 0], j)
        hit = x["ids"] == y[j, None]
        for t in (1., .7):
            teacher = torch.zeros(len(y), dtype=torch.double)
            teacher[j] = (softened(x["lp"], z["teacher"], t, t)*hit).sum(-1)
            joint = signed_interval(bounds, w, teacher)
            for label, idx in cases(k, i, transcript[i], codec, torch.arange(len(y)-1)):
                if idx is not None and (label.startswith("review_") or label == "style"):
                    marks[(t, label)].append(joint[idx])
    result = {name: torch.cat(v).sum(0).tolist() for name, v in groups.items()}
    report = {f"{t}_{label}": dict(n=len(v), mean=torch.stack(v).mean(0).tolist())
              for (t, label), v in marks.items()}
    print(k, {name: [round(x, 2) for x in v] for name, v in result.items()}, flush=True)
    for name, v in report.items():
        subset = v["mean"][3:] if name.endswith("style") else v["mean"][:3]
        print(name, v["n"], [round(x*1000, 3) for x in subset], flush=True)
    save(folder/"reward_temperature1.json", dict(packet=sha(paths[0]), moments=sha(paths[2]),
                                                 coordinate_energy=result, marks=report))


if __name__ == "__main__":
    torch.set_num_threads(3)
    for key in MODELS:
        audit(key)

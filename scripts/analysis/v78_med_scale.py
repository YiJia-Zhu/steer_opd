"""Separate a change of teacher direction from uniform attenuation on fixed rollouts."""
from collections import defaultdict
from pathlib import Path
import sys

import torch

from v77_stage import BASE, DEST, bound, read, save, sha
from v78_stage import outcome


def matched(external, med, energy):
    """Fit the strength using all vocabulary coordinates of each logit gradient."""
    if (external.shape != med.shape or energy.shape != med.shape or med.ndim != 1
            or (energy < 0).any() or not torch.isfinite(torch.stack([external, med, energy])).all()):
        raise ValueError("Invalid score geometry")
    u, v = external.double()*energy.double().sqrt(), med.double()*energy.double().sqrt()
    if min(u@u, v@v) <= 0:
        raise ValueError("Degenerate teacher signal")
    scale = v.norm()/u.norm()
    cosine = (u@v)/(v.norm()*u.norm())
    return dict(scale=float(scale), cosine=float(cosine), unexplained=float(1-cosine.square()),
                external_energy=float(u@u), med_energy=float(v@v))


def audit(key):
    folder = BASE/key
    src = folder/"u78_observed/energy1.pt"
    frozen = torch.load(src, weights_only=True, map_location="cpu")
    vanilla = folder/"vanilla/step1.pt"
    grades = folder/"grades1.json"
    if (frozen["binding"] != sha(vanilla) or frozen["grades"] != sha(grades)
            or frozen["source"] != sha(Path(__file__).with_name("v78_score_energy.py"))):
        raise ValueError("Wrong score energy")
    original = torch.load(vanilla, weights_only=True, map_location="cpu")
    assert frozen["model"] in original["originals"]
    flags = read(grades)["flags"]
    g, denom = outcome(flags, original["rows"])
    shapes = [len(w) for w in g]
    values = {}
    bindings = {"scores": sha(src), "rollouts": sha(vanilla)}
    for arm in ("u77_h8", "u77_med8"):
        f = folder/arm
        packet = f/"step1.pt"
        meta = bound(packet, f/"update1.json")
        job = torch.load(packet, weights_only=True, map_location="cpu")
        assert job["rows"] == original["rows"] and job["arm"] == arm and meta["arm"] == arm
        assert job["step"] == 1 and job["denominator"] == denom and job["grades"] == sha(grades)
        bindings[arm] = sha(packet)
        values[arm] = torch.cat([w.double()-r.double() for w, r in zip(job["weights"], g, strict=True)])
    assert read(folder/"u77_med8/independent1.json")["binding"] == bindings["u77_med8"]
    assert frozen["scores"].keys() == {i for i, (_, pos, neg) in enumerate(flags) if pos or neg}
    score = torch.zeros((sum(shapes), 3), dtype=torch.double)
    for i, part in enumerate(score.split(shapes)):
        if i in frozen["scores"]:
            part.copy_(frozen["scores"][i])
    ext, med = values.values()
    assert (ext*med >= 0).all() and (med.abs() <= ext.abs()+1e-6).all()
    fit = matched(ext, med, score[:, 1])
    labels = read(DEST/f"{key}_labels.json")
    assert labels["text_sha"] == sha(DEST/f"{key}_text.json")
    annotations = labels["cases"]
    results = {}
    reward = torch.cat(g).double()
    for name, w in (("full", ext), ("matched", ext*fit["scale"]), ("med", med)):
        pieces = w.split(shapes)
        e = w.square()*score[:, 1]
        marks = defaultdict(list)
        for item in annotations:
            i, j, end = item["i"], item["left"], item["right"]
            if i not in frozen["scores"] or end > min(shapes[i]-1, 8192):
                continue
            span = pieces[i][j:end]
            assert len(span) and (span == span[0]).all()
            marks[item["label"]].append(float(span[0]))
        flips = (reward+w)*reward < 0
        results[name] = dict(flips=int(flips.sum()), energy=float(e.sum()),
                             zero_reward_share=float(e[reward == 0].sum()/e.sum()),
                             positive_share=float(e[reward > 0].sum()/e.sum()),
                             rare_share=float(e[score[:, 0] > .81].sum()/e.sum()),
                             marks={k: dict(n=len(v), signed=sum(v)/len(v), magnitude=sum(map(abs, v))/len(v))
                                    for k, v in marks.items()})
    assert abs(results["matched"]["energy"]/results["med"]["energy"]-1.) < 1e-8
    save(folder/"u77_med8/scale1.json", dict(sources=bindings, fit=fit, results=results))
    print(key, fit, results, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for student in sys.argv[1:]:
        audit(student)

"""Compare question-level gradient concentration on frozen responses, before the model Jacobian."""
from collections import Counter, defaultdict
from statistics import fmean
import sys

import torch

from v77_context import native_scores
from v77_stage import BASE, bound, read, save, sha
from v78_stage import first, bounded, outcome


def factors(flags, weights, unit, power):
    if unit not in ("question", "response") or power not in (0., .5, 1.):
        raise ValueError("Unknown reduction")
    size = Counter()
    keys = []
    for i, ((q, good, bad), w) in enumerate(zip(flags, weights, strict=True)):
        key = q if unit == "question" else i
        keys.append(key)
        if good or bad:
            size[key] += len(w)
        elif w.any():
            raise ValueError("Invalid trajectory has weight")
    mean = fmean(size.values())
    return [(mean/size[q])**power if size[q] else 0. for q in keys]


def concentration(weights, flags, scales, probs):
    energy, partial, norms = Counter(), Counter(), defaultdict(float)
    for (q, good, bad), w, factor, p in zip(flags, weights, scales, probs, strict=True):
        if not good and not bad:
            continue
        assert p.shape == w.shape and torch.isfinite(p).all() and (p <= 0).all()
        u = w.double()*factor
        val = float((u*p.double().expm1()).square().sum())
        energy[q] += val
        norms[q] += float(u.square().sum())
        if good:
            partial[q] += val
    total = sum(energy.values())
    top, val = energy.most_common(1)[0]
    return dict(q=top, share=val/total, lower=val/(2*total-val), upper=2*val/(total+val),
                effective=total**2/sum(x*x for x in energy.values()), total=total,
                coeff_peak=max(norms.values())/sum(norms.values()),
                correct=sum(partial.values())/total)


def audit(k, arm=None):
    base = BASE/k
    if arm is None:
        rows, flags, g, denom, a = first(k)
        w = bounded(flags, g, a, 8192)
        lp = [s for s, _ in native_scores(k, base, [len(t) for t in g])]
        source = sha(base/"vanilla/step1.pt")
        target = base/"u77_h8/question1.json"
    else:
        directory = base/arm
        packet = directory/"step2.pt"
        data = torch.load(packet, map_location="cpu", weights_only=True)
        flags = read(directory/"grades2.json")["flags"]
        rows, w = data["rows"], data["weights"]
        g, denom = outcome(flags, rows)
        assert data["grades"] == sha(directory/"grades2.json") and data["denominator"] == denom
        ss = bound(directory/"student.json", directory/"student.result.json", data["parent"])["scores"]
        inputs = read(directory/"student.json")["inputs"]
        lp = [None]*len(w)
        for i, row in enumerate(rows):
            if flags[i][1] or flags[i][2]:
                assert inputs[str(i)]["y"] == row["token_ids"]
                assert inputs[str(i)]["p"] == row["prompt_token_ids"]
                lp[i] = torch.tensor(ss[str(i)]["p"])
        source, target = sha(packet), directory/"question2.json"
    table = {}
    for key, unit, power in (("base", "response", 0.), ("root", "response", .5),
                             ("qroot", "question", .5), ("qmean", "question", 1.)):
        scales = factors(flags, w, unit, power)
        r = table[key] = dict(g=concentration(g, flags, scales, lp), joint=concentration(w, flags, scales, lp),
                              max_scale=max(scales))
        print(k, arm, key, *[round(r[name][field], 4) for name in ("g", "joint")
                              for field in ("share", "effective", "total")], round(max(scales), 3))
    save(target, dict(source=source, denominator=denom, report=table))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for arg in sys.argv[1:]:
        audit(*arg.split("/"))

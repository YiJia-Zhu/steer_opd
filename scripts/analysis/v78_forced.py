"""A sufficient condition for singleton top-p sampling from replayed native logp."""
import sys

import torch

from v77_context import native_scores
from v77_stage import BASE, save, sha
from v78_stage import first


def singleton_bound(logp, temperature=.7, nucleus=.8):
    if not (0 < temperature <= 1 and .5 < nucleus < 1 and torch.isfinite(logp).all() and (logp <= 0).all()):
        raise ValueError("Expected a sharpening temperature, ordinary top-p and native log probabilities")
    # Among distributions with fixed observed mass, concentrating the tail maximizes
    # its power sum. Top-k can only reduce the tail if the observed mass exceeds .5.
    threshold = 1./(1. + ((1.-nucleus)/nucleus)**temperature)
    return logp.double().exp() > threshold, threshold


def fraction(x):
    """From the y-coordinate energy share to bounds on the full score-vector share."""
    return dict(observed=x, low=x/(2.-x), high=2*x/(1.+x))


def audit(k):
    _, flags, g, _, _ = first(k)
    root = BASE/k
    scores = native_scores(k, root, [len(v) for v in g])
    for (lp, _), w, (_, good, bad) in zip(scores, g, flags, strict=True):
        assert lp.shape == w.shape and (good or bad or not w.any())
    w = torch.cat(g).double()
    lp = torch.cat([lp for lp, _ in scores]).double()
    fixed, threshold = singleton_bound(lp)
    active = w != 0
    change = -w * lp.expm1()
    end = torch.cat([torch.arange(len(v)) == len(v)-1 for v in g])
    result = {}
    for name, use in dict(all=active, positive=w > 0, negative=w < 0, eos=active & end,
                          body=active & ~end, conservative=active).items():
        mask = use & (fixed if name != "conservative" else (lp.exp() > .8))
        total = change[use].square().sum()
        if not total:
            continue
        part = change[mask]
        result[name] = dict(active=int(use.sum()), fixed=int(mask.sum()),
                            abs_share=float(part.abs().sum()/change[use].abs().sum()),
                            energy_share=fraction(float(part.square().sum()/total)))
    print(k, result["all"], result["conservative"], flush=True)
    save(root/"u78_g/forced1.json", dict(source=sha(root/"vanilla/step1.pt"), threshold=threshold, report=result))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for student in sys.argv[1:]:
        audit(student)

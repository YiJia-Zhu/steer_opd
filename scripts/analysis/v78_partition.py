"""Chain-rule decomposition of shared JS at a frozen student top choice."""
import math

import torch

from v77_stage import MODELS
from v78_js_mass import directions
from v78_standardize import audit
from v78_support_report import direction


def split_js(s, t, index):
    """Half JS and the binary marginal, with all tied choices fixed during differentiation."""
    if s.ndim != 2 or s.shape != t.shape or s.shape[1] < 2 or index.shape != (len(s), 1):
        raise ValueError("Invalid partition")
    s, t = s.double(), t.double()
    p, q = s.log_softmax(-1), t.log_softmax(-1)
    chosen = torch.zeros_like(p, dtype=torch.bool).scatter_(1, index, True)

    def grouped(lp):
        rest = lp.masked_fill(chosen, -math.inf).logsumexp(-1, keepdim=True)
        return torch.where(chosen, lp, rest)

    a, b = grouped(p), grouped(q)
    # Broadcast the two group derivatives to the corresponding original logits.
    target = p+(torch.logaddexp(a, b)-a)
    mass = s.logsumexp(-1, keepdim=True).exp()
    return .25*mass*direction(p, target)


def variants(s, t):
    original = .5*directions(s, t)[0]
    first = s.argmax(-1, keepdim=True)
    last = s.shape[1]-1-s.flip(-1).argmax(-1, keepdim=True)
    binary = split_js(s, t, first)
    return dict(half=original, binary=binary, rest=original-binary,
                last_tie=split_js(s, t, last))


def log_rest(x):
    """Log of the complementary event without subtracting probabilities from one."""
    x = x.double()
    if x.ndim != 2 or x.shape[1] < 2 or not torch.isfinite(x).all():
        raise ValueError("Invalid logits")
    pad = torch.full_like(x[:, :1], -math.inf)
    left = torch.cat([pad, x[:, :-1].logcumsumexp(1)], 1)
    right = torch.cat([x[:, 1:].flip(-1).logcumsumexp(1).flip(-1), pad], 1)
    return torch.logaddexp(left, right)-x.logsumexp(-1, keepdim=True)


def aggregate(s, t):
    """Average of the original JS log ratio and the complementary log ratio."""
    s, t = s.double(), t.double()
    p = s.log_softmax(-1)
    x, y = log_rest(s), log_rest(t)
    mass = s.logsumexp(-1, keepdim=True).exp()
    full = .5*directions(s, t)[0]
    other = .25*mass*direction(p, p+x-torch.logaddexp(x, y))
    return dict(half=full, symmetric=(full+other)/2, complement=other)


if __name__ == "__main__":
    torch.set_num_threads(3)
    for key in MODELS:
        audit(key, variants_for=variants, output="partition1.json")
        audit(key, variants_for=aggregate, output="complement1.json")

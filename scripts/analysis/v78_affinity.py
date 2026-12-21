"""Compare two symmetric divergences via the normalized geometric mean of candidate probabilities."""
import torch

from v77_stage import MODELS
from v78_temperature import softened


def affinity(s, t, temperature):
    """Return the negative logit derivatives of half T times H^2 and -log affinity."""
    if (not 0 < temperature or s.ndim != 2 or s.shape != t.shape
            or not torch.isfinite(s).all() or not torch.isfinite(t).all()):
        raise ValueError("Expected paired finite candidate log probabilities and positive temperature")
    log_p = (s.double()/temperature).log_softmax(-1)
    log_q = (t.double()/temperature).log_softmax(-1)
    log_root = (log_p+log_q)/2
    coefficient = log_root.logsumexp(-1, keepdim=True).exp()
    mass = s.double().logsumexp(-1, keepdim=True).exp()
    geometric = .25*mass*(log_root.softmax(-1)-log_p.exp())
    return coefficient*geometric, geometric


def variants(s, t):
    h, b = affinity(s, t, 1.)
    hc, bc = affinity(s, t, .7)
    return dict(half=softened(s, t, 1., 1.), cold=softened(s, t, .7, .7),
                hellinger=h, bhattacharyya=b, cold_hellinger=hc, cold_bhattacharyya=bc)


if __name__ == "__main__":
    from v78_standardize import audit

    torch.set_num_threads(3)
    for k in MODELS:
        audit(k, variants_for=variants, output="affinity1.json")

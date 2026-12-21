"""First-batch, in-sample slopes. No weights are updated by this diagnostic."""
import sys
import torch

from v77_stage import BASE, bound, save
from v77_train import fingerprint
from v78_report import verify_support


def directions(g, h, alpha, norm):
    """Raw outcome and inferred JS gradients, followed by four Adam step directions."""
    if not alpha > 0 or norm.shape != (4,) or not (norm > 0).all():
        raise ValueError("Invalid coefficient or norm")
    t = (h - g) / alpha
    x = torch.stack([g, t, g+.5*t, g+t])
    clip = (norm+1.e-6).clamp(min=1.)
    return x[:2], x / (x.abs()+1.e-8*clip[:, None])


def audit(k, arm="u78_half"):
    alpha = {"u78_half": .5, "u78_js": 1.}[arm]
    folder = BASE/k
    meta, packets, grads = [], [], []
    for name in ("u78_g", arm):
        f = folder/name
        ref = bound(f/"step1.pt", f/"update1.json")
        if ref["arm"] != name or ref["step"] != 1 or not 0 < ref["norm"] < .999:
            raise ValueError("Need two unclipped first gradients")
        if name == arm:
            verify_support(ref, f, 1)
        if fingerprint(f/"gradient1.pt") != ref["gradient_sha256"]:
            raise ValueError("Gradient binding")
        meta.append(ref)
        packets.append(torch.load(f/"step1.pt", map_location="cpu", weights_only=True))
        grads.append(torch.load(f/"gradient1.pt", map_location="cpu", weights_only=True, mmap=True))
    for key in ("gpu", "model", "denominator", "lr"):
        assert meta[0][key] == meta[1][key]
    for key in ("grades", "rows", "denominator", "lr"):
        assert packets[0][key] == packets[1][key]
    assert all(torch.equal(x, y) for x, y in zip(*(p["weights"] for p in packets), strict=True))
    g, h = grads
    assert g.keys() == h.keys()
    gram = torch.zeros((2, 2), dtype=torch.double)
    for name in g:
        for a, b in zip(g[name].flatten().split(1<<20), h[name].flatten().split(1<<20), strict=True):
            u = torch.stack((a.double(), b.double()))
            gram.add_(u @ u.T)
    torch.testing.assert_close(gram.diag().sqrt(), torch.tensor([r["norm"] for r in meta],
                                                               dtype=torch.double), atol=1e-5, rtol=0.)
    mat = gram.new_tensor([[1., 0.], [-1/alpha, 1/alpha], [1-.5/alpha, .5/alpha], [1-1/alpha, 1/alpha]])
    norms = (mat @ gram @ mat.T).diag().sqrt()
    total = torch.zeros((6, 6), dtype=torch.double)
    for name in g:
        for a, b in zip(g[name].flatten().split(1<<20), h[name].flatten().split(1<<20), strict=True):
            y = torch.cat(directions(a.double(), b.double(), alpha, norms))
            total.add_(y @ y.T)
    inner = total[:2, 2:]
    scale = inner[:, :2].diag()
    motion = total[2:, 2:]
    radius = motion.diag().sqrt()
    report = dict(g_norm=norms.tolist(), relative_descent=(inner/scale[:, None]).tolist(),
                  cosine=(motion/radius[:, None]/radius[None, :]).tolist())
    print(k, arm, report, flush=True)
    save(folder/arm/"descent1.json", dict(order=["G", "JS", "G+.5JS", "G+JS"], report=report,
                                         sources=[x["gradient_sha256"] for x in meta]))


if __name__ == "__main__":
    torch.set_num_threads(4)
    for arg in sys.argv[1:]:
        audit(*arg.split("/"))

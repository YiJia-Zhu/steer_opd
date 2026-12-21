"""Offline test of the teacher's local entropy effect, on the same candidate logits."""
import torch

from v77_stage import BASE, MODELS, read, save, sha
from v78_js_mass import directions
from v78_standardize import audit


def factors(s, t):
    """d is the direct teacher update and h is the conditional entropy gradient."""
    s = s.double()
    lp = s.log_softmax(-1)
    p = lp.exp()
    h = -p*(lp-(lp*p).sum(-1, keepdim=True))
    mass = s.logsumexp(-1, keepdim=True).exp()
    d = .5*directions(s, t)[0]
    return d, h, mass


def coefficient(d, h, mass, *, per_row):
    dim = -1 if per_row else (0, 1)
    inner = (d*h).sum(dim, keepdim=True)
    norm = (mass*h.square()).sum(dim, keepdim=True)
    return inner/torch.where(norm == 0., torch.ones_like(norm), norm)


def study(k):
    d = BASE/k/"u78_half"
    src = d.parent/"u78_shared/support1.pt"
    pkt = d/"step1.pt"
    job, data = (torch.load(p, map_location="cpu", weights_only=True) for p in (pkt, src))
    assert job["support_sources"]["student"] == sha(src) and job["arm"] == "u78_half"
    totals = []
    for i, z in job["support"].items():
        x = data["inputs"][i]
        assert torch.equal(x["ids"], z["ids"]) and torch.equal(x["pos"][:, 0], z["positions"])
        u, h, m = factors(x["lp"], z["teacher"])
        totals.append(torch.stack(((u*h).sum(), (m*h.square()).sum())))
    inner, norm = torch.stack(totals).sum(0)
    assert norm > 0
    scalar = inner/norm

    def variants(s, t):
        u, h, m = factors(s, t)
        local = coefficient(u, h, m, per_row=True)
        projected = u-local*m*h
        assert (projected*h).sum(-1).abs().max() < 1.e-12
        return dict(half=u, batch=u-scalar*m*h, position=projected)

    audit(k, variants_for=variants, output="entropy_constraint1.json")
    result = read(d/"entropy_constraint1.json")
    assert result["binding"] == sha(pkt)
    save(d/"entropy_coefficient1.json", dict(packet=result["binding"], scalar=float(scalar)))
    print(k, "coefficient", float(scalar))
    for name, r in result["report"].items():
        if name != "half":
            assert abs(r["entropy"]) < 1.e-12
        print(k, name, *[round(r[f], 6) for f in ("factor", "cosine", "entropy")],
              *[round(r["marks"][a]["magnitude" if a == "style" else "mean"]*1000, 4)
                for a in ("review_error", "review_valid", "style")], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for student in MODELS:
        study(student)

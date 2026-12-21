"""Separate candidate re-scoring differences from the new suffix gradient."""
import sys

import torch

from v77_stage import BASE, save, sha
from v78_full import load_student
from v78_js_mass import directions


def overlap(a, x, b, y):
    """Return Gram entries per row with missing candidates assigned zero derivative."""
    if not a.ndim == 2 or a.shape != b.shape or x.shape != a.shape or y.shape != a.shape:
        raise ValueError("Unexpected shared candidate table")
    hits = a[:, :, None] == b[:, None, :]
    if (hits.sum(-1) > 1).any() or (hits.sum(-2) > 1).any():
        raise ValueError("Duplicate candidate")
    dot = (x[:, :, None]*y[:, None, :]*hits).sum((1, 2))
    return torch.stack((x.square().sum(-1), y.square().sum(-1), dot,
                        hits.sum((1, 2)), (a == b).all(-1)), dim=-1)


def audit(k):
    root = BASE/k
    old, new = root/"u78_half", root/"u78_full"
    if (new/"reuse.json").exists():
        raise ValueError("Comparison requires an independently re-scored batch")
    jobs = [torch.load(d/"step1.pt", weights_only=True, map_location="cpu") for d in [old, new]]
    a, b = jobs
    for key in ("rows", "denominator", "lr", "grades", "originals"):
        assert a[key] == b[key]
    assert a["arm"] == "u78_half" and b["arm"] == "u78_full" and a["grades"] == sha(root/"grades1.json")
    assert all(torch.equal(x, y) for x, y in zip(a["weights"], b["weights"], strict=True))
    scores = [load_student(d, 1, job["support_sources"]) for d, job in
              zip([root/"u78_shared", new], jobs, strict=True)]
    assert scores[0]["source"] == scores[1]["source"] and scores[0]["model"] == scores[1]["model"]
    assert a["support"].keys() == b["support"].keys()
    gram = []
    tail, count = 0., 0
    for i in a["support"]:
        p, q = (data["inputs"][i] for data in scores)
        size = len(p["ids"])
        assert torch.equal(p["pos"], q["pos"][:size])
        assert (p["pos"][:, 0] < 8192).all() and (q["pos"][size:, 0] >= 8192).all()
        updates = []
        for z, job in zip((p, q), jobs, strict=True):
            support = job["support"][i]
            assert torch.equal(support["ids"], z["ids"]) and torch.equal(support["positions"], z["pos"][:, 0])
            updates.append(.5*directions(z["lp"], support["teacher"])[0])
        x, y = updates
        gram.append(overlap(p["ids"], x, q["ids"][:size], y[:size]))
        count += len(y)-size
        tail += float(y[size:].square().sum())
    g = torch.cat(gram)
    aa, bb, dot, hits, same = g.sum(0).tolist()
    diff = aa+bb-2*dot
    stats = dict(n=len(g), ordered=int(same), same_set=int((g[:, 3] == 16).sum()), common=int(hits),
                 old=aa, new=bb, cosine=dot/(aa*bb)**.5, prefix_change=diff,
                 suffix=count, suffix_energy=tail, suffix_share=tail/(tail+bb))
    save(new/"prefix_delta1.json", dict(inputs=[sha(d/"step1.pt") for d in (old, new)], stats=stats))
    print(k, stats)


if __name__ == "__main__":
    torch.set_num_threads(3)
    for student in sys.argv[1:]:
        audit(student)

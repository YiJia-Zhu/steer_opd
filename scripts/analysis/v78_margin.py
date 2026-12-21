"""How often could missing teacher mass change its preferred shared word?"""
import torch

from v77_stage import BASE, MODELS, save, sha
from v78_js_mass import directions


def stable(scores, slack=0.):
    """Hold existing raw masses fixed. Any other word can gain at most the residual."""
    if (scores.ndim != 2 or scores.shape[1] < 2 or slack < 0 or not torch.isfinite(scores).all()
            or (scores < 0).any() or (scores.sum(1) > 1.001).any()):
        raise ValueError("Invalid candidate probabilities")
    scores = scores/scores.sum(1, keepdim=True).clamp_min(1.)
    top, second = scores.topk(2).values.unbind(-1)
    return top-second > (1-scores.sum(1)).clamp_min(0)+slack


def audit(k):
    folder = BASE/k/"u78_half"
    pkt = folder/"step1.pt"
    src = folder.parent/"u78_shared/support1.pt"
    t = torch.load(pkt, weights_only=True, map_location="cpu")
    assert t["support_sources"]["student"] == sha(src) and t["arm"] == "u78_half"
    s = torch.load(src, weights_only=True, map_location="cpu")["inputs"]
    rows = []
    for i, r in t["support"].items():
        assert torch.equal(r["ids"], s[i]["ids"]) and torch.equal(r["positions"], s[i]["pos"][:, 0])
        u, v = s[i]["lp"].double(), r["teacher"].double()
        top = (u == u.amax(-1, keepdim=True)) & (v == v.amax(-1, keepdim=True))
        e = (.5*directions(u, v)[0]).square().sum(-1)
        rows.append(torch.column_stack([e, ~top.any(-1), stable(v.exp()), stable(v.exp(), .001),
                                        v.exp().sum(1) > 1]))
    e, diff, fixed, conservative, excess = torch.cat(rows).T
    result = {}
    for name, mask in (("all", e >= 0), ("disagree", diff.bool())):
        z = e[mask]
        result[name] = dict(n=len(z), above_one=int(excess[mask].sum()),
                            stable=int(fixed[mask].sum()), conservative=int(conservative[mask].sum()),
                            stable_share=float(z@fixed[mask]/z.sum()),
                            conservative_share=float(z@conservative[mask]/z.sum()))
    save(folder/"margin1.json", dict(packet=sha(pkt), report=result))
    print(k, result, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    for key in MODELS:
        audit(key)

"""Frozen comparisons of single-action rewards and exact candidate gradients."""
from collections import defaultdict
import math
from statistics import fmean
import sys

import torch

from v77_context import diagnostics
from v77_stage import BASE, save, sha
from v78_stage import first, aligned_masks


def js_reward(log_ratio):
    """The negative JS first variation at the student, evaluated on one action."""
    return .5 * (torch.logaddexp(log_ratio, torch.zeros_like(log_ratio)) - math.log(2.))


def expected(student, teacher, temperature, top_p):
    """Model top-p sampling WITHIN the observed candidates. No omitted mass imputation."""
    if temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling settings")
    lp = student.double().log_softmax(-1)
    p = lp.exp()
    q = (lp/temperature).softmax(-1)
    if top_p < 1:
        sorted_q, index = q.sort(dim=-1, descending=True)
        keep = sorted_q.cumsum(-1)-sorted_q < top_p
        q = torch.zeros_like(q).scatter(-1, index, sorted_q*keep)
        q = q/q.sum(-1, keepdim=True)
    a = teacher.double().log_softmax(-1)-lp
    def update(reward):
        qr = q*reward
        return qr-p*qr.sum(-1, keepdim=True)
    return q, dict(js=update(js_reward(a)), reverse=update(a), bounded=update(2*(a/2).tanh()))


def audit(k):
    folder = BASE/k/"u78_shared"
    rows, flags, g, _, a = first(k)
    masks = [torch.as_tensor(m, dtype=torch.bool) & (torch.arange(len(m)) < min(len(m)-1, 8192))
             for m in aligned_masks(k, rows, flags)]
    raw = {}
    for name, fun in (("bounded", lambda x: 2*(x/2).tanh()), ("js", js_reward)):
        values = [fun(x.double()).masked_fill(~m, 0.) for x, m in zip(a, masks, strict=True)]
        topic = defaultdict(lambda: ([], []))
        for v, m, (qid, good, bad) in zip(values, masks, flags, strict=True):
            if good or bad:
                topic[qid][int(good)].append(float(v[m].mean()))
        gaps = [fmean(p)-fmean(n) for n, p in topic.values() if n and p]
        h, r = torch.cat(values), torch.cat(g)
        # Use the raw means. diagnostics() also reports an unrelated second tanh.
        marks = {key: {s: x[s] for s in ("n", "negative", "mean", "mean_abs")}
                 for key, x in diagnostics(k, values, masks, signed=True).items()}
        raw[name] = dict(energy=float(h@h), flips=int((r*(r+h)<0).sum()), mixed=len(gaps),
                         higher=sum(x>0 for x in gaps), gap=fmean(gaps), marks=marks)
    src = folder/"support1.pt"
    pkt = folder/"step1.pt"
    data = torch.load(src, weights_only=True, map_location="cpu")["inputs"]
    task = torch.load(pkt, weights_only=True, map_location="cpu")
    assert task["support_sources"]["student"] == sha(src) and task["rows"] == rows
    sl, tl = [], []
    for i, z in task["support"].items():
        assert torch.equal(data[i]["ids"], z["ids"])
        assert torch.equal(data[i]["pos"][:, 0], z["positions"])
        sl.append(data[i]["lp"])
        tl.append(z["teacher"])
    s, t = torch.cat(sl).double(), torch.cat(tl).double()
    mass = s.exp().sum(-1)
    _, reference = expected(s, t, 1., 1.)
    q, sampled = expected(s, t, .7, .8)
    fixed = (q>0).sum(-1)==1
    result = {}
    for name in reference:
        u, v = [z[name]*mass[:, None] for z in (reference, sampled)]
        result[name] = dict(cosine=float((u*v).sum()/(u.norm()*v.norm())),
                            norm_ratio=float(v.norm()/u.norm()),
                            fixed_energy=float(u[fixed].square().sum()/u.square().sum()),
                            relative_error=float((v-u).norm()/u.norm()))
    out = dict(rollout=sha(BASE/k/"vanilla/step1.pt"), candidates=sha(pkt), raw=raw,
               n=len(s), fixed=int(fixed.sum()), conditional=result)
    print(k, out, flush=True)
    save(folder/"sampling1.json", out)


if __name__ == "__main__":
    torch.set_num_threads(3)
    for student in sys.argv[1:]:
        audit(student)

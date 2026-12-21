"""Frozen comparison of conditional JS with equal priors and priors given membership in K."""
from collections import defaultdict
import sys

import torch

from v77_stage import BASE, DEST, MODELS, ByteLevelCodec, read, save, sha, tokenizer
from v78_offsets import cases
from v78_support_report import direction


def directions(student, teacher):
    s, t = student.double(), teacher.double()
    p, q = s.log_softmax(-1), t.log_softmax(-1)
    mass = s.logsumexp(-1, keepdim=True).exp()
    return (.5*mass*direction(p, torch.logaddexp(p, q)),
            .5*mass*direction(p, torch.logaddexp(s, t)))


def audit(k, step):
    root = BASE/k
    folder = root/"u78_js"
    path = (root/"u78_shared" if step == 1 else folder)/f"support{step}.pt"
    packet = folder/f"step{step}.pt"
    src = torch.load(path, weights_only=True, map_location="cpu")
    data = torch.load(packet, weights_only=True, map_location="cpu")
    assert data["support_sources"]["student"] == sha(path) and data["arm"] == "u78_js"
    labels = read(DEST/f"{k}_text.json") if step == 1 else None
    codes = ByteLevelCodec(tokenizer(MODELS[k]))
    stats, marks = [], defaultdict(list)
    aggregate = torch.zeros((2, codes.support_size), dtype=torch.double)
    for i, item in data["support"].items():
        z = src["inputs"][i]
        ids, ix = item["ids"].long(), item["positions"].long()
        assert torch.equal(ix, z["pos"][:, 0]) and torch.equal(ids, z["ids"])
        s, t = z["lp"].double(), item["teacher"].double()
        a, b = directions(s, t)
        y = torch.tensor(data["rows"][i]["token_ids"])
        hit = (ids == y[ix, None])
        stats.append(torch.column_stack((s.exp().sum(-1), t.exp().sum(-1),
                                         a.square().sum(-1), (a*b).sum(-1), b.square().sum(-1))))
        for j, d in enumerate((a, b)):
            aggregate[j].index_add_(0, ids.flatten(), d.flatten())
        if labels:
            assert y.tolist() == labels[i]["y"]
            observed = torch.stack([(hit*d).sum(-1) for d in (a, b)], dim=-1)
            for tag, j in cases(k, i, labels[i], codes, ix):
                marks[tag].append(observed[j].tolist() if j is not None else [0., 0.])
    sm, tm, aa, ab, bb = torch.cat(stats).T
    if max(sm.max(), tm.max()) > 1.001:
        raise ValueError("Invalid mass")
    report = {}
    for name, mask in (("all", sm >= 0), ("teacher_small", tm < .1), ("student_small", sm < .1),
                       ("both_high", (sm > .9) & (tm > .9))):
        x, y, z = [float(v[mask].sum()) for v in (aa, ab, bb)]
        report[name] = dict(n=int(mask.sum()), old=x, new=z, cosine=y/(x*z)**.5 if x*z else None,
                            difference=(x+z-2*y)/float(aa.sum()))
    summary = {}
    for tag, vals in marks.items():
        v = torch.tensor(vals, dtype=torch.double)
        summary[tag] = dict(n=len(v), mean=v.mean(0).tolist(), absolute=v.abs().mean(0).tolist(),
                            negative=(v < 0).sum(0).tolist())
    result = dict(binding=sha(packet), report=report, marks=summary, aggregate=aggregate.norm(dim=1).tolist())
    save(folder/f"prior{step}.json", result)
    print(k, step, report, result["aggregate"], flush=True)
    if labels:
        for tag in ("review_error", "calculation_error", "style"):
            print(tag, summary.get(tag), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for k in sys.argv[1:]:
        for step in (1, 2):
            audit(k, step)

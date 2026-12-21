"""Frozen scale comparisons over the original training prefixes and support scores."""
from collections import defaultdict
import math

import torch

from v77_stage import BASE, DEST, MODELS, ByteLevelCodec, read, save, sha, tokenizer
from v78_confidence import features
from v78_js_mass import directions
from v78_offsets import cases


def normalize(x):
    sd = x.std(-1, correction=0, keepdim=True)
    if not torch.isfinite(sd).all() or (sd < 1.e-8).any():
        raise ValueError("Cannot normalize a flat or invalid candidate set")
    return (x-x.mean(-1, keepdim=True))/sd, sd


def compare(s, t):
    """Negative derivatives w.r.t. raw student logits. Membership mass is held fixed."""
    s, t = s.double(), t.double()
    if s.ndim != 2 or s.shape != t.shape:
        raise ValueError("Incompatible candidates")
    u, a = normalize(s)
    v, _ = normalize(t)
    # Differentiate through the student's mean and SD for unit standardization.
    z = .5*directions(u.log_softmax(-1), v)[0]*s.logsumexp(-1, keepdim=True).exp()
    proj = (z-z.mean(-1, keepdim=True)-u*(u*z).mean(-1, keepdim=True))/a
    return dict(half=.5*directions(s, t)[0], unit=proj, matched=.5*directions(s, v*a)[0])


def audit(k, *, variants_for=compare, output="standardize1.json", use_ids=False):
    d = BASE/k/"u78_half"
    src = d.parent/"u78_shared/support1.pt"
    packet = d/"step1.pt"
    t = torch.load(packet, weights_only=True, map_location="cpu")
    assert t["arm"] == "u78_half" and t["support_sources"]["student"] == sha(src)
    s = torch.load(src, weights_only=True, map_location="cpu")["inputs"]
    assert s.keys() == t["support"].keys()
    codes = ByteLevelCodec(tokenizer(MODELS[k]))
    text = read(DEST/f"{k}_text.json")
    marks = defaultdict(lambda: defaultdict(list))
    arrays = defaultdict(list)
    scales = []
    for i, r in t["support"].items():
        x = s[i]
        pos, ids = r["positions"].long(), r["ids"].long()
        assert torch.equal(pos, x["pos"][:, 0]) and torch.equal(ids, x["ids"])
        assert text[i]["y"] == t["rows"][i]["token_ids"]
        sample = ids == torch.tensor(text[i]["y"])[pos, None]
        labels = list(cases(k, i, text[i], codes, pos))
        student, teacher = x["lp"].double(), r["teacher"].double()
        ratio = student.std(-1)/teacher.std(-1)
        short = student[:, :8].std(-1)/teacher[:, :8].std(-1)
        scales.append(torch.stack((ratio, (short/ratio).log().abs()), dim=1))
        variants = variants_for(student, teacher, ids) if use_ids else variants_for(student, teacher)
        for name, update in variants.items():
            f = features(student, teacher, sample, update)
            dot = (update*variants["half"]).sum(-1)
            arrays[name].append(torch.column_stack((f[:, 3:], dot, pos, student.exp().amax(-1),
                                                    teacher.exp().sum(-1), student.exp().sum(-1))))
            dx = (update*sample).sum(-1)
            for label, j in labels:
                marks[name][label].append(float(dx[j]) if j is not None else 0.)
    all_data = {name: torch.cat(v) for name, v in arrays.items()}
    target = all_data["half"][:, 2].sum()
    report = {}
    for name, a in all_data.items():
        dh, dy, e, dot, j, p, tm, sm = a.T
        factor = float((target/e.sum()).sqrt())
        info = dict(energy=float(e.sum()), factor=factor, cosine=float(dot.sum()/(target*e.sum()).sqrt()),
                    first=float(e[j<20].sum()/e.sum()), concentrated=float(e.topk(len(e)//100).values.sum()/e.sum()),
                    certain=float(e[p>.99].sum()/e.sum()), entropy=float(dh.mean())*factor,
                    sampled=float(dy.mean())*factor)
        if output != "standardize1.json":
            info.update(low_teacher=float(e[tm < .1].sum()/e.sum()), low_student=float(e[sm < .1].sum()/e.sum()))
        info["marks"] = {label: dict(n=len(vals), negative=sum(v<0 for v in vals),
                                      mean=sum(vals)*factor/len(vals), magnitude=sum(map(abs, vals))*factor/len(vals))
                         for label, vals in marks[name].items()}
        report[name] = info
    z = torch.cat(scales)
    stats = dict(ratio=torch.quantile(z[:, 0], torch.tensor([.05, .5, .95], dtype=z.dtype)).tolist(),
                 ratio8_twice=float((z[:, 1] > math.log(2.)).double().mean()))
    save(d/output, dict(binding=sha(packet), report=report, scale=stats))
    print(k, len(z), stats, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    for key in MODELS:
        audit(key)

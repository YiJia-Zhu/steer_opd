"""Diagnose which shared log-odds differences generalize as a token bias across questions."""
import argparse
from bisect import bisect_right
from collections import defaultdict

import torch

from v77_annotations import calculations, layout, manual_marks
from v77_stage import BASE, DEST, MODELS, TRAIN, ByteLevelCodec, read, save, sha, tokenizer


def bias(ids, lp, teacher, ridge=1., tol=1.e-8):
    """Minimize sum m Var_p(log T - log S - b) + ridge ||b||² by preconditioned CG."""
    if (not ids.shape == lp.shape == teacher.shape or ids.ndim != 2 or not len(ids)
            or ridge <= 0 or ids.min() < 0 or not (torch.isfinite(lp).all() and torch.isfinite(teacher).all())):
        raise ValueError("Invalid inputs for shared token calibration")
    p = lp.double().softmax(-1)
    w = lp.double().exp()
    zeros = w.new_zeros(int(ids.max())+1)

    def reduce(x):
        return zeros.clone().index_add_(0, ids.flatten(), x.flatten())

    def centered(x):
        return reduce(w*(x-(p*x).sum(-1, keepdim=True)))

    b = zeros.clone()
    residual = centered(teacher.double()-lp.double())
    diagonal = ridge+reduce(w*(1-p))
    d = residual/diagonal
    old = residual@d
    threshold = max(float(residual.norm()), 1.)*tol
    for step in range(128):
        if residual.norm() <= threshold:
            return b, step
        h = centered(d[ids])+ridge*d
        alpha = old/(d@h)
        b.add_(d, alpha=float(alpha))
        residual.sub_(h, alpha=float(alpha))
        z = residual/diagonal
        new = residual@z
        d = z+(new/old)*d
        old = new
    raise ArithmeticError("Token calibration did not converge")


def cases(key, i, r, codec, pos, *, horizon=8192):
    text = r["text"]
    offsets = [0]
    for t in r["y"][:-1]:
        offsets.append(offsets[-1]+len(codec.raw[t]))
    assert codec.bytes(r["y"][:-1]) == text.encode()
    index = dict(zip(pos.tolist(), range(len(pos)), strict=True))
    seen = set()
    assert r["i"] == i
    for char, label, annot, _ in list(manual_marks(key, r))+list(calculations(text))+list(layout(text)):
        j = bisect_right(offsets, len(text[:char].encode()))-1
        if (j, label) in seen or j >= horizon:
            continue
        seen.add((j, label))
        yield ("style" if label == "style" else annot+"_"+label), index.get(j)


def audit(key):
    folder = BASE/key/"u78_shared"
    packet = folder/"step1.pt"
    job = torch.load(packet, map_location="cpu", weights_only=True)
    path = folder/"support1.pt"
    assert sha(path) == job["support_sources"]["student"]
    s = torch.load(path, map_location="cpu", weights_only=True)["inputs"]
    codec = ByteLevelCodec(tokenizer(MODELS[key]))
    data = read(DEST/f"{key}_text.json")
    questions = read(TRAIN)[:32]
    flags = read(folder.parent/"grades1.json")["flags"]
    groups = defaultdict(list)
    batches = []
    n = 0
    for i, col in job["support"].items():
        pos, ids = col["positions"].long(), col["ids"].long()
        assert torch.equal(ids, s[i]["ids"]) and torch.equal(pos, s[i]["pos"][:, 0])
        q_idx = data[i]["q"]
        assert data[i]["y"] == job["rows"][i]["token_ids"] and questions[q_idx]["id"] == flags[i][0]
        for name, u in cases(key, i, data[i], codec, pos):
            groups[name].append(-1 if u is None else u+n)
        batches.append((ids, s[i]["lp"].double(), col["teacher"].double(), pos,
                        torch.tensor(data[i]["y"])[pos], torch.full_like(pos, q_idx)))
        n += len(ids)
    ids, lp, tp, pos, token, q = (torch.cat(x) for x in zip(*batches, strict=True))
    p = lp.softmax(-1)
    w = lp.exp()
    obs = ids == token[:, None]
    out = {}
    for name in ("plain", "fit", "heldout"):
        delta = tp-lp
        iters = []
        if name == "fit":
            b, count = bias(ids, lp, tp)
            delta -= b[ids]
            iters.append(count)
        if name == "heldout":
            for split in range(2):
                keep = q%2 != split
                b, count = bias(ids[keep], lp[keep], tp[keep])
                offsets = lp.new_zeros(codec.support_size)
                offsets[:len(b)] = b
                delta[~keep] -= offsets[ids[~keep]]
                iters.append(count)
        centered = delta-(delta*p).sum(-1, keepdim=True)
        d = w*centered
        agg = d.new_zeros(codec.support_size).index_add_(0, ids.flatten(), d.flatten())
        if name == "fit":
            torch.testing.assert_close(agg[:len(b)], b, atol=1.e-5, rtol=1.e-5)
        energy = d.square().sum(-1)
        actual = torch.cat(((d*obs).sum(-1), d.new_zeros(1)))
        marks = {}
        for group, indices in groups.items():
            x = actual[indices]
            marks[group] = [len(x), int((x < 0).sum()), float(x.mean()), float(x.abs().mean())]
        out[name] = dict(iters=iters, variance=float((w*centered.square()).sum()), energy=float(energy.sum()),
                         early=float(energy[pos<20].sum()/energy.sum()), net=float(agg.norm()), marks=marks)
        print(key, name, out[name], flush=True)
    save(folder/"offset_audit1.json", dict(packet=sha(packet), report=out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+", choices=MODELS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for key in args.keys:
        audit(key)

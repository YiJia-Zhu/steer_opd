"""Compare JS and one quarter triangular discrimination on the exact same causal rows."""
from collections import defaultdict
import sys

import torch

from v77_stage import BASE, DEST, MODELS, ByteLevelCodec, read, save, sha, tokenizer
from v78_confidence import agreement, features
from v78_js_mass import directions
from v78_offsets import cases


def triangular(s, t):
    """Negative derivative of 1/4 sum (p-q)^2/(p+q) under the student softmax."""
    p, q = s.double().log_softmax(-1), t.double().log_softmax(-1)
    z = (q-p).sigmoid().square()
    return s.double().exp()*(z-(p.exp()*z).sum(-1, keepdim=True))


def audit(k, step):
    root = BASE/k
    folder = root/"u78_js"
    path = (root/"u78_shared" if step == 1 else folder)/f"support{step}.pt"
    packet = folder/f"step{step}.pt"
    data = torch.load(packet, weights_only=True, map_location="cpu")
    assert sha(path) == data["support_sources"]["student"] and data["arm"] == "u78_js"
    inputs = torch.load(path, weights_only=True, map_location="cpu")["inputs"]
    assert inputs.keys() == data["support"].keys()
    text = read(DEST/f"{k}_text.json") if step == 1 else None
    codec = ByteLevelCodec(tokenizer(MODELS[k])) if text else None
    groups, labels = defaultdict(list), defaultdict(list)
    for i, z in data["support"].items():
        inp = inputs[i]
        j, ids = z["positions"].long(), z["ids"].long()
        assert torch.equal(j, inp["pos"][:, 0]) and torch.equal(ids, inp["ids"])
        y = data["rows"][i]["token_ids"]
        hit = torch.tensor(y)[j, None] == ids
        s, t = inp["lp"].double(), z["teacher"].double()
        a, b = directions(s, t)[0], triangular(s, t)
        pair = torch.stack([features(s, t, hit, d)[:, 3:] for d in (a, b)], dim=-1)
        common = agreement(s, t)[0]
        high = (s.exp().sum(-1) > .9) & (t.exp().sum(-1) > .9)
        for key, mask in dict(all=j >= 0, disjoint=~common, agree=common, high_differ=high & ~common).items():
            groups[key].append((pair[mask], (a[mask]*b[mask]).sum()))
        if text:
            assert text[i]["y"] == y
            actual = torch.stack([(hit*d).sum(-1) for d in (a, b)], dim=-1)
            for key, loc in cases(k, i, text[i], codec, j):
                labels[key].append(actual[loc] if loc is not None else torch.zeros_like(actual[0]))
    results = {}
    for name, group in groups.items():
        pairs = torch.cat([p for p, c in group])
        delta, obs = pairs.mean(0)[:2]
        e = pairs[:, 2].sum(0)
        cos = sum(c for p, c in group)/e.prod().sqrt()
        results[name] = dict(n=len(pairs), energy=e.tolist(), entropy=delta.tolist(), observed=obs.tolist(),
                             cosine=float(cos))
    ref = read(folder/f"confidence{step}.json")
    assert ref["binding"] == sha(packet)
    assert abs(results["all"]["energy"][0] - ref["report"]["all"]["energy"]) < 1e-6
    scale = (results["all"]["energy"][1]/results["all"]["energy"][0])**.5
    table = {}
    for key, items in labels.items():
        v = torch.stack(items)
        # Include both simple reductions of JS as controls alongside triangular.
        m = torch.column_stack((v[:, 0], v[:, 0]*.5, v[:, 0]*scale, v[:, 1]))
        table[key] = dict(n=len(m), negative=(m < 0).sum(0).tolist(), mean=m.mean(0).tolist(),
                          magnitude=m.abs().mean(0).tolist())
    save(folder/f"triangular{step}.json", dict(binding=sha(packet), scale=scale, report=results, marks=table))
    print(k, step, round(scale, 4), results["all"], results["high_differ"], flush=True)
    for key in ("review_error", "style", "calculation_error"):
        if key in table:
            print(key, table[key]["n"], table[key]["negative"], [round(x, 6) for x in
                  table[key]["magnitude" if key == "style" else "mean"]], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for k in sys.argv[1:]:
        for step in (1, 2):
            audit(k, step)

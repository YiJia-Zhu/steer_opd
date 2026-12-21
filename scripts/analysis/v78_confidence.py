"""Separate ranking disagreements from confidence changes on fixed training prefixes."""
import sys
from collections import defaultdict

import torch

from v77_stage import BASE, DEST, MODELS, ByteLevelCodec, read, save, sha, tokenizer
from v78_offsets import cases
from v78_positions import logp_changes, teacher_update


def entropy(lp):
    return -(lp.exp()*lp).sum(-1)


def agreement(s, t):
    """Treat a shared maximum as agreement even if argmax tie-breaking differs."""
    a = s == s.amax(-1, keepdim=True)
    b = t == t.amax(-1, keepdim=True)
    common = (a & b).any(-1)
    unique = (a.sum(-1) == 1) & (b.sum(-1) == 1)
    return common, unique


def features(s, t, hit, d):
    lp, lq = s.log_softmax(-1), t.log_softmax(-1)
    hs, ht = entropy(lp), entropy(lq)
    # dH under a direct logit update, using only the conditional distribution.
    entropy_change = -(lp.exp()*(lp + hs[:, None])*d).sum(-1)
    observed = logp_changes(s, d, hit)[1]
    return torch.column_stack((hs, ht, (hs-ht).abs(), entropy_change, observed, d.square().sum(-1)))


def summarize(arrays):
    a = torch.cat(arrays)
    hs, ht, gap, delta, obs, energy = a.mean(0).tolist()
    return dict(n=len(a), hs=hs, ht=ht, gap=gap, delta=delta, obs=obs, energy=energy*len(a))


def audit(k, step, arm):
    base = BASE/k
    folder = base/arm
    from v78_full import load_student
    source = base/"u78_shared" if step == 1 and arm != "u78_full" else folder
    packet = folder/f"step{step}.pt"
    job = torch.load(packet, weights_only=True, map_location="cpu")
    assert job["arm"] == arm and job["step"] == step
    assert job["support_sources"] == read(source/f"coverage{step}.json")["hashes"]
    scores = load_student(source, step, job["support_sources"])["inputs"]
    assert scores.keys() == job["support"].keys()
    text = read(DEST/f"{k}_text.json") if step == 1 else None
    codec = ByteLevelCodec(tokenizer(MODELS[k])) if text else None
    groups, ties = defaultdict(list), defaultdict(list)
    for i, z in job["support"].items():
        u = scores[i]
        j, ids = z["positions"].long(), z["ids"].long()
        assert torch.equal(j, u["pos"][:, 0]) and torch.equal(ids, u["ids"])
        y = job["rows"][i]["token_ids"]
        hit = (torch.tensor(y)[j, None] == ids)
        s, t = u["lp"].double(), z["teacher"].double()
        d = teacher_update(s, t, arm)
        a = features(s, t, hit, d)
        agree = s.argmax(-1) == t.argmax(-1)
        confident = (s.exp().sum(-1) > .9) & (t.exp().sum(-1) > .9)
        masks = dict(all=j >= 0, agree=agree, differ=~agree, high=confident,
                     high_agree=confident & agree, high_differ=confident & ~agree)
        for key, mask in masks.items():
            groups[key].append(a[mask])
        common, unique = agreement(s, t)
        for key, mask in dict(tied=~unique, disjoint=~common, distinct=unique,
                              distinct_differ=unique & ~common, high_differ=confident & ~common,
                              high_agree=confident & common).items():
            ties[key].append(a[mask])
        if text:
            assert y == text[i]["y"]
            horizon = len(y)-1 if arm == "u78_full" else 8192
            for key, offset in cases(k, i, text[i], codec, j, horizon=horizon):
                if offset is not None:
                    groups[key].append(a[offset:offset+1])
    table = {key: summarize(items) for key, items in groups.items() if sum(map(len, items))}
    ref = read(folder/f"positions{step}.json")
    assert ref["binding"] == sha(packet)
    assert abs(table["all"]["obs"]-ref["report"]["all"]["sampled"]) < 1.e-9
    save(folder/f"confidence{step}.json", dict(binding=sha(packet), report=table))
    sensitivity = {key: summarize(items) for key, items in ties.items() if sum(map(len, items))}
    save(folder/f"ties{step}.json", dict(binding=sha(packet), report=sensitivity))
    print(k, arm, step, "tie-check", [(name, u["n"], round(u["obs"], 6), round(u["energy"], 3))
                                     for name, u in sensitivity.items()], flush=True)
    print(k, arm, step, flush=True)
    for key in ("all", "agree", "differ", "high", "high_agree", "high_differ",
                "review_error", "review_valid", "calculation_error", "style"):
        if key in table:
            x = table[key]
            print(key, x["n"], *[round(x[v], 6) for v in ("hs", "ht", "delta", "obs", "energy")])


if __name__ == "__main__":
    torch.set_num_threads(2)
    for item in sys.argv[1:]:
        student, arm, step = item.split("/")
        audit(student, int(step), arm)

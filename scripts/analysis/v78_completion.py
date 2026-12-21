"""Offline result-gradient comparisons at fixed actions and model probabilities."""
from collections import Counter, defaultdict

import torch

from v77_stage import BASE, read, save, sha
from v78_result_js import factors
from v78_stage import outcome


def weights(flags):
    """Use the same formula for all graded trajectories in a batch."""
    if set(Counter(q for q, _, _ in flags).values()) != {4} or any(p and m for _, p, m in flags):
        raise ValueError("Need four mutually exclusive verdicts per question")
    n = Counter(q for q, p, m in flags if p or m)
    k = Counter(q for q, p, _ in flags if p)
    for q, p, m in flags:
        if not (p or m):
            yield None
            continue
        raw = 2*(int(p)-k[q]/4)
        within = 2*(int(p)-k[q]/n[q])
        yield dict(raw=raw, valid=within, scale=raw*n[q]/4, shrink=within+(raw-within)*n[q]/4)


def study(k, step):
    base = BASE/k
    folder = base/"u78_both"
    packet = folder/f"step{step}.pt"
    score = base/"u78_observed/energy1.pt" if step == 1 else folder/"energy2.pt"
    data, rec = (torch.load(p, weights_only=True, map_location="cpu") for p in (packet, score))
    grade = (base if step == 1 else folder)/f"grades{step}.json"
    assert data["grades"] == sha(grade) and data["arm"] == "u78_both" and data["step"] == step
    if step == 1:
        assert rec["binding"] == sha(base/"vanilla/step1.pt") and rec["grades"] == sha(grade)
        assert rec["model"] in data["originals"]
    else:
        assert rec["packet"] == sha(packet) and rec["model"] == data["parent"]
    flags = read(grade)["flags"]
    assert set(rec["scores"]) == {i for i, (_, p, m) in enumerate(flags) if p or m}
    n = Counter(q for q, p, m in flags if p or m)
    failed = {q for q, _, m in flags if m}
    g, denom = outcome(flags, data["rows"])
    assert denom == data["denominator"] and all(torch.equal(x, y) for x, y in zip(g, data["weights"], strict=True))
    agg, groups = defaultdict(Counter), defaultdict(Counter)
    for i, (r, (q, good, bad)) in enumerate(zip(weights(flags), flags, strict=True)):
        if not r:
            assert not g[i].any()
            continue
        assert (g[i] == r["raw"]).all()
        scores = rec["scores"][i].double()
        assert scores.shape == (len(g[i]), 3) and torch.isfinite(scores).all()
        chosen, norm, _ = scores.T
        e = float((norm*factors(1-chosen.sqrt())["js"].square()).sum())
        for name, w in r.items():
            z = e*w*w
            groups[name][q] += z
            agg[name].update(total=z, positive=z*good, negative=z*bad, alone=z*(n[q] == 1),
                             unpaired=z*(q not in failed), cross=e*w*r["raw"])
    report = {}
    for name, s in agg.items():
        total = s["total"]
        report[name] = dict(norm_ratio=(total/agg["raw"]["total"])**.5,
                            cosine=s["cross"]/(total*agg["raw"]["total"])**.5,
                            lone=s["alone"]/total, unpaired=s["unpaired"]/total,
                            peak=max(groups[name].values())/total,
                            kept_negative=s["negative"]/agg["raw"]["negative"],
                            kept_positive=s["positive"]/agg["raw"]["positive"], total=total)
    save(folder/f"completion{step}.json", dict(packet=sha(packet), source=sha(score),
                                               n_single=sum(v == 1 for v in n.values()), report=report))
    return report


def first_marks(k):
    """Check the joint result and teacher derivative at pre-existing first-batch marks."""
    from v77_stage import DEST, MODELS, ByteLevelCodec, tokenizer
    from v78_offsets import cases
    from v78_temperature import softened

    d = BASE/k
    folder = d/"u78_both"
    paths = [folder/"step1.pt", d/"u78_shared/support1.pt", d/"u78_observed/energy1.pt"]
    t, s, rec = (torch.load(p, weights_only=True, map_location="cpu") for p in paths)
    assert t["support_sources"]["student"] == sha(paths[1]) and rec["grades"] == sha(d/"grades1.json") == t["grades"]
    assert rec["binding"] == sha(d/"vanilla/step1.pt") and rec["model"] in t["originals"]
    w = list(weights(read(d/"grades1.json")["flags"]))
    rows = read(DEST/f"{k}_text.json")
    codec = ByteLevelCodec(tokenizer(MODELS[k]))
    table = defaultdict(list)
    columns = ["raw", "valid", "scale", "shrink"]
    for i, m in t["support"].items():
        y = torch.tensor(t["rows"][i]["token_ids"])
        assert rows[i]["y"] == y.tolist()
        j, b = m["positions"].long(), s["inputs"][i]
        assert torch.equal(m["ids"], b["ids"]) and torch.equal(b["pos"][:, 0], j)
        v = torch.zeros(len(y), dtype=torch.double)
        v[j] = (softened(b["lp"], m["teacher"], .7, .7)*(b["ids"] == y[j, None])).sum(-1)
        a = rec["scores"][i][:, 0].double().sqrt()
        u = factors(1-a)["js"]*a
        for name, idx in cases(k, i, rows[i], codec, torch.arange(len(y)-1)):
            if idx is not None and (name.startswith("review_") or name == "style"):
                table[name].append([float(1000*(u[idx]*w[i][col]+v[idx])) for col in columns])
    report = {}
    for key, items in table.items():
        vals = torch.tensor(items, dtype=torch.double)
        report[key] = dict(count=len(items), mean=vals.mean(0).tolist(), abs=vals.abs().mean(0).tolist())
    save(folder/"completion_marks1.json", dict(packet=sha(paths[0]), columns=columns, report=report))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for student in ("granite", "qwen", "deepseek"):
        for j in (1, 2):
            if j == 2 and not (BASE/student/"u78_both/energy2.pt").is_file():
                continue
            for label, values in study(student, j).items():
                print(student, j, label, *(round(v, 4) for v in values.values()))
        first_marks(student)

"""Offline effect of a single smoothed baseline on the original half-JS trajectories."""
from collections import Counter, defaultdict
from statistics import fmean

import torch

from v77_stage import BASE, MODELS, read, save, sha
from v78_js_mass import directions
from v78_positions import logp_changes
from v78_stage import outcome


def weights(flags, prior=.5):
    """Symmetric Beta prior, with the likelihood formed from valid verdicts only."""
    if prior <= 0 or not flags or set(Counter(q for q, _, _ in flags).values()) != {4}:
        raise ValueError("Expected a positive prior and groups of four")
    valid = Counter(q for q, a, b in flags if a or b)
    wins = Counter(q for q, a, b in flags if a)
    result = []
    for q, ok, bad in flags:
        if ok and bad:
            raise ValueError("Ambiguous verdict")
        p = (wins[q]+prior)/(valid[q]+2*prior)
        result.append(2*(int(ok)-p) if ok or bad else 0.)
    return result


def native_bounds(lp, hit):
    """Tight up to the unknown tail, for observed actions present in the support."""
    if lp.shape != hit.shape or lp.ndim != 2 or not (hit.sum(-1) == 1).all():
        raise ValueError("Expected the observed action exactly once")
    p = lp.double().exp()
    total = p.sum(-1)
    if (total > 1.001).any():
        raise ValueError("Inconsistent candidate mass")
    p = p/total[:, None].clamp_min(1.)
    low = (hit.double()-p).square().sum(-1)
    return low, low+(1-p.sum(-1)).square()


def audit(k, step):
    root = BASE/k
    d = root/"u78_half"
    pkt, grade = d/f"step{step}.pt", (root if step == 1 else d)/f"grades{step}.json"
    src = (root/"u78_shared" if step == 1 else d)/f"support{step}.pt"
    job, data = (torch.load(path, map_location="cpu", weights_only=True) for path in (pkt, src))
    flags = read(grade)["flags"]
    assert job["grades"] == sha(grade) and job["support_sources"]["student"] == sha(src)
    assert job["arm"] == "u78_half" and job["step"] == step
    g, denom = outcome(flags, job["rows"])
    assert job["denominator"] == denom
    assert all(torch.equal(a, b) for a, b in zip(g, job["weights"], strict=True))
    wins = Counter(q for q, ok, _ in flags if ok)
    loss = Counter(q for q, _, bad in flags if bad)
    modes = dict(four=[float(x[0]) for x in g], valid=[2*(int(ok)-wins[q]/(wins[q]+loss[q]))
                 if ok or bad else 0. for q, ok, bad in flags], jeffreys=weights(flags), laplace=weights(flags, 1.))
    rows = defaultdict(list)
    for i, z in job["support"].items():
        q, ok, bad = flags[i]
        assert ok or bad
        x = data["inputs"][i]
        j, ids = z["positions"].long(), z["ids"]
        assert torch.equal(x["pos"][:, 0], j) and torch.equal(x["ids"], ids)
        hit = ids == torch.tensor(job["rows"][i]["token_ids"])[j, None]
        inside = hit.any(-1)
        s, t = x["lp"].double()[inside], z["teacher"].double()[inside]
        hit = hit[inside]
        low, high = native_bounds(s, hit)
        teacher = logp_changes(s, .5*directions(s, t)[0], hit)[1]
        # The observed coordinate of grad log p_y is not the full directional derivative.
        category = "solved" if wins[q] == 4 else "no_win" if wins[q] == 0 else "rest"
        for key, values in modes.items():
            a = values[i]
            lower, upper = (low, high) if a >= 0 else (high, low)
            for name in ("all", category):
                rows[key, name].append([len(s), float((teacher+a*lower).sum()), float((teacher+a*upper).sum()),
                                        float(low.sum())*a*a, float(high.sum())*a*a])
    out = {}
    for key, values in modes.items():
        groups = Counter()
        positive, negative, unpaired = 0., 0., 0.
        for (q, ok, bad), a, y in zip(flags, values, g, strict=True):
            length = len(y)
            groups[q] += a*a*length
            positive += max(a, 0.)*length
            negative -= min(a, 0.)*length
            if not loss[q] and wins[q] < 4:
                unpaired += a*length
        r = dict(positive=positive, negative=negative, no_negative=unpaired/positive,
                 peak=max(groups.values())/sum(groups.values()))
        for tag in ("all", "solved", "no_win", "rest"):
            n, a, b, e, f = torch.tensor(rows[key, tag], dtype=torch.double).sum(0).tolist()
            assert a <= b and n > 0
            r[tag] = dict(n=int(n), delta=[a/n, b/n], g2=[e, f])
        out[key] = r
        print(k, step, key, *[round(x, 3) for x in (positive/negative, r["no_negative"], r["peak"])],
              *[[round(y*1000, 3) for y in r[tag]["delta"]] for tag in ("solved", "no_win")],
              [round(v, 1) for v in r["all"]["g2"]], flush=True)
    save(d/f"posterior{step}.json", dict(packet=sha(pkt), results=out))


def inspect_marks(k):
    """Actual logit coordinate at marked actions, including unshared actions."""
    from v77_context import native_scores
    from v77_stage import ByteLevelCodec, DEST, tokenizer
    from v78_offsets import cases

    root = BASE/k
    pkt, src = root/"u78_half/step1.pt", root/"u78_shared/support1.pt"
    job, data = (torch.load(path, map_location="cpu", weights_only=True) for path in (pkt, src))
    assert job["support_sources"]["student"] == sha(src) and job["grades"] == sha(root/"grades1.json")
    flags = read(root/"grades1.json")["flags"]
    transcript = read(DEST/f"{k}_text.json")
    codec = ByteLevelCodec(tokenizer(MODELS[k]))
    raw = native_scores(k, root, [len(x) for x in job["weights"]])
    score = dict(four=[float(w[0]) for w in job["weights"]], jeffreys=weights(flags), laplace=weights(flags, 1.))
    marks = defaultdict(lambda: defaultdict(list))
    for i, z in job["support"].items():
        y = torch.tensor(job["rows"][i]["token_ids"])
        assert transcript[i]["y"] == y.tolist() and raw[i][0].shape == y.shape
        j = z["positions"].long()
        x = data["inputs"][i]
        assert torch.equal(x["ids"], z["ids"]) and torch.equal(x["pos"][:, 0], j)
        hit = x["ids"] == y[j, None]
        r, c = torch.where(hit)
        teacher = torch.zeros(len(y), dtype=torch.double)
        teacher[j] = (.5*directions(x["lp"], z["teacher"])[0]*hit).sum(-1)
        act = raw[i][0].double().clone()
        act[j[r]] = x["lp"][r, c].double()
        assert torch.isfinite(act).all() and act.max() <= 1.e-5
        for label, idx in cases(k, i, transcript[i], codec, torch.arange(len(y)-1)):
            if idx is None or (not label.startswith("review_") and label != "style"):
                continue
            for name, w in score.items():
                marks[label][name].append(float(teacher[idx]-w[i]*act[idx].expm1()))
    report = {}
    for label, cols in marks.items():
        report[label] = {name: dict(n=len(v), negative=sum(x < 0 for x in v),
                                    mean=fmean(v), magnitude=fmean(map(abs, v))) for name, v in cols.items()}
        print(k, label, len(cols["four"]),
              [round(1000*m["magnitude" if label == "style" else "mean"], 3)
               for m in report[label].values()], flush=True)
    save(root/"u78_half/posterior_marks1.json", dict(packet=sha(pkt), report=report))


if __name__ == "__main__":
    torch.set_num_threads(3)
    for student in MODELS:
        for batch in (1, 2):
            audit(student, batch)
        inspect_marks(student)

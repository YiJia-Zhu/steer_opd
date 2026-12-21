"""Frozen single-action outcome scores under CE, normalized JS and generalized CE."""
from collections import Counter, defaultdict
import math

import torch

from v77_stage import BASE, DEST, MODELS, ByteLevelCodec, read, save, sha, tokenizer
from v78_offsets import cases
from v78_stage import outcome
from v78_temperature import softened


def factors(p):
    """Negative logit gradients in units of the original score vector e_y - p."""
    if not torch.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Bad chosen-token probabilities")
    return dict(ce=torch.ones_like(p), js=(p*p.log1p()-torch.xlogy(p, p))/math.log(2),
                sqrt=p.sqrt(), linear=p)


def full_second(k):
    """Measure result-gradient concentration, including actions outside teacher support."""
    folder = BASE/k/"u78_both"
    packet, replay = folder/"step2.pt", folder/"energy2.pt"
    job, data = (torch.load(f, weights_only=True, map_location="cpu") for f in (packet, replay))
    assert job["arm"] == "u78_both" and job["step"] == 2
    assert data["packet"] == sha(packet) and data["model"] == job["parent"]
    assert job["grades"] == sha(folder/"grades2.json")
    flags = read(folder/"grades2.json")["flags"]
    g, denom = outcome(flags, job["rows"])
    assert denom == job["denominator"] and all(torch.equal(w, z) for w, z in zip(g, job["weights"], strict=True))
    assert set(data["scores"]) == {i for i, (_, ok, bad) in enumerate(flags) if ok or bad}
    has_wrong = {q for q, _, bad in flags if bad}
    totals, by_question = defaultdict(Counter), defaultdict(Counter)
    for i, values in data["scores"].items():
        q, ok, _ = flags[i]
        assert values.shape == (len(g[i]), 3) and torch.isfinite(values).all()
        chosen, norm, _ = values.double().T
        for name, scale in factors(1-chosen.sqrt()).items():
            e = (g[i].double()*scale).square()*norm
            mass = float(e.sum())
            totals[name].update(total=mass, tail=float(e[8192:].sum()), positive=mass*ok,
                                unpaired=mass*(q not in has_wrong), eos=float(e[-1]))
            by_question[name][q] += mass
    report = {}
    for name, c in totals.items():
        largest, top = by_question[name].most_common(1)[0]
        report[name] = dict(total=c["total"], top=largest, peak=top/c["total"],
                            unpaired_of_positive=c["unpaired"]/c["positive"],
                            **{key: c[key]/c["total"] for key in ("positive", "unpaired", "tail", "eos")})
    save(folder/"full_second.json", dict(source=sha(replay), packet=sha(packet), report=report))
    return report


def observed_second(k):
    """Compare CE and JS on identical observed actions in the second batch."""
    folder = BASE/k/"u78_both"
    path, src = folder/"step2.pt", folder/"support2.pt"
    job, data = (torch.load(f, weights_only=True, map_location="cpu") for f in (path, src))
    assert job["arm"] == "u78_both" and job["support_sources"]["student"] == sha(src)
    assert data["model"] == job["parent"] and job["grades"] == sha(folder/"grades2.json")
    flags = read(folder/"grades2.json")["flags"]
    g, denom = outcome(flags, job["rows"])
    assert denom == job["denominator"] and all(torch.equal(w, z) for w, z in zip(g, job["weights"], strict=True))
    n = Counter()
    table = defaultdict(Counter)
    for i, z in job["support"].items():
        q = flags[i][0]
        if not g[i].any():
            continue
        x = data["inputs"][i]
        j = z["positions"].long()
        assert torch.equal(x["ids"], z["ids"]) and torch.equal(x["pos"][:, 0], j)
        y = torch.tensor(job["rows"][i]["token_ids"])
        row, col = torch.where(x["ids"] == y[j, None])
        p = x["lp"][row, col].double().exp().clamp_max(1.)
        n.update(active=len(y), shared=len(j), observed=len(p))
        table["raw"][q] += float(g[i].square().sum())
        table["observed_raw"][q] += float(g[i][j[row]].square().sum())
        for name, scale in factors(p).items():
            table[name][q] += float((g[i][j[row]]*scale*(1-p)).square().sum())
    largest = table["raw"].most_common(1)[0][0]
    summaries = {tag: dict(total=sum(c.values()), raw_peak_share=c[largest]/sum(c.values()),
                           peak=max(c.values())/sum(c.values()), top=c.most_common(1)[0][0])
                 for tag, c in table.items()}
    result = dict(packet=sha(path), counts=dict(n), stats=summaries)
    save(folder/"observed_second.json", result)
    print(k, result)


def audit(k):
    root = BASE/k
    folder = root/"u78_cold"
    paths = [folder/"step1.pt", root/"u78_shared/support1.pt", root/"u78_observed/energy1.pt"]
    job, data, energy = (torch.load(p, weights_only=True, map_location="cpu") for p in paths)
    assert job["arm"] == "u78_cold" and job["support_sources"]["student"] == sha(paths[1])
    assert job["grades"] == energy["grades"] == sha(root/"grades1.json")
    assert energy["binding"] == sha(root/"vanilla/step1.pt")
    assert {energy["model"], data["model"]} <= set(job["originals"])
    assert set(energy["scores"]) == set(job["support"])
    flags = read(root/"grades1.json")["flags"]
    g, denom = outcome(flags, job["rows"])
    assert denom == job["denominator"] and all(torch.equal(w, z) for w, z in zip(g, job["weights"], strict=True))
    fails = Counter(q for q, ok, bad in flags if bad)
    transcript = read(DEST/f"{k}_text.json")
    codec = ByteLevelCodec(tokenizer(MODELS[k]))
    total, per_question, marks = defaultdict(Counter), defaultdict(Counter), defaultdict(lambda: defaultdict(list))
    for i, z in job["support"].items():
        q, ok, bad = flags[i]
        y = torch.tensor(job["rows"][i]["token_ids"])
        assert (ok or bad) and y.tolist() == transcript[i]["y"]
        a, b, _ = energy["scores"][i].double().T
        raw = g[i].double()
        labels = list(cases(k, i, transcript[i], codec, torch.arange(len(y)-1)))
        x = data["inputs"][i]
        j = z["positions"].long()
        assert torch.equal(x["ids"], z["ids"]) and torch.equal(x["pos"][:, 0], j)
        teacher = torch.zeros(len(y), dtype=torch.double)
        hit = x["ids"] == y[j, None]
        teacher[j] = (softened(x["lp"], z["teacher"], .7, .7)*hit).sum(-1)
        for name, multiplier in factors(1-a.sqrt()).items():
            w = raw*multiplier
            e = w.square()*b
            c = total[name]
            c["energy"] += float(e.sum())
            c["cross"] += float((w*raw*b).sum())
            c["pos" if ok else "neg"] += float(e.sum())
            if not fails[q]:
                c["no_wrong"] += float(e.sum())
            c["late"] += float(e[8192:].sum())
            per_question[name][q] += float(e.sum())
            for label, idx in labels:
                if idx is not None and (label.startswith("review_") or label == "style"):
                    marks[name][label].append((float(w[idx]*a[idx].sqrt()), float(teacher[idx])))
    report = {}
    for name, c in total.items():
        ratio = math.sqrt(c["energy"]/total["ce"]["energy"])
        entry = dict(energy=c["energy"], scale=ratio, cosine=c["cross"]/c["energy"]*ratio,
                     unpaired=c["no_wrong"]/c["energy"], peak=max(per_question[name].values())/c["energy"],
                     pos=c["pos"]/c["energy"], late=c["late"]/c["energy"], marks={})
        for label, m in marks[name].items():
            u, v = torch.tensor(m, dtype=torch.double).T
            combined = torch.stack((u+v, u/ratio+v))
            entry["marks"][label] = dict(n=len(m), mean=combined.mean(-1).tolist(),
                                         abs=combined.abs().mean(-1).tolist())
        report[name] = entry
        print(k, name, *(round(entry[field], 4) for field in ("scale", "cosine", "unpaired", "peak", "pos", "late")),
              {label: [round(1000*t, 2) for t in v["abs" if label == "style" else "mean"]]
               for label, v in entry["marks"].items() if label != "review_attempt"}, flush=True)
    save(folder/"result_js1.json", dict(binding=sha(paths[0]), scores=sha(paths[2]), report=report))


if __name__ == "__main__":
    torch.set_num_threads(3)
    for student in MODELS:
        audit(student)

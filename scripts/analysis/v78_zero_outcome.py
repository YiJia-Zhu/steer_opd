"""Measure teacher pressure on solved and unsolved questions on frozen u78_half rows."""
from collections import Counter, defaultdict

import torch
from v77_stage import BASE, MODELS, read, save, sha
from v78_js_mass import directions
from v78_positions import logp_changes
from v78_stage import outcome
from v78_temperature import softened


def audit(k, step):
    root = BASE/k
    d = root/"u78_half"
    pkt, grades = d/f"step{step}.pt", (root if step == 1 else d)/f"grades{step}.json"
    src = (root/"u78_shared" if step == 1 else d)/f"support{step}.pt"
    job, data = (torch.load(path, map_location="cpu", weights_only=True) for path in (pkt, src))
    assert job["grades"] == sha(grades) and job["support_sources"]["student"] == sha(src)
    assert job["arm"] == "u78_half" and job["step"] == step
    flags = read(grades)["flags"]
    g, denom = outcome(flags, job["rows"])
    assert denom == job["denominator"]
    assert all(torch.equal(a, b) for a, b in zip(g, job["weights"], strict=True))
    wins = Counter(q for q, ok, _ in flags if ok)
    rows = defaultdict(list)
    for i, col in job["support"].items():
        q, ok, bad = flags[i]
        assert ok or bad
        assert (not g[i].any()) == (wins[q] in (0, 4))
        x = data["inputs"][i]
        j, ids = col["positions"].long(), col["ids"]
        assert torch.equal(x["pos"][:, 0], j) and torch.equal(x["ids"], ids)
        hit = ids == torch.tensor(job["rows"][i]["token_ids"])[j, None]
        s, t = x["lp"].double(), col["teacher"].double()
        a, b = .5*directions(s, t)[0], softened(s, t, .7, .7)
        p, r = (logp_changes(s, u, hit)[1] for u in (a, b))
        rows[wins[q]].append((q, torch.stack((a.square().sum(), b.square().sum(),
                                               p.sum(), r.sum(), p.abs().sum(), r.abs().sum(),
                                               p.new_tensor(len(j))))))
    totals = {m: torch.stack([x for _, x in items]).sum(0) for m, items in rows.items()}
    all_e, all_c = sum(totals.values())[:2].tolist()
    ref = read(d/f"positions{step}.json")
    assert ref["binding"] == sha(pkt) and abs(ref["report"]["all"]["energy"]-all_e) < 1.e-6
    assert abs(sum(float(v[0]) for m, v in totals.items() if m in (0, 4))/all_e
               - ref["report"]["zero"]["share"]) < 1.e-7
    out = {}
    for m, sums in sorted(totals.items()):
        x, y, z, w, az, aw, n = sums.tolist()
        out[str(m)] = dict(questions=len({q for q, _ in rows[m]}), n=int(n), half=x/all_e,
                           cold=y/all_c, dy=z/n, dy_cold=w/n, magnitude=az/n, magnitude_cold=aw/n)
    save(d/f"pressure{step}.json", dict(packet=sha(pkt), report=out))
    print(k, step, [(m, r["questions"], *[round(r[j]*100, 2) for j in ("half", "cold")],
                     *[round(r[j]*1000, 4) for j in ("dy", "dy_cold", "magnitude", "magnitude_cold")])
                    for m, r in out.items() if m in ("0", "4")], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    for key in MODELS:
        for stage in (1, 2):
            audit(key, stage)

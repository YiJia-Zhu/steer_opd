"""Direct effect of the candidate update on the same prefix, before the model Jacobian."""
import sys

import torch

from v77_stage import BASE, read, save, sha
from v78_js_mass import directions
from v78_stage import shared_outcome


def logp_changes(lp, step, hit):
    """Directional derivatives of log P(an excluded token) and log P(the sampled token)."""
    if not lp.shape == step.shape == hit.shape or hit.ndim != 2 or (hit.sum(-1) > 1).any():
        raise ValueError("Bad observed action")
    excluded = -(lp.exp()*step).sum(-1)
    return excluded, excluded + (hit*step).sum(-1)


def teacher_update(s, t, arm):
    if arm in ("u78_cold", "u78_both", "u78_loo"):
        from v78_temperature import softened
        return softened(s, t, .7, .7)
    if arm == "u78_skew":
        from v78_forward import tilted
        return tilted(s, t, .9)
    js, prior = directions(s, t)
    return {"u78_js": js, "u78_prior": prior, "u78_half": .5*js, "u78_token": js,
            "u78_valid": .5*js, "u78_fisher": .5*js, "u78_pure": .5*js, "u78_full": .5*js}[arm]


def audit(k, arm, batch):
    root = BASE/k
    folder = root/arm
    from v78_full import load_student
    source = root/"u78_shared" if batch == 1 and arm != "u78_full" else folder
    path = folder/f"step{batch}.pt"
    job = torch.load(path, weights_only=True, map_location="cpu")
    grades = (root if batch == 1 else folder)/f"grades{batch}.json"
    assert job["arm"] == arm and job["step"] == batch and sha(grades) == job["grades"]
    assert job["support_sources"] == read(source/f"coverage{batch}.json")["hashes"]
    inp = load_student(source, batch, job["support_sources"])["inputs"]
    assert inp.keys() == job["support"].keys()
    flags = read(grades)["flags"]
    if arm == "u78_fisher":
        from v78_fisher import verify
        g, denom = verify(folder, batch)
    else:
        g, denom = shared_outcome(flags, job["rows"], arm)
    assert job["denominator"] == denom
    records = []
    for i, row in enumerate(job["rows"]):
        assert torch.equal(g[i], job["weights"][i])
        _, good, bad = flags[i]
        if not (good or bad):
            assert i not in inp
            continue
        if i not in inp:
            continue
        z = job["support"][i]
        jj, ids = z["positions"].long(), z["ids"].long()
        assert torch.equal(jj, inp[i]["pos"][:, 0]) and torch.equal(ids, inp[i]["ids"])
        y = torch.tensor(row["token_ids"])
        assert int(jj[-1]) < len(y)-1 and not (ids == y[-1]).any()
        lp = inp[i]["lp"].double()
        d = teacher_update(lp, z["teacher"], arm)
        hit = ids == y[jj, None]
        excluded, sampled = logp_changes(lp, d, hit)
        records.append(torch.column_stack((jj, torch.full_like(jj, len(y)-1), g[i][jj],
                                          d.square().sum(-1), excluded, sampled)))
    j, n, w, e, excluded, sampled = torch.cat(records).T
    report = {}
    for tag, mask in {"all": j >= 0, "first20": j < 20, "last20": n-j <= 20,
                      "interior": (j >= 20) & (n-j > 20), "late": j >= 4096,
                      "suffix": j >= 8192, "long": n >= 4096, "zero": w == 0, "zero_long": (n >= 4096) & (w == 0),
                      "long_last20": (n >= 4096) & (n-j <= 20)}.items():
        if mask.any():
            report[tag] = dict(n=int(mask.sum()), energy=float(e[mask].sum()),
                               share=float(e[mask].sum()/e.sum()), outside=float(excluded[mask].mean()),
                               sampled=float(sampled[mask].mean()), inner=float((sampled*w)[mask].sum()))
    if arm == "u78_both":
        # The action probability outside the shared set was not saved.
        for r in report.values():
            r["ce_reference_inner"] = r.pop("inner")
    old = folder/f"logit_audit{batch}.json"
    if old.exists():
        assert abs(read(old)["report"][arm[4:]]["energy"]-report["all"]["energy"]) < 1.e-6
    save(folder/f"positions{batch}.json", dict(binding=sha(path), report=report))
    print(k, arm, batch, {name: [r["n"], round(100*r["share"], 2), round(r["outside"]*1000, 3),
                                 round(r["sampled"]*1000, 3)] for name, r in report.items()}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for item in sys.argv[1:]:
        student, arm, step = item.split("/")
        audit(student, arm, int(step))

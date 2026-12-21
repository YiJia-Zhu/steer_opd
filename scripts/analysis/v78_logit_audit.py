"""Diagnose shared-candidate gradients on the frozen training batch, before the network Jacobian."""
from collections import Counter, defaultdict
import sys

import torch
from v77_stage import BASE, DEST, MODELS, ByteLevelCodec, read, save, sha, tokenizer
from v78_offsets import cases
from v78_js_mass import directions
from v78_support_report import direction


def divergence_updates(s, t):
    """Negative derivatives of reverse KL and 4 JS, with the same local curvature at s=t."""
    sp = s.double().log_softmax(-1)
    tp = t.double().log_softmax(-1)
    m = s.double().exp().sum(-1, keepdim=True)
    return {"reverse": m*direction(sp, tp), "js4": 2*m*direction(sp, torch.logaddexp(sp, tp))}


def audit(k, step=1, arm="u78_shared"):
    folder = BASE/k/arm
    from v78_full import load_student
    source = BASE/k/"u78_shared" if step == 1 and arm != "u78_full" else folder
    pkt = folder/f"step{step}.pt"
    codes = ByteLevelCodec(tokenizer(MODELS[k]))
    job = torch.load(pkt, map_location="cpu", weights_only=True)
    assert job["arm"] == arm
    s = load_student(source, step, job["support_sources"])
    assert s["inputs"].keys() == job["support"].keys()
    mode = {"u78_js": "js", "u78_prior": "prior", "u78_shared": "js4",
            "u78_half": "half", "u78_token": "token", "u78_valid": "valid", "u78_fisher": "fisher",
            "u78_pure": "pure", "u78_full": "full", "u78_skew": "skew", "u78_cold": "cold",
            "u78_both": "both", "u78_loo": "loo"}[arm]
    stats = {"reverse": [], mode: []}
    data = read(DEST/f"{k}_text.json") if step == 1 else None
    marks = {key: defaultdict(list) for key in stats}
    aggregate = {key: torch.zeros(codes.support_size, dtype=torch.double) for key in stats}
    for i, col in job["support"].items():
        a = s["inputs"][i]
        ix, ids = col["positions"].long(), col["ids"].long()
        assert torch.equal(a["pos"][:, 0], ix) and torch.equal(a["ids"], ids)
        y = torch.tensor(job["rows"][i]["token_ids"])
        g = job["weights"][i][ix]
        lp = a["lp"].double()
        obs = (ids == y[ix, None]).double()
        horizon = len(y)-1 if arm == "u78_full" else 8192
        labels = list(cases(k, i, data[i], codes, ix, horizon=horizon)) if data else []
        updates = divergence_updates(lp, col["teacher"])
        if mode in ("js", "half", "token", "valid", "fisher", "pure", "full"):
            updates[mode] = updates.pop("js4")/(4 if mode in ("js", "token") else 8)
        elif mode == "prior":
            del updates["js4"]
            updates["prior"] = directions(lp, col["teacher"])[1]
        elif mode in ("skew", "cold", "both", "loo"):
            from v78_positions import teacher_update
            del updates["js4"]
            updates[mode] = teacher_update(lp, col["teacher"], arm)
        for key, d in updates.items():
            # Dot product with the full CE reference gradient, even for the bounded outcome arm.
            inner = ((obs-lp.exp())*d).sum(-1)*g
            energy = d.square().sum(-1)
            stats[key].append(torch.column_stack((ix, energy, inner, g, ids.gather(1, d.abs().argmax(-1, True)))))
            aggregate[key].index_add_(0, ids.flatten(), d.flatten())
            actual = (obs*d).sum(-1)
            for name, j in labels:
                marks[key][name].append(float(actual[j]) if j is not None else 0.)
    out = {}
    for key, pieces in stats.items():
        ix, e, inner, g, peak = torch.cat(pieces).T
        total = float(e.sum())
        top = e.topk(max(1, len(e)//100))
        agg = aggregate[key]
        def token(j):
            return codes.raw[j].decode("utf8", "backslashreplace")
        summary = dict(n=len(ix), energy=total, first20=float(e[ix<20].sum()/total),
                       first=float(e[ix == 0].sum()/total), avg_reward_inner=float(inner.sum()/total),
                       zero_reward=float(e[g==0].sum()/total), top_percent=float(top.values.sum()/total),
                       dominant=[[token(j), n] for j, n in Counter(peak[top.indices].long().tolist()).most_common(8)],
                       aggregate_norm=float(agg.norm()), top_bias=[[token(j), float(agg[j])]
                                                                  for j in agg.abs().topk(12).indices.tolist()])
        if arm == "u78_both":
            summary["avg_ce_reference_inner"] = summary.pop("avg_reward_inner")
        print(k, key, summary)
        out[key] = summary
    expected = read(source/f"mass{step}.json")["all"][1]
    assert abs(out["reverse"]["energy"] - expected) < 1e-6
    save(folder/f"logit_audit{step}.json", dict(packet=sha(pkt), report=out))
    if data:
        record = {}
        for key, groups in marks.items():
            record[key] = {name: dict(n=len(xs), negative=sum(x<0 for x in xs),
                                      mean=sum(xs)/len(xs), magnitude=sum(map(abs, xs))/len(xs))
                           for name, xs in groups.items()}
        for name, reference in read(source/"weighted_marks1.json").items():
            assert all(abs(record["reverse"][name][f]-x)<1.e-8 for f, x in reference.items())
        save(folder/"divergence_marks1.json", record)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for key in sys.argv[1:]:
        audit(key)

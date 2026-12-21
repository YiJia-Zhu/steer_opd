"""Sufficient test for a recorded action to be outside top-k then top-p on replay."""
import sys
import torch
from v77_stage import BASE, save, sha


def excluded(logp, actual, margin=0., k=20, nucleus=.8, temp=.7):
    if logp.ndim != 2 or actual.shape != (len(logp),) or k < 1 or not 0 < nucleus < 1 or temp <= 0 or margin < 0:
        raise ValueError("Invalid sample policy or observations")
    if not torch.isfinite(logp).all() or not torch.isfinite(actual).all():
        raise ValueError("Invalid log probabilities")
    # If y survives top-k, all d strictly better tokens are present and the
    # remaining k-d slots have mass <= (k-d) times the weight of y, except
    # any other tokens better than y, which only increase the better fraction.
    gaps = logp.double() - actual.double()[:, None] - margin
    higher = gaps > 0.
    d = higher.sum(1)
    ratio = ((gaps/temp).exp()*higher).sum(1)
    return (d >= k) | (ratio > (k-d)*nucleus/(1.-nucleus))


def audit(k, arm, step):
    folder = BASE/k/arm
    from v78_full import load_student
    source = BASE/k/"u78_shared" if step == 1 and arm != "u78_full" else folder
    packet = folder/f"step{step}.pt"
    task = torch.load(packet, map_location="cpu", weights_only=True)
    scores = load_student(source, step, task["support_sources"])
    assert task["step"] == step and task["arm"] == arm and scores["inputs"].keys() == task["support"].keys()
    parts = []
    for i, x in scores["inputs"].items():
        row = task["rows"][i]
        ix, ids = x["pos"][:, 0], x["ids"]
        assert torch.equal(ix, task["support"][i]["positions"]) and torch.equal(ids, task["support"][i]["ids"])
        # Compare only logits computed in the same forward pass. Report absent cases separately.
        matches = ids == torch.tensor(row["token_ids"])[ix, None]
        assert matches.sum(1).max() <= 1
        j, col = torch.where(matches)
        lp = x["lp"][j]
        observed = x["lp"][j, col]
        pos = ix[j]+len(row["prompt_token_ids"])
        g = task["weights"][i][ix[j]].double()
        if arm == "u78_both":
            from v78_result_js import factors
            g = g*factors(observed.double().exp().clamp_max(1.))["js"]
        e = (g*observed.double().expm1()).square()
        parts.append(torch.column_stack((pos, excluded(lp, observed), excluded(lp, observed, 1.), e)))
    pos, outside, strong, energy = torch.cat(parts).T
    if (strong > outside).any():
        raise ValueError("Invalid robustness check")
    report = {}
    for name, mask in dict(all=pos>=0, early=pos<4096, late=pos>=4096, before=(pos>=3584) & (pos<4096),
                           after=(pos>=4096) & (pos<4608), beyond=pos>=8192).items():
        e = energy[mask]
        if not len(e):
            continue
        report[name] = dict(n=len(e), excluded=int(outside[mask].sum()), strong=int(strong[mask].sum()),
                            share=float(e@outside[mask]/e.sum()) if e.sum() else None,
                            strong_share=float(e@strong[mask]/e.sum()) if e.sum() else None)
    save(folder/f"replay_support{step}.json", dict(packet=sha(packet), report=report))
    print(k, step, report, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for arg in sys.argv[1:]:
        student, arm, step = arg.split("/")
        audit(student, arm, int(step))

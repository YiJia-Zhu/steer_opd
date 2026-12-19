"""TOP-D reward/return controls for the two-update V7.7 experiment.

Xie et al., arXiv:2607.04751v2, Eqs. 5 and 8. With one full-batch
update per rollout the initial importance ratio is one. No reuse or
extra optimization steps are attributed to this control. Cross-tokenizer
inputs are aligned span scores, not normalized vocabulary probabilities.
"""
import argparse
import math
from collections import Counter, defaultdict
from statistics import mean

import torch

from v77_stage import (BASE, DEST, MODELS, ROOT, TEACHER, ByteLevelCodec, activate_verl,
                       packet, read, save, sha, tokenizer)


@torch.no_grad()
def proximal(x, alpha=.1):
    if not 0. < alpha <= 1.:
        raise ValueError("TOP-D interpolation must be in (0, 1]")
    if alpha == 1.:
        return x.detach()
    return torch.logaddexp(x + math.log(alpha), torch.full_like(x, math.log1p(-alpha)))


@torch.no_grad()
def topd(scores, masks, prompts, alpha=.1):
    """Compact each valid sequence first, including valid zero log ratios."""
    groups = defaultdict(list)
    returns, out = [], []
    for i, (x, m, prompt) in enumerate(zip(scores, masks, prompts, strict=True)):
        if x.ndim != 1 or x.shape != m.shape or m.dtype != torch.bool or not torch.isfinite(x[m]).all():
            raise ValueError("Invalid TOP-D scores or mask")
        reward = proximal(x[m], alpha)
        ret = reward.clone()
        if reward.numel() > 1:
            sums = reward[1:].flip(0).cumsum(0).flip(0)
            ret[:-1] += sums / torch.arange(sums.numel(), 0, -1, device=x.device)
        returns.append(ret)
        out.append(torch.zeros_like(x))
        groups[prompt].append(i)
    for indices in groups.values():
        flat = torch.cat([returns[i] for i in indices])
        if not flat.numel():
            continue
        mean, std = flat.mean(), flat.std(unbiased=False)
        for i in indices:
            out[i][masks[i]] = (returns[i] - mean) / (std + 1e-6)
    return out


def first_masks(k, rows):
    from dynamic_sv import repetitive_suffix_keep_length
    from steer_opd.training.losses import training_alignment

    student = ByteLevelCodec(tokenizer(MODELS[k]))
    teacher = ByteLevelCodec(tokenizer(TEACHER))
    masks = []
    for row, orig in zip(rows, read(DEST / f"{k}_text.json"), strict=True):
        y = row["token_ids"]
        assert y == orig["y"]
        stop = y[-1] if orig["normal"] else None
        plan = training_alignment(y, student, teacher, sampled_stop_id=stop)
        keep = repetitive_suffix_keep_length(y, student.eos, sampled_stop_id=stop)
        masks.append(torch.tensor(plan["alignment_mask"]) & (torch.arange(len(y)) < keep))
    return masks


def positive_proximal(positive, wrong):
    """Apply Eq. 5 only to errors. Match the OPD slope at zero against GRPO."""
    weights = []
    for p, a in zip(positive, wrong, strict=True):
        if p.shape != a.shape or (p < 0).any() or (p.any() and a.any()):
            raise ValueError("Require disjoint positive rewards and wrong-answer scores")
        f = (proximal(a.double()) / .1).to(a.dtype)
        weights.append(p + f.masked_fill(a == 0., 0.))
    return weights


def add_outcome(topd_advantages, outcomes):
    """Keep TOP-D intact. GRPO is a separate reward on native student tokens."""
    combined = []
    for t, g in zip(topd_advantages, outcomes, strict=True):
        if t.shape != g.shape or not torch.all(g == g[0]):
            raise ValueError("Expected a constant outcome on each response")
        combined.append(t + g)
    return combined


def prepare_anchored(k):
    folder = BASE / k
    t, g = [torch.load(folder / a / "step1.pt", map_location="cpu", weights_only=True)
            for a in ("topd", "grpo")]
    assert t["rows"] == g["rows"] and t["grades"] == g["grades"] == sha(folder / "grades1.json")
    assert t["denominator"] > 40000 and t["lr"] == g["lr"]
    packet(k, t["rows"], "anchored", add_outcome(t["weights"], g["weights"]),
           t["denominator"], lr=t["lr"])


def prepare_proximal(k):
    folder = BASE / k
    v = torch.load(folder / "vanilla/step1.pt", map_location="cpu", weights_only=True)
    r = torch.load(folder / "reverse/step1.pt", map_location="cpu", weights_only=True)
    s = torch.load(folder / "signals.pt", map_location="cpu", weights_only=True)
    assert v["rows"] == r["rows"] and v["grades"] == r["grades"] == sha(folder / "grades1.json")
    assert max(s["n"], 40000) == r["denominator"]
    flags = read(folder / "grades1.json")["flags"]
    for (_, good, bad), x, a, p in zip(flags, v["weights"], s["a"], s["pos"], strict=True):
        assert (good or not p.any()) and (torch.equal(a, x) if bad else not a.any())
    packet(k, v["rows"], "proximal", positive_proximal(s["pos"], s["a"]), r["denominator"], lr=v["lr"])


def group_diagnostics(flags, masks, raw, normalized, positive):
    """Separate mixed-question preferences from coverage when GRPO has no positive."""
    wins = Counter(q for q, good, _ in flags if good)
    questions = [q for q, _, _ in flags]
    residual_masks = [mask & bool(bad and not wins[q])
                      for (q, _, bad), mask in zip(flags, masks, strict=True)]
    residual = topd(raw, residual_masks, questions)
    norms = [float(torch.cat(weights).double().norm()) for weights in (positive, residual)]
    mixed = {}
    for name, values in [("raw", raw), ("mix", [proximal(a.double()) for a in raw]), ("topd", normalized)]:
        by_question = defaultdict(lambda: ([], []))
        for (q, good, bad), m, a in zip(flags, masks, values, strict=True):
            if (good or bad) and m.any():
                by_question[q][int(good)].append(float(a[m].double().mean()))
        gaps = [mean(pos)-mean(neg) for neg, pos in by_question.values() if pos and neg]
        mixed[name] = dict(preferred=sum(x > 0 for x in gaps), total=len(gaps),
                           mean_gap=mean(gaps) if gaps else None)
    mass = missing = usable = 0.
    for (q, _, bad), z in zip(flags, normalized, strict=True):
        norm_sq = float(z.double().square().sum())
        mass += norm_sq
        if not wins[q]:
            missing += norm_sq
            if bad:
                usable += norm_sq
    return dict(mixed=mixed, groups_no_pos=len(set(questions))-len(wins),
                nonempty=len({q for q, m in zip(questions, residual_masks, strict=True) if m.any()}),
                wrong=sum(int(m.any()) for m in residual_masks), tokens=sum(int(m.sum()) for m in residual_masks),
                topd_no_pos=missing/mass if mass else None, normal_no_pos=usable/mass if mass else None,
                norm_over_positive=norms[1]/norms[0] if norms[0] else None)


def diagnose(k, write_packet=False):
    folder = BASE / k
    source = folder / "vanilla/step1.pt"
    v = torch.load(source, weights_only=True, map_location="cpu")
    assert v["grades"] == sha(folder / "grades1.json") and v["arm"] == "vanilla" and v["step"] == 1
    flags = read(folder / "grades1.json")["flags"]
    masks = first_masks(k, v["rows"])
    assert sum(int(m.sum()) for m in masks) == v["denominator"]
    assert all(not x[~m].any() for x, m in zip(v["weights"], masks, strict=True))
    scores = topd(v["weights"], masks, [q for q, _, _ in flags])
    if write_packet:
        packet(k, v["rows"], "topd", scores, v["denominator"], lr=v["lr"])
    s = torch.load(folder / "signals.pt", weights_only=True, map_location="cpu")
    groups = group_diagnostics(flags, masks, v["weights"], scores, s["pos"])
    valid = torch.cat(masks)
    wrong, abnormal = [torch.cat([torch.full_like(m, flag) for m, flag in zip(masks, branch, strict=True)])[valid]
                       for branch in ([bad for _, _, bad in flags], [not (ok or bad) for _, ok, bad in flags])]
    x, z = [torch.cat(arr)[valid].double() for arr in (v["weights"], scores)]
    a, b = [torch.cat(s[role])[valid][wrong].double() for role in ("a", "b")]
    assert torch.equal(x[wrong], a)
    r = a - b
    assert int(wrong.sum()) == s["n"] - sum(p.numel() for p in s["pos"] if p.any())
    def summary(y, base):
        mass = y.square().sum()
        return dict(norm_ratio=float(y.norm() / base.norm()), cosine=float(torch.cosine_similarity(y, base, 0)),
                    negative_tail_share=float(y[base < -2].square().sum() / mass),
                    positive_share=float(y[y > 0].square().sum() / mass), flips=int((base*y < 0).sum()),
                    min=float(y.min()), max=float(y.max()))
    out = dict(source=sha(source), signals=sha(folder / "signals.pt"), valid=int(valid.sum()),
               wrong=int(wrong.sum()), abnormal=int(abnormal.sum()), raw=summary(x, x),
               immediate=summary(proximal(x), x), normalized=summary(z, x),
               abnormal_mass=[float(y[abnormal].square().sum() / y.square().sum()) for y in (x, z)],
               reverse=summary(r, r), proximal_reverse=summary(proximal(r), r),
               difference=summary(proximal(a) - proximal(b), r))
    save(folder / "topd_audit.json", out)
    save(folder / "topd_coverage.json", dict(source=sha(folder / "topd_audit.json"), groups=groups))
    print(k, out, flush=True)


def natural_forks():
    """Compare local actions at equal slope at zero. No future for a single fork."""
    src = ROOT / "scripts/analysis/figures/motivation_DAPO/fig_v77_natural_forks.json"
    data = read(src)
    assert data["logp_order"] == ["plain", "same", "shuffled", "teacher"]
    rows = [r for r in data["records"] if r["aligned"]]
    plain, same, shuffled, teacher = torch.tensor(
        [[p["logp"] for p in r["arms"]] for r in rows], dtype=torch.float64).unbind(dim=-1)
    a, b, u = teacher - plain, same - plain, shuffled - plain
    error = torch.tensor([r["label"] == "error" for r in rows])
    style = torch.tensor([r["label"] == "style" for r in rows])
    assert (error ^ style).all()
    result = dict(source=sha(src), math=int(error.sum()), style=int(style.sum()), methods={})
    for name, signal in {
        "a": a, "reverse": a-b, "shuffled": a-u,
        "external_proximal": proximal(a)/.1, "proximal_reverse": proximal(a-b)/.1,
        "difference": (proximal(a)-proximal(b))/.1,
        "difference_shuffled": (proximal(a)-proximal(u))/.1,
    }.items():
        d = signal[:, 1] - signal[:, 0]
        result["methods"][name] = dict(correct=int((d[error] > 1e-5).sum()),
                                       ties=int((d[error].abs() <= 1e-5).sum()),
                                       math_abs=float(d[error].abs().mean()),
                                       style_abs=float(d[style].abs().mean()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+", choices=MODELS)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--proximal", action="store_true")
    action.add_argument("--anchored", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    activate_verl()
    save(BASE / "topd_forks.json", natural_forks())
    for key in args.keys:
        if args.anchored:
            prepare_anchored(key)
        elif args.proximal:
            prepare_proximal(key)
        else:
            diagnose(key, args.prepare)

"""Assemble training advantages at exact common byte boundaries and audit every branch."""
import argparse
from collections import Counter

import torch
import v77_policy

from v77_stage import (ALL_ROWS, BASE, MODELS, TEACHER, TOPD_ARMS, DEST, ByteLevelCodec, activate_verl, add_negative, bound,
                       credit_med, filter_only, fuse, gate_packet, graded_weights, identity, packet, positive_credit, prepare_geometry, read, rewards,
                       rows_for, save, sha, tokenizer)
from dynamic_sv import repetitive_suffix_keep_length
from steer_opd.math_data import prompt_ids
from steer_opd.training.losses import _span_means, distillation_loss, training_alignment
from v7 import solution_manifest


def materialize(k, arm=None):
    step = 2 if arm else 1
    folder = BASE / k / arm if arm else BASE / k
    tok = tokenizer(MODELS[k])
    student = ByteLevelCodec(tok)
    teacher = ByteLevelCodec(tokenizer(TEACHER))
    rows, _ = rows_for(k, tok, arm)
    model = bound(folder / "step1.pt", folder / "update1.json")["updated_model"] if arm else identity(k)
    if k == "qwen" and not arm and read(folder / "student.result.json")["model"] == read(DEST / "qwen_remote.json")["content_id"]:
        model = read(DEST / "qwen_remote.json")["content_id"]
    tm = solution_manifest("data/opd/dapo_tpass_splits_manifest_v1.json")["teacher_model_content_id"]
    ss = bound(folder / "student.json", folder / "student.result.json", model)["scores"]
    tt = bound(folder / "teacher.json", folder / "teacher.result.json", tm)["scores"]
    student_rows = read(folder / "student.json")["inputs"]
    teacher_rows = read(folder / "teacher.json")["inputs"]
    expected = {str(i) for i, r in enumerate(rows) if arm in ALL_ROWS or r["sv_student_negative"]}
    if arm in v77_policy.ARMS:
        reward, reward_denom = rewards(rows)
        expected = {str(i) for i, g in enumerate(reward)
                    if v77_policy.selected(arm, g.any(), rows[i]["sv_student_negative"])}
    if arm in ("credit", "credit_med", "graded", "gate"):
        reward, reward_denom = rewards(rows)
        expected = {str(i) for i, g in enumerate(reward)
                    if g[0] > 0 or (arm != "credit" and rows[i]["sv_student_negative"])}
    assert set(ss) == set(tt) == set(student_rows) == set(teacher_rows) == expected
    pos, _ = rewards(rows, positive_only=True)
    n, n_vanilla = sum(w.numel() for w in pos if w.any()), 0
    a, b, vanilla, masks = [], [], [], []
    support = [] if arm in v77_policy.CAPS else None
    for i, r in enumerate(rows):
        j = str(i)
        y = r["token_ids"]
        empty = torch.zeros(len(y))
        if support is not None:
            support.append(empty)
        if j not in expected:
            a.append(empty)
            b.append(empty)
            vanilla.append(empty)
            continue
        plan = training_alignment(y, student, teacher, sampled_stop_id=r.get("sampled_stop_id"))
        assert student_rows[j]["p"] == r["prompt_token_ids"] and student_rows[j]["y"] == y
        assert teacher_rows[j]["y"] == plan["native_response_ids"]["teacher"]
        assert teacher_rows[j]["p"] == list(prompt_ids(teacher.tokenizer, r["question"], arm in v77_policy.THINK))
        keep = repetitive_suffix_keep_length(y, student.eos, sampled_stop_id=r.get("sampled_stop_id"))
        s = torch.tensor(ss[j]["p"])
        response = torch.arange(len(y)) < keep
        masks.append(torch.tensor(plan["alignment_mask"]) & response)
        if not masks[-1].any():
            vanilla.append(empty)
            a.append(empty)
            b.append(empty)
            continue
        scored = distillation_loss(plan, s, torch.tensor(tt[j]), response_mask=response)
        vanilla.append(scored.advantages)
        n_vanilla += scored.valid_tokens
        if support is not None:
            use_ref = arm == "readcap" and r["sv_student_negative"]
            assert bool(student_rows[j]["ref"]) == use_ref and ("ref" in ss[j]) == use_ref
            lp = torch.tensor(ss[j]["ref"]) if use_ref else s
            assert len(lp) == len(y)
            support[i] = _span_means(plan, lp, "student", empty.clone())
            continue
        if arm == "peer":
            assert bool(student_rows[j]["ref"]) == bool(r["sv_student_negative"] and reward[i].any())
            if not student_rows[j]["ref"]:
                b.append(empty)
                continue
        elif arm in v77_policy.ARMS:
            assert not student_rows[j]["ref"]
            continue
        if arm == "proximal":
            assert r["sv_student_negative"] and not student_rows[j]["ref"]
            a.append(scored.advantages)
            n += scored.valid_tokens
        elif r["sv_student_negative"] and arm not in ("vanilla", *TOPD_ARMS):
            assert student_rows[j]["ref"] and len(ss[j]["ref"]) == len(y)
            ref = torch.tensor(ss[j]["ref"])
            delta = (_span_means(plan, ref, "student", empty.clone())
                     - _span_means(plan, s, "student", empty.clone()))
            a.append(scored.advantages)
            b.append(delta.masked_fill(~scored.alignment_mask, 0))
            n += scored.valid_tokens
        else:
            a.append(empty)
            b.append(empty)
    if arm in v77_policy.ARMS:
        flags = read(folder / "grades2.json")["flags"]
        weights, denominator = v77_policy.credit(arm, flags, vanilla, b if arm == "peer" else None,
                                                 support=support)
        assert denominator >= reward_denom
        packet(k, rows, arm, weights, denominator, step=step)
        return
    if arm == "credit_med":
        flags = read(folder / "grades2.json")["flags"]
        weights = credit_med(flags, reward, vanilla, a, b)
        packet(k, rows, arm, weights, max(n, 40000), step=step)
        return
    if arm == "gate":
        gate_packet(k, rows, reward, vanilla, pos, a, b, n, reward_denom, step=step)
        return
    if arm == "graded":
        packet(k, rows, arm, graded_weights(reward, vanilla, a, b), max(n, 40000), step=step)
        return
    if arm == "proximal":
        from v77_topd import positive_proximal
        packet(k, rows, arm, positive_proximal(pos, a), max(n, 40000), step=step)
        return
    if arm in TOPD_ARMS:
        from v77_topd import add_outcome, topd
        assert len(masks) == len(rows) and sum(int(m.sum()) for m in masks) == n_vanilla
        weights = topd(vanilla, masks, [r["question_id"] for r in rows])
        if arm == "anchored":
            weights = add_outcome(weights, rewards(rows)[0])
        packet(k, rows, arm, weights, n_vanilla, step=step)
        return
    if arm == "credit":
        packet(k, rows, arm, positive_credit(reward, vanilla), reward_denom, step=step)
        return
    if arm in (None, "vanilla"):
        packet(k, rows, "vanilla", vanilla, n_vanilla, step=step)
    if arm != "vanilla":
        torch.save(dict(a=a, b=b, pos=pos, n=n, source=[sha(folder / name) for name in
                   ("student.result.json", "teacher.result.json")]), folder / "signals.pt")
        for method in ([arm] if arm else ["sensitivity", "reverse"]):
            if method == "filtered":
                flags = read(folder / "grades2.json")["flags"]
                weights = filter_only(flags, vanilla, a, b)
                packet(k, rows, method, weights, n_vanilla, step=step)
                continue
            weights = [p + fuse(method, x, y) for x, y, p in zip(a, b, pos, strict=True)]
            if method == "additive":
                weights = add_negative(weights, rewards(rows)[0])
            packet(k, rows, method, weights, max(n, 40000), step=step)


def audit(k):
    folder = BASE / k
    flags = read(folder / "grades1.json")["flags"]
    wins = Counter(q for q, ok, _ in flags if ok)
    path = folder / "signals.pt"
    signals = torch.load(path, map_location="cpu", weights_only=True)
    a, b, pos = [torch.cat(signals[key]).double() for key in ("a", "b", "pos")]
    missing = torch.cat([torch.full_like(w, not wins[q] and wrong, dtype=torch.bool)
                         for w, (q, _, wrong) in zip(signals["pos"], flags, strict=True)])
    assert torch.isfinite(a).all() and torch.isfinite(b).all() and not (a * pos).any()
    out = dict(signals=sha(path), rows=len(flags), no_positive=32-len(wins),
               positive_tokens=int((pos > 0).sum()), denom=signals["n"], methods={})
    for method, w in [("external", a), ("reverse", a-b), ("sensitivity", fuse("sensitivity", a, b))]:
        if method != "external":
            packet_data = torch.load(folder / method / "step1.pt", weights_only=True, map_location="cpu")
            torch.testing.assert_close(torch.cat(packet_data["weights"]).double(), pos+w, atol=3e-6, rtol=1e-6)
        total = float(w.square().sum())
        out["methods"][method] = dict(
            flipped=int((w*a < 0).sum()), no_pos_share=float(w[missing].square().sum()) / total,
            wrong_over_positive=(total / float(pos.square().sum()))**.5,
            positive_mass=float(w.clamp_min(0).sum()), negative_mass=float((-w).clamp_min(0).sum()),
            magnitude=float(w.abs().sum())/float(a.abs().sum()))
    save(folder / "audit.json", out)
    print(k, out, flush=True)


def tail_audit(k):
    """Compare credit tails before multiplication by the parameter Jacobian."""
    folder = BASE / k
    path = folder / "signals.pt"
    signals = torch.load(path, weights_only=True, map_location="cpu")
    a, b = [torch.cat(signals[key]).double() for key in ("a", "b")]
    n = signals["n"] - sum(w.numel() for w in signals["pos"] if w.any())
    r = a - b
    assert n >= ((a != 0) | (b != 0)).sum() and r.norm() > 0
    bounded = 2 * torch.tanh(r / 2)
    mass = r.square().sum()
    out = dict(source=sha(path), valid_wrong=n, mean=float(r.sum()) / n,
               fraction_below_minus_two=int((r < -2).sum()) / n,
               mass_below_minus_two=float(r[r < -2].square().sum() / mass),
               mass_above_two=float(r[r > 2].square().sum() / mass),
               bounded_norm_ratio=float(bounded.norm() / r.norm()),
               bounded_cosine=float(torch.cosine_similarity(r, bounded, 0)))
    save(folder / "tails.json", out)
    print(k, out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+", choices=MODELS)
    parser.add_argument("--arm")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--tails", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not (args.audit or args.tails):
        activate_verl()
    for key in args.keys:
        if args.tails:
            if args.arm or args.audit:
                parser.error("Use --tails alone on a scored first batch")
            tail_audit(key)
            continue
        if not args.audit:
            materialize(key, args.arm)
        if not args.arm:
            prepare_geometry(key)
            audit(key)

"""Unified two-update experiments on the frozen V7.7 rollout and fresh step two."""
import argparse
from collections import Counter

import torch

from v77_stage import (BASE, MODELS, TEACHER, TRAIN, ByteLevelCodec, activate_verl, bound,
                       packet, read, rows_for, save, sha, tokenizer)
from v78_probe import build, progress


def outcome(flags, rows, *, token_mean=False, valid_mean=False):
    if token_mean and valid_mean:
        raise ValueError("Choose one reward baseline")
    if len(flags) != len(rows):
        raise ValueError("Missing training verdicts")
    counts = Counter(q for q, _, _ in flags)
    if set(counts.values()) != {4}:
        raise ValueError("Expected groups of four")
    wins = Counter(q for q, good, _ in flags if good)
    if valid_mean:
        counts = Counter(q for q, good, bad in flags if good or bad)
    elif token_mean:
        counts, wins = Counter(), Counter()
        for (q, good, bad), row in zip(flags, rows, strict=True):
            n = len(row["token_ids"])
            counts[q] += n * int(good or bad)
            wins[q] += n * int(good)
    weights, tokens = [], 0
    for (q, good, bad), row in zip(flags, rows, strict=True):
        if good and bad:
            raise ValueError("Conflicting verdict")
        n = len(row["token_ids"])
        if not n:
            raise ValueError("Missing response")
        weights.append(torch.full((n,), 2. * (int(good) - wins[q]/counts[q]) if good or bad else 0.))
        if good or bad:
            tokens += n
    return weights, max(40000, tokens)


def shared_outcome(flags, rows, arm):
    weights, denom = outcome(flags, rows, token_mean=arm == "u78_token", valid_mean=arm == "u78_valid")
    if arm == "u78_loo":
        # Leave the current sample out. Keep the original mask and four slots per prompt.
        wins = Counter(q for q, ok, _ in flags if ok)
        for (q, ok, bad), w in zip(flags, weights, strict=True):
            if ok or bad:
                w.fill_(2 * (int(ok) - (wins[q]-int(ok))/3))
    if arm == "u78_pure":
        # Remove the entire result term, retaining the original mask and normalization.
        for w in weights:
            w.zero_()
    return weights, denom


def bounded(flags, rewards, scores, horizon):
    """Use the same bounded likelihood contrast on both outcomes, excluding native EOS."""
    out = []
    for (_, good, bad), g, a in zip(flags, rewards, scores, strict=True):
        if a.shape != g.shape or not torch.isfinite(a).all():
            raise ValueError("Bad action scores")
        w = g.clone()
        if good or bad:
            n = min(len(a) - 1, horizon)
            w[:n] += 2 * torch.tanh(a[:n] / 2)
        out.append(w)
    return out


def root_length(flags, weights):
    """Scale the entire per-response update inversely to sqrt(native length)."""
    lengths = [len(w) for (_, good, bad), w in zip(flags, weights, strict=True) if good or bad]
    if not lengths or min(lengths) <= 0:
        raise ValueError("No valid lengths")
    mean = sum(lengths) / len(lengths)
    return [w * (mean / len(w)) ** .5 for w in weights]


def remove_token_bias(rows, flags, scores, masks, horizon=8192):
    """Estimate action-specific offsets without using any sibling of the current trajectory."""
    slots = {}
    selected = []
    for r, (q, good, bad), a, mask in zip(rows, flags, scores, masks, strict=True):
        if len(mask) != len(r["token_ids"]) or len(mask) != len(a):
            raise ValueError("Invalid span mask")
        if good or bad:
            j = torch.where(torch.as_tensor(mask[:min(horizon, len(a)-1)], dtype=torch.bool))[0]
            ids = torch.tensor(r["token_ids"], dtype=torch.long)[j]
            selected.append((j, ids, slots.setdefault(q, len(slots)), a[j].double()))
        else:
            selected.append(None)
    used = [s for s in selected if s is not None and len(s[1])]
    out = [torch.zeros_like(a) for a in scores]
    if not used:
        return out
    vocab = max(int(s[1].max()) for s in used) + 1
    total = torch.zeros((len(slots), vocab), dtype=torch.float64)
    count = torch.zeros_like(total)
    for j, ids, q, x in used:
        total[q].index_add_(0, ids, x)
        count[q].index_add_(0, ids, torch.ones_like(x))
    # An unusually long solution should not get extra votes in another question's prior.
    means = total / count.clamp_min(1)
    num, den = means.sum(0), (count > 0).sum(0)
    for z, s in zip(out, selected, strict=True):
        if s is not None:
            j, ids, q, x = s
            # One neutral observation and all other questions that emitted the token.
            # The current question is always in den, so leave its slot at zero.
            z[j] = (x - (num[ids] - means[q, ids]) / den[ids]).to(z.dtype)
    return out


def aligned_masks(k, rows, flags):
    from steer_opd.training.losses import training_alignment
    student, teacher = ByteLevelCodec(tokenizer(MODELS[k])), ByteLevelCodec(tokenizer(TEACHER))
    masks = []
    for row, (_, good, bad) in zip(rows, flags, strict=True):
        y = row["token_ids"]
        if not (good or bad):
            masks.append([False]*len(y))
        else:
            if y[-1] not in student.eos:
                raise ValueError("Missing native end")
            masks.append(training_alignment(y, student, teacher, sampled_stop_id=y[-1])["alignment_mask"])
    return masks


def first(k):
    root = BASE / k
    vanilla, grpo = (torch.load(root / a / "step1.pt", weights_only=True, map_location="cpu")
                     for a in ("vanilla", "grpo"))
    flags = read(root / "grades1.json")["flags"]
    assert vanilla["grades"] == grpo["grades"] == sha(root / "grades1.json")
    rows = vanilla["rows"]
    assert rows == grpo["rows"] and vanilla["lr"] == grpo["lr"] == 1.e-5
    g, denom = outcome(flags, rows)
    assert all(torch.equal(x, y) for x, y in zip(g, grpo["weights"], strict=True))
    return rows, flags, g, denom, vanilla["weights"]


def teacher_id():
    from v7 import solution_manifest
    return solution_manifest("data/opd/dapo_tpass_splits_manifest_v1.json")["teacher_model_content_id"]


def online_scores(folder, rows, flags, tok, *, background=False, original=None, reference=None,
                  teacher_only=False):
    """Score current actions in their original context or the same generic math context."""
    from steer_opd.math_data import prompt_ids
    from steer_opd.training.losses import training_alignment, distillation_loss

    student, teacher = ByteLevelCodec(tok), ByteLevelCodec(tokenizer(TEACHER))
    if teacher_only and (reference is None or background):
        raise ValueError("Missing independent teacher reference")
    s, t, plans = {}, {}, {}
    dest = folder/("background1" if original else "background2") if background else folder
    generic = "Solve the math problem."
    for i, (r, (q, good, bad)) in enumerate(zip(rows, flags, strict=True)):
        if not (good or bad):
            continue
        y = r["token_ids"]
        assert y[-1] in student.eos
        plan = training_alignment(y, student, teacher, sampled_stop_id=y[-1])
        question = generic if background else r.get("question")
        if reference is not None:
            question = reference[q]
        p = list(prompt_ids(teacher.tokenizer, question, False))
        j = str(i)
        plans[j] = plan
        s[j] = dict(p=list(prompt_ids(tok, question, False)) if background or (reference is not None and not teacher_only)
                    else r["prompt_token_ids"],
                    y=y, ref=None)
        t[j] = dict(p=p, y=plan["native_response_ids"]["teacher"])
        assert t[j]["y"] and len(p) + len(t[j]["y"]) < 49152
    save(dest / "student.json", dict(mode="score", inputs=s))
    save(dest / "teacher.json", dict(mode="teacher", inputs=t))
    if not all((dest / f"{role}.result.json").is_file() for role in ("student", "teacher")):
        return None
    if original:
        from v77_eval import accepted_ids
        parent = read(dest / "student.result.json")["model"]
        if parent not in accepted_ids(original):
            raise ValueError("Wrong initial weights")
    else:
        parent = bound(folder / "step1.pt", folder / "update1.json")["updated_model"]
    ss = bound(dest / "student.json", dest / "student.result.json", parent)["scores"]
    tt = bound(dest / "teacher.json", dest / "teacher.result.json", teacher_id())["scores"]
    if ss.keys() != plans.keys() or tt.keys() != plans.keys():
        raise ValueError("Unexpected score rows")
    scores = [torch.zeros(len(row["token_ids"])) for row in rows]
    for j, plan in plans.items():
        scores[int(j)] = distillation_loss(plan, torch.tensor(ss[j]["p"]), torch.tensor(tt[j])).advantages
    return scores


def probe_weights(folder, k, step, rows, flags, g):
    questions = {q["id"]: q for q in read(TRAIN)[32*(step-1):32*step]}
    task = build(rows, flags, questions, ByteLevelCodec(tokenizer(MODELS[k])), tokenizer(TEACHER))
    source = folder / f"probe{step}.json"
    save(source, task)
    result = source.with_suffix(".result.json")
    if not result.exists():
        return None
    info = bound(source, result, teacher_id())
    weights, report = progress(task, info["scores"], rows, flags, g)
    save(folder / f"deltas{step}.json", dict(source=sha(result), segments=report))
    return weights


def run(k, arm, step):
    root = BASE / k
    folder = root / arm
    if step == 1:
        rows, flags, g, denom, a = first(k)
    else:
        activate_verl()
        tok = tokenizer(MODELS[k])
        rows, _ = rows_for(k, tok, arm)
        flags = read(folder / "grades2.json")["flags"]
        g, denom = outcome(flags, rows)
        if arm.startswith("u77_") and arm not in ("u77_read", "u77_hint"):
            a = online_scores(folder, rows, flags, tok)
            if a is None and arm != "u77_context":
                return
    if arm in ("u77_h8", "u77_h16", "u77_root"):
        w = bounded(flags, g, a, 16384 if arm == "u77_h16" else 8192)
        if arm == "u77_root":
            w = root_length(flags, w)
    elif arm == "u77_hint":
        from v78_reference import prompts, initial_advantages
        if step == 1:
            scores = initial_advantages(k, rows, flags, a)
        else:
            scores = online_scores(folder, rows, flags, tok, reference=prompts(step), teacher_only=True)
            if scores is not None:
                save(folder/"sources2.json", {name: sha(folder/(name+".json")) for name in
                                             ("student", "teacher", "student.result", "teacher.result", "second")})
        if scores is None:
            return
        w = bounded(flags, g, scores, 8192)
    elif arm == "u77_read":
        from v78_reference import prompts
        scores = online_scores(folder, rows, flags, tokenizer(MODELS[k]),
                               original=k if step == 1 else None, reference=prompts(step))
        if scores is None:
            return
        w = bounded(flags, g, scores, 8192)
    elif arm == "u77_context":
        bg = online_scores(folder, rows, flags, tokenizer(MODELS[k]),
                           background=True, original=k if step == 1 else None)
        if bg is None or a is None:
            return
        w = bounded(flags, g, [x-y for x, y in zip(a, bg, strict=True)], 8192)
    elif arm == "u77_center":
        corrected = remove_token_bias(rows, flags, a, aligned_masks(k, rows, flags))
        w = bounded(flags, g, corrected, 8192)
    elif arm == "u77_residual":
        signals = [2*torch.tanh(x/2) for x in a]
        corrected = remove_token_bias(rows, flags, signals, aligned_masks(k, rows, flags))
        w = [r+z for r, z in zip(g, corrected, strict=True)]
    elif arm == "u78_g":
        w = g
    elif arm == "u78_d":
        w = probe_weights(folder, k, step, rows, flags, g)
        if w is None:
            return
    elif arm == "u78_contrast":
        from v78_contrast import contrast
        w = contrast(folder, k, step, rows, flags, g, teacher_id)
        if w is None:
            return
    else:
        raise ValueError(arm)
    packet(k, rows, arm, w, denom, step=step)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("students", nargs="+", choices=MODELS)
    parser.add_argument("--step", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for student in args.students:
        run(student, args.arm, args.step)

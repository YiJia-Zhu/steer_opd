"""Re-score identical student actions with a different external teacher prompt only."""
import argparse
from collections import Counter
from statistics import mean

import torch

from v77_stage import (ARCHIVE, BASE, CACHE, DEST, MODELS, TEACHER, TRAIN, ByteLevelCodec, bound,
                       prompt_ids, read, save, sha, tokenizer)
from steer_opd.training.losses import distillation_loss, training_alignment


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def native_scores(k, directory, lengths):
    if k in ARCHIVE:
        if k == "granite":
            p = load(CACHE / "transfer/granite/plain.pt")["scores"]
        else:
            p = load(CACHE / "v7/replay.pt")["single"].split(lengths)
        t = load(ARCHIVE[k] / "observed_logps.pt")
        return [(p[i], t[i]) for i in range(len(lengths))]
    s, t = [bound(directory / f"{side}.json", directory / f"{side}.result.json")["scores"]
            for side in ("student", "teacher")]
    return [(torch.tensor(s[str(i)]["p"]), torch.tensor(t[str(i)])) for i in range(len(lengths))]


def diagnostics(k, scores, masks, *, signed=False):
    """Read frozen natural annotations for analysis only. Count a byte span once."""
    labels = read(DEST / f"{k}_labels.json")
    assert labels["text_sha"] == sha(DEST / f"{k}_text.json")
    grouped = {}
    for mark in labels["cases"]:
        i, start, end = mark["i"], mark["left"], mark["right"]
        if mark["label"] not in ("style", "valid", "error", "final"):
            continue
        assert 0 <= start < end <= len(scores[i])
        if not masks[i][start:end].all():
            continue
        s = scores[i][start:end]
        assert torch.equal(s, s[0].expand_as(s))
        grouped.setdefault(mark["label"], []).append(float(s[0]))
    result = {}
    for key, values in grouped.items():
        x = torch.tensor(values)
        bounded = (x / 2).tanh() * 2
        result[key] = dict(n=len(values), negative=int((x < 0).sum()), mean_abs=float(x.abs().mean()),
                           bounded_abs=float(bounded.abs().mean()), bounded_mean=float(bounded.mean()))
        if signed:
            result[key]["mean"] = float(x.mean())
    return result


def compare_gates(k):
    """Audit corrections only, excluding the common outcome reward."""
    from v77_stage import fuse

    folder = BASE / k
    v, s = [load(folder / f) for f in ("vanilla/step1.pt", "signals.pt")]
    raw = read(DEST / f"{k}_text.json")
    flags = read(folder / "grades1.json")["flags"]
    masks = []
    for i, (row, original, (_, _, wrong), score, x, y) in enumerate(zip(
            v["rows"], raw, flags, v["weights"], s["a"], s["b"], strict=True)):
        assert i == original["i"] and row["token_ids"] == original["y"] and original["wrong"] == wrong
        assert x.shape == y.shape == score.shape
        assert torch.equal(x, score) if wrong else not x.any() and not y.any()
        masks.append(torch.full_like(x, wrong, dtype=torch.bool))
    results = {"external": diagnostics(k, s["a"], masks)}
    for arm in ("med_sum", "sensitivity"):
        scores = [fuse(arm, x, y) for x, y in zip(s["a"], s["b"], strict=True)]
        assert all((z*x >= 0).all() and (z.abs() <= x.abs()).all()
                   for z, x in zip(scores, s["a"], strict=True))
        results[arm] = diagnostics(k, scores, masks)
    save(folder / "gate_annotations.json", results)
    for name, d in results.items():
        print(k, name, "errors", d["error"]["negative"], "/", d["error"]["n"],
              "style", d["style"]["mean_abs"], "error", d["error"]["mean_abs"])


def replay(k, collect=False, *, annotate=False):
    from dynamic_sv import repetitive_suffix_keep_length
    from v7 import solution_manifest

    d = BASE / k
    folder = d / "reason_teacher"
    v = load(d / "vanilla/step1.pt")
    flags = read(d / "grades1.json")["flags"]
    assert v["grades"] == sha(d / "grades1.json")
    questions = {r["id"]: r["question"] for r in read(TRAIN)[:32]}
    s = ByteLevelCodec(tokenizer(MODELS[k]))
    t = ByteLevelCodec(tokenizer(TEACHER))
    scores = native_scores(k, d, [len(r["token_ids"]) for r in v["rows"]])
    external = None
    if collect:
        teacher_id = solution_manifest("data/opd/dapo_tpass_splits_manifest_v1.json")["teacher_model_content_id"]
        external = bound(folder / "teacher.json", folder / "teacher.result.json", teacher_id)["scores"]
    inputs, out, masks = {}, [], []
    targets = Counter(q for q, good, bad in flags if good)
    for i, ((q, good, bad), r, a, (lp, teacher)) in enumerate(zip(
            flags, v["rows"], v["weights"], scores, strict=True)):
        y = r["token_ids"]
        assert r["prompt_token_ids"] == list(prompt_ids(s.tokenizer, questions[q], False))
        if not good and not bad:
            out.append(torch.zeros_like(a))
            masks.append(torch.zeros_like(a, dtype=torch.bool))
            continue
        assert y[-1] in s.eos
        plan = training_alignment(y, s, t, sampled_stop_id=y[-1])
        ids = plan["native_response_ids"]["teacher"]
        keep = repetitive_suffix_keep_length(y, s.eos, sampled_stop_id=y[-1])
        valid = torch.arange(len(y)) < keep
        old = distillation_loss(plan, lp, teacher, response_mask=valid)
        torch.testing.assert_close(old.advantages, a, atol=3.e-6, rtol=1.e-6)
        p = list(prompt_ids(t.tokenizer, questions[q], True))
        assert len(p) + len(ids) + 1 <= 49152
        inputs[str(i)] = dict(p=p, y=ids)
        if collect:
            new = distillation_loss(plan, lp, torch.tensor(external[str(i)]), response_mask=valid)
            assert torch.equal(new.alignment_mask, old.alignment_mask)
            out.append(new.advantages)
            masks.append(new.alignment_mask)
    save(folder / "teacher.json", dict(mode="teacher", inputs=inputs))
    print(k, "replayed", len(inputs), "actions", sum(len(x["y"]) for x in inputs.values()), flush=True)
    if not collect:
        return
    assert set(external) == set(inputs)
    evidence, marks = {}, {}
    for name, branch in [("answer", v["weights"]), ("reason", out)]:
        chunks = []
        for (q, good, bad), a, mask in zip(flags, branch, masks, strict=True):
            if good or bad:
                x = a[:-1][mask[:-1]]
                chunks.append((q, good, x))
        pos = {q: [float(x.mean()) for k0, g, x in chunks if k0 == q and g] for q in targets}
        neg = {q: [float(x.mean()) for k0, g, x in chunks if k0 == q and not g] for q in targets}
        delta = [mean(pos[q])-mean(neg[q]) for q in targets if neg[q]]
        evidence[name] = dict(first20=mean(float(x[:20].mean()) for _, _, x in chunks),
                              per_token=float(torch.cat([x for _, _, x in chunks]).mean()),
                              mixed_questions=len(delta), correct_higher=sum(v > 0 for v in delta),
                              within_question_gap=mean(delta))
        if annotate:
            marks[name] = diagnostics(k, branch, masks)
    if marks:
        save(folder / "annotations.json", marks)
    save(folder / "comparison.json", evidence)
    print(k, evidence)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+", choices=MODELS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--compare-gates", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    for key in args.keys:
        if args.compare_gates:
            compare_gates(key)
        else:
            replay(key, args.collect, annotate=args.collect)

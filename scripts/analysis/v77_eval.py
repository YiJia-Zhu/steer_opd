"""Evaluate an immutable one-step panel or a complete MATH-500 and AIME25 run."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from v77_stage import BASE, CACHE, DEST, MODELS, activate_verl, bound, identity, read, save, sha
from v76_items import reserve_questions
from steer_opd.training.p0_protocol import graded_correct
from steer_opd.training.verl_reward import compute_score

TAGS = {"granite": "granite41_3b", "olmo": "olmo3_7b", "deepseek": "r1_distill_15b"}


def verified_answer(q, text):
    # The pinned VERL wrapper prints worker errors and returns zero. Refuse
    # to cache these failures as student errors. Keep its official timeout rule.
    output = StringIO()
    with redirect_stdout(output):
        value = compute_score(q["data_source"], text, q["ground_truth"])["acc"]
    if "Error in math_verify compute_score" in output.getvalue() or value not in (0, 1):
        raise RuntimeError(f"Cannot verify {q['sample_id']}: {output.getvalue()[:250]}")
    return bool(value)


def initial_source(k):
    root = CACHE.parent / "step_5_eval"
    loc = root / "v7/initial_qwen3_4b_16k_thinking_off" if k == "qwen" else root / "transfer" / TAGS[k] / "initial"
    if read(loc / "summary.json")["step"] != 0:
        raise ValueError("Expected original student")
    return loc / "responses.json"


def regrade_initial(k):
    from eval_quick_suite import load_benchmark_rows

    source = initial_source(k)
    questions = load_benchmark_rows(["MATH-500", "AIME2025"])
    original = grade(k, "initial", "eval")
    if original["source"] != sha(source):
        raise ValueError("Initial evaluation archive changed")
    delta = []
    for i, (r, q, u) in enumerate(zip(read(source), questions, original["rows"], strict=True)):
        assert r["sample_id"] == q["sample_id"] and q["question_id"] == u["q"] and u["seed"] == r["seed"]
        correct = verified_answer(q, r["text"])
        if correct != u["correct"]:
            delta.append([i, correct])
    save(BASE / k / "initial/regrade.json", dict(source=sha(source), differences=delta))
    print(k, "changed answers", len(delta), flush=True)
    if delta:
        raise ValueError("Original and current scoring differ")


def accepted_ids(k):
    return {identity(k)} | ({read(DEST / "qwen_remote.json")["content_id"]} if k == "qwen" else set())


def summary(rows, kind):
    stats = dict(n=len(rows), correct=sum(r["correct"] for r in rows),
                 stops=dict(Counter(r["stop"] for r in rows)), length=float(np.mean([r["length"] for r in rows])),
                 think_ends=sum(r["think_ends"] > 0 for r in rows), extra_ends=sum(r["think_ends"] > 1 for r in rows))
    if kind == "eval":
        for field in ("correct", "strict"):
            m, a = (sum(r[field] for r in group) for group in (rows[:500], rows[500:]))
            stats[field + "_suite"] = dict(math=m, aime=a, numerator=6 * m + 25 * a, percent=(6*m + 25*a) / 60)
    return stats


def repeat_inputs(k):
    original = read(BASE / k / "eval.json")
    shifted = [[p, seed + 4] for p, seed in original["inputs"]]
    assert len(shifted) == 620 and {s for _, s in shifted} == set(range(46, 50))
    save(BASE / k / "repeat46/eval.json", dict(original, inputs=shifted))


def grade(k, arm, kind, *, repeat=False):
    from eval_quick_suite import load_benchmark_rows

    if repeat and kind != "eval":
        raise ValueError("Only the external test uses an additional seed block")
    base = BASE / k / "repeat46" if repeat else BASE / k
    folder = base / arm
    target = folder / (kind + "_grades.json")
    source = folder / (kind + ".json")
    inputs = read(base / (kind + ".json"))["inputs"]
    orig = not repeat and arm == "initial" and kind == "eval" and not source.exists()
    if orig:
        source = initial_source(k)
    if target.exists():
        obj = read(target)
        assert sha(source) == obj["source"] and sha(base / (kind + ".json")) == obj["inputs"]
        return obj
    if orig:
        raw = read(source)
        for r, (p, s) in zip(raw, inputs, strict=True):
            assert r["prompt_token_ids"] == p and r["seed"] == s
        rows = [dict(y=r["token_ids"], text=r["text"], finish=r["finish_reason"], stop=r["stop_reason"]) for r in raw]
    else:
        data = bound(base / (kind + ".json"), source)
        if arm in ("initial", "initial186", "initial_local"):
            assert data["model"] in accepted_ids(k)
        else:
            step = 1 if kind == "pilot" else 2
            training = BASE / k / arm
            info = bound(training / f"step{step}.pt", training / f"update{step}.json")
            assert info["step"] == step and info["arm"] == arm and info["updated_model"] == data["model"]
        if repeat:
            baseline = read(BASE / k / ("initial_local" if arm == "initial" else arm) / "eval.json")
            for field in ("model", "sampling", "repetition", "fraction", "worker"):
                assert baseline[field] == data[field]
        rows = data["rows"]
    if kind == "pilot":
        qs = [q for q in reserve_questions()[:32] for _ in range(4)]
    else:
        qs = load_benchmark_rows(["MATH-500", "AIME2025"])
    records = []
    for i, (q, r, (_, seed)) in enumerate(zip(qs, rows, inputs, strict=True)):
        reason = "repeat" if r["stop"] == "repetition_detected" else r["finish"]
        text = r["text"]
        if kind == "pilot":
            assert seed == 42 + i % 4
            strict = passed = reason == "stop" and graded_correct(text, str(q["answer"]))
            name = q["id"]
        else:
            assert seed == (46 if repeat else 42) + q["sample_index"]
            name = q["question_id"]
            if orig:
                assert raw[i]["sample_id"] == q["sample_id"] and raw[i]["question_id"] == name
                passed = raw[i]["correct"]
            else:
                passed = verified_answer(q, text)
            strict = reason == "stop" and graded_correct(text, q["ground_truth"])
        records.append(dict(q=name, seed=seed, stop=reason, correct=passed, strict=strict,
                            length=len(r["y"]), think_ends=text.count("</think>")))
    stats = summary(records, kind)
    obj = dict(source=sha(source), inputs=sha(base / (kind + ".json")), stats=stats, rows=records)
    save(target, obj)
    return obj


def compare(a, b, kind, field="correct"):
    assert [(r["q"], r["seed"]) for r in a] == [(r["q"], r["seed"]) for r in b]
    delta = np.array([int(x[field]) - int(y[field]) for x, y in zip(a, b, strict=True)])
    rng = np.random.default_rng(42)
    groups = [delta.reshape(32, 4).mean(1)] if kind == "pilot" else [delta[:500], delta[500:].reshape(30, 4).mean(1)]
    means = [g.mean() for g in groups]
    boot = np.mean([rng.choice(g, (10000, len(g))).mean(1) for g in groups], axis=0) * 100
    loo = [100 * (sum(means) - x.mean() + (x.sum() - y) / (len(x)-1)) / len(groups) for x in groups for y in x]
    paired = np.array([x["stop"] == y["stop"] == "stop" for x, y in zip(a, b)])
    stats = dict(delta_pp=float(100*np.mean(means)), ci=np.quantile(boot, [.025, .975]).tolist(),
                 variance=float(boot.var(ddof=1)), min_loo_pp=float(min(loo)), both_stop=int(paired.sum()),
                 wins=int((delta[paired] > 0).sum()), losses=int((delta[paired] < 0).sum()))
    if kind == "eval":
        slots = delta[500:].reshape(30, 4).mean(0)*100
        stats.update(aime_slots=slots.tolist(), aime_slot_variance=float(slots.var(ddof=1)))
    return stats


def seed_check(first, second, candidate):
    """Average the two fixed draws per slot, retaining the question as the resampling unit."""
    assert set(first) == set(second) and candidate in first
    order = [(r["q"], r["seed"]) for r in first[candidate]["rows"]]
    assert len(order) == 620
    assert len(set(q for q, _ in order[:500])) == 500
    assert len(set(q for q, _ in order[500:])) == 30
    for i in range(500, 620, 4):
        assert order[i:i+4] == [(order[i][0], j) for j in range(42, 46)]
    report = {}
    for arm in first:
        for block, shift in [(first, 0), (second, 4)]:
            assert [(r["q"], r["seed"]-shift) for r in block[arm]["rows"]] == order
        report[arm] = dict(sources=[block[arm]["source"] for block in (first, second)])
    for field in ("correct", "strict"):
        groups = {}
        for arm in first:
            xy = np.array([[r[field] for r in block[arm]["rows"]] for block in (first, second)])
            groups[arm] = (xy[:, :500].mean(0), xy[:, 500:].reshape(2, 30, 4).mean((0, 2)))
            report[arm][field] = dict(math=int(xy[:, :500].sum()), aime=int(xy[:, 500:].sum()),
                                      percent=float(50*sum(v.mean() for v in groups[arm])))
        for arm in first:
            delta = [x-y for x, y in zip(groups[candidate], groups[arm], strict=True)]
            rng = np.random.default_rng(42)
            boot = np.mean([rng.choice(g, (10000, len(g))).mean(1) for g in delta], axis=0)*100
            report[arm][field].update(candidate_delta_pp=float(50*sum(g.mean() for g in delta)),
                                      ci=np.quantile(boot, [.025, .975]).tolist())
    return dict(candidate=candidate, results=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["pilot", "eval", "regrade"])
    p.add_argument("keys", nargs="+", choices=MODELS)
    p.add_argument("--arms", nargs="+", default=["initial", "vanilla", "grpo", "sensitivity"])
    p.add_argument("--repeat46", action="store_true")
    p.add_argument("--pool-against", help="For --repeat46, compare this candidate with all arms across both draws")
    args = p.parse_args()
    if args.repeat46 and args.kind != "eval":
        p.error("--repeat46 is for the additional external evaluation only")
    if args.pool_against and (not args.repeat46 or args.pool_against not in args.arms):
        p.error("--pool-against requires --repeat46 and a candidate included in --arms")
    activate_verl()
    for key in args.keys:
        if args.kind == "regrade":
            regrade_initial(key)
            continue
        base = BASE / key
        if args.repeat46:
            repeat_inputs(key)
            base = base / "repeat46"
        reports = {}
        for arm in args.arms:
            if not (base / arm / (args.kind + ".json")).is_file() and not (not args.repeat46 and arm == "initial" and args.kind == "eval"):
                continue
            out = reports[arm] = grade(key, arm, args.kind, repeat=args.repeat46)
            print(key, arm, out["stats"], flush=True)
            for ref in ["initial", "initial186", "vanilla", "grpo"]:
                if ref in reports and ref != arm:
                    vals = {f: compare(out["rows"], reports[ref]["rows"], args.kind, f) for f in ("correct", "strict")}
                    save(base / arm / (args.kind + "_vs_" + ref + ".json"), vals)
                    print("vs", ref, vals["correct"], flush=True)
        if args.pool_against:
            assert set(reports) == set(args.arms)
            first = {arm: grade(key, "initial_local" if arm == "initial" else arm, "eval") for arm in args.arms}
            save(base / f"pooled_{args.pool_against}.json", seed_check(first, reports, args.pool_against))

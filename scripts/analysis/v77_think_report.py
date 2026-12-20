"""Separate native thinking, stray closing markers, answer restarts and length in Qwen."""
import argparse
import csv
from statistics import median
from pathlib import Path

from v77_eval import BASE, CACHE, activate_verl, compare, grade, initial_source, read, sha
from steer_opd.training.p0_protocol import graded_correct
from steer_opd.sft_baseline import final_boxed_answer

OPEN, CLOSE = 151667, 151668
OFF = [OPEN, 271, CLOSE, 271]
HIST = ("vanilla", "g2", "v76null", "v76g")
HEADING = "**Final Answer**"


def markers(y):
    if OPEN in y:
        return "paired" if CLOSE in y and y.index(OPEN) < y.index(CLOSE) else "open_only"
    if CLOSE in y:
        return "first_close" if y[0] == CLOSE else "late_close"
    return "absent"


def answer_layout(text):
    """Measure a literal output pattern, never infer a hidden state from it."""
    before, end, after = text.partition("</think>")
    heading = HEADING in text
    box = bool(end) and final_boxed_answer(before) is not None
    tail = box and HEADING in before and final_boxed_answer(before.rpartition(HEADING)[2]) is not None
    return before, after, heading, box, tail


def load_arm(name, inputs, qs):
    original = name in ("initial", "thinking_on")
    archived = name.startswith("old_")
    if original:
        path = initial_source("qwen")
        if name == "thinking_on":
            path = path.parent.with_name("initial_qwen3_4b_16k_thinking_on") / path.name
    elif archived:
        tag = name.removeprefix("old_")
        assert tag in HIST
        path = CACHE.parent / "step_5_eval" / "v7" / f"quick_dapo_tpass_{tag}_step2_lr1e5_maskrep_16k_gpu0_rope32_shared60/responses.json"
    else:
        path = BASE / "qwen" / name / "eval.json"
    data = read(path)
    if not original and not archived:
        scores = grade("qwen", name, "eval")
        assert scores["source"] == sha(path)
        data = data["rows"]
    records = []
    for i, (r, (p, seed), q) in enumerate(zip(data, inputs, qs, strict=True)):
        assert p[-4:] == OFF and seed == 42+q["sample_index"]
        if original or archived:
            assert r["prompt_token_ids"] == (p[:-4] if name == "thinking_on" else p)
            assert r["seed"] == seed and r["sample_id"] == q["sample_id"]
            y = r["token_ids"]
            stop = "repeat" if r["stop_reason"] == "repetition_detected" else r["finish_reason"]
            ok = r["correct"]
            strict = stop == "stop" and graded_correct(r["text"], q["ground_truth"])
        else:
            rec = scores["rows"][i]
            assert rec["q"] == q["question_id"] and rec["seed"] == seed
            y, stop, ok = r["y"], rec["stop"], rec["correct"]
            strict = rec["strict"]
        text = r["text"]
        assert (y.count(OPEN), y.count(CLOSE)) == (text.count("<think>"), text.count("</think>"))
        kind = markers(y)
        before, after, heading, before_box, tail = answer_layout(text)
        late = kind == "late_close"
        records.append(dict(q=q["question_id"], seed=seed, stop=stop, correct=ok, strict=strict, length=len(y),
                            repeated_close=y.count(CLOSE) > 1,
                            heading=heading, tail=tail,
                            kind=kind, late=late, closed_at=y.index(CLOSE) if CLOSE in y else None,
                            boxed=before_box, solved=before_box and graded_correct(before, q["ground_truth"]),
                            suffix=(late or kind == "paired") and graded_correct(after, q["ground_truth"])))
    assert len(records) == 620
    return records


def describe(rows):
    counts = {kind: sum(r["kind"] == kind for r in rows)
              for kind in ("absent", "first_close", "late_close", "paired", "open_only")}
    assert sum(counts.values()) == len(rows)
    where = [r["closed_at"] for r in rows if r["late"]]
    return dict(n=len(rows), correct=sum(r["correct"] for r in rows), strict=sum(r["strict"] for r in rows),
                stops=sum(r["stop"] == "stop" for r in rows), length_limit=sum(r["stop"] == "length" for r in rows),
                repeated_close=sum(r["repeated_close"] for r in rows),
                heading=sum(r["heading"] for r in rows), heading_box_close=sum(r["tail"] for r in rows),
                median_length=median(r["length"] for r in rows), **counts,
                median_late_position=median(where) if where else "",
                before_box=sum(r["boxed"] for r in rows), before_correct=sum(r["solved"] for r in rows),
                after_correct=sum(r["suffix"] for r in rows),
                before_only=sum(r["solved"] and not r["suffix"] for r in rows),
                after_only=sum(r["suffix"] and not r["solved"] for r in rows),
                late_correct=sum(r["late"] and r["correct"] for r in rows))


def breakdown(rows, ref):
    """Attribute paired score differences to disjoint observed event strata."""
    delta = compare(rows, ref, "eval")
    strict = compare(rows, ref, "eval", "strict")
    late = compare(rows, ref, "eval", "late")
    parts = [0, 0]
    for i, (x, y) in enumerate(zip(rows, ref, strict=True)):
        parts[int(x["late"] or y["late"])] += (6 if i < 500 else 25)*(int(x["correct"])-int(y["correct"]))
    assert abs(sum(parts)/60-delta["delta_pp"]) < 1.e-6
    return [round(x, 3) for x in (delta["delta_pp"], *delta["ci"], strict["delta_pp"], *strict["ci"],
                                  late["delta_pp"], *late["ci"],
                                  parts[0]/60, parts[1]/60)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    args = parser.parse_args()
    activate_verl()
    from eval_quick_suite import load_benchmark_rows
    qs = load_benchmark_rows(["MATH-500", "AIME2025"])
    inputs = read(BASE / "qwen/eval.json")["inputs"]
    outputs, panel = [], {}
    for arm in args.arms:
        panel[arm] = rows = load_arm(arm, inputs, qs)
        score = (6*sum(r["correct"] for r in rows[:500])+25*sum(r["correct"] for r in rows[500:]))/60
        for t, items in (("MATH", rows[:500]), ("AIME", rows[500:])):
            outputs.append(dict(arm=arm, suite=t, **describe(items)))
        d = describe(rows)
        print(arm, round(score, 3), d, flush=True)
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=outputs[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(outputs)
    with args.csv.with_name(args.csv.stem+"_paired.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["arm", "reference", "score_pp", "low", "high", "strict_pp", "strict_low", "strict_high",
                         "late_pp", "late_low", "late_high",
                         "neither_late_score_pp", "either_late_score_pp"])
        for arm, ref in (("old_g2", "old_vanilla"), ("old_v76g", "old_g2"), ("old_v76g", "old_v76null"),
                         ("pcgrad", "repel_sum"), ("repel_sum", "bare_sum"), ("repel_sum", "positive_sum"),
                         ("repel_sum", "attract_sum"), ("bare_sum", "initial"), ("positive_sum", "initial"),
                         ("repel_sum", "initial"), ("repel_sum", "grpo"), ("repel_sum", "vanilla"),
                         ("attract_sum", "positive_sum"), ("bare_sum", "vanilla"), ("pcgrad", "vanilla"),
                         ("gate", "pcgrad"), ("gate", "credit"), ("old_v76g", "old_vanilla")):
            if arm in panel and ref in panel:
                writer.writerow([arm, ref, *breakdown(panel[arm], panel[ref])])


if __name__ == "__main__":
    main()

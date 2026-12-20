"""Compare archived Qwen generations to Med on identical prompts and seeds."""
import argparse
import csv
from pathlib import Path
from statistics import median

from v77_eval import BASE, CACHE, grade, read


def historical(arm, inputs, reference):
    name = f"quick_dapo_tpass_{arm}_step2_lr1e5_maskrep_16k_gpu0_rope32_shared60"
    raw = read(CACHE.parent / "step_5_eval" / "v7" / name / "responses.json")
    rows = []
    for r, (prompt, seed), ref in zip(raw, inputs, reference, strict=True):
        assert r["question_id"] == ref["q"] and r["seed"] == ref["seed"] == seed
        assert r["prompt_token_ids"] == prompt
        reason = "repeat" if r["stop_reason"] == "repetition_detected" else r["finish_reason"]
        rows.append(dict(q=r["question_id"], seed=seed, stop=reason, correct=r["correct"],
                         length=len(r["token_ids"]), think_ends=r["text"].count("</think>")))
    return rows


def compare_lengths(rows, med):
    pairs = list(zip(rows, med, strict=True))
    assert all((old["q"], old["seed"]) == (new["q"], new["seed"]) for old, new in pairs)
    out = dict(n=len(rows), correct=sum(r["correct"] for r in rows),
               stop=sum(r["stop"] == "stop" for r in rows),
               median_tokens=median(r["length"] for r in rows),
               think_end=sum(r["think_ends"] > 0 for r in rows))
    for name, subset in [
        ("med_shorter", [(a, b) for a, b in pairs if b["length"] < a["length"]]),
        ("both_stop", [(a, b) for a, b in pairs if a["stop"] == b["stop"] == "stop"]),
    ]:
        out[name] = len(subset)
        out[name+"_lost"] = sum(a["correct"] and not b["correct"] for a, b in subset)
        out[name+"_gained"] = sum(not a["correct"] and b["correct"] for a, b in subset)
    return out


def panel():
    inputs = read(BASE / "qwen" / "eval.json")["inputs"]
    med = grade("qwen", "med_sum", "eval")["rows"]
    assert len(inputs) == len(med) == 620
    for series, arms in (("V7.6", ("vanilla", "g2", "v76null", "v76g")),
                         ("V7.7", ("initial", "vanilla", "grpo", "gate", "pcgrad", "med_sum", "difficulty"))):
        for arm in arms:
            rows = historical(arm, inputs, med) if series == "V7.6" else grade("qwen", arm, "eval")["rows"]
            for suite, part in [("MATH-500", slice(500)), ("AIME2025", slice(500, 620))]:
                yield dict(series=series, arm=arm, suite=suite, **compare_lengths(rows[part], med[part]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    data = list(panel())
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)

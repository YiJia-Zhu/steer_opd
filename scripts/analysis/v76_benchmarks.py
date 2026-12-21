"""Audit paired two-step pilots or matched formal benchmarks."""

import argparse
from collections import Counter, defaultdict

import numpy as np

from v7_compare import panel, training_receipts, transition_counts, variances, compare_scores, PILOT
from v76_report import D, ROOT, read
from steer_opd.resumable_core import atomic_json


def responses(folder):
    records = read(folder / "responses.json")
    by_id = {(r["benchmark"], r["question_id"], r["sample_index"]): r for r in records}
    assert len(records) == len(by_id) == 620
    return by_id


def details(left, right, b):
    pairs = [(r, right[k]) for k, r in left.items() if k[0] == b]
    assert all(x["prompt_token_ids"] == y["prompt_token_ids"] and x["seed"] == y["seed"] for x, y in pairs)

    def stop(r):
        return "repeat" if r["stop_reason"] == "repetition_detected" else r["finish_reason"]

    changes, lengths = [], []
    net = defaultdict(int)
    for x, y in pairs:
        net[x["question_id"]] += int(y["correct"]) - int(x["correct"])
        if stop(x) == stop(y) == "stop":
            lengths.append(y["token_count"] - x["token_count"])
        if x["correct"] != y["correct"]:
            changes.append(
                dict(
                    question=x["question_id"],
                    seed=x["seed"],
                    win=bool(y["correct"]),
                    stops=[stop(x), stop(y)],
                    lengths=[x["token_count"], y["token_count"]],
                )
            )
    return dict(
        changes=changes,
        net=net,
        median_change_when_both_normal=float(np.median(lengths)) if lengths else None,
    )


def analyze(names, step=2, *, eval_dirs=None):
    assert 2 <= step <= 64 and names[0] == "vanilla" and len(set(names)) == len(names)
    stage = "quick" if step == 2 else "formal"
    folders = {}
    panels = {}
    receipts = []
    rows = {}
    summary = {}
    for name in names:
        if eval_dirs is None:
            (folder,) = (ROOT / "outputs/step_5_eval/v7").glob(
                f"{stage}_dapo_tpass_{name}_step{step}_*rope32_shared60"
            )
        else:
            folder = eval_dirs[name]
        folders[name] = str(folder.relative_to(ROOT))
        values, prompts, slots, stops, run = panels[name] = panel(folder, step)
        receipts.append(training_receipts(run["run_dir"], step))
        assert receipts[-1] == receipts[0] and prompts == panels[names[0]][1]
        rows[name] = responses(folder)
        assert rows[name].keys() == rows[names[0]].keys()
        methods = {}
        for b in PILOT:
            data = [r for k, r in rows[name].items() if k[0] == b]
            reasons = Counter(
                "repeat" if r["stop_reason"] == "repetition_detected" else r["finish_reason"] for r in data
            )
            methods[b] = dict(
                correct=sum(int(r["correct"]) for r in data),
                stops=reasons,
                avg_len=float(np.mean([r["token_count"] for r in data])),
            )
        summary[name] = methods
    scores = compare_scores(step, {k: v[0] for k, v in panels.items()})
    out = dict(folders=folders, benchmarks=summary, vs_vanilla=scores, pairs={}, conditions=receipts[0])
    for j, trial in enumerate(names):
        if trial in ("vanilla", "g2"):
            continue
        for control in names[:j]:
            x, y = panels[control], panels[trial]
            comp = compare_scores(step, {"vanilla": x[0], trial: y[0]})["comparisons"][trial]
            comp["var_pp2"] = variances({k: y[0][k] - x[0][k] for k in PILOT})
            comp["transitions"] = transition_counts(x[3], y[3])
            comp["by_benchmark"] = {b: details(rows[control], rows[trial], b) for b in PILOT}
            d = (y[2]["AIME2025"] - x[2]["AIME2025"]) * 100
            comp.update(slot_pp=d.tolist(), slot_var_pp2=float(d.var(ddof=1)))
            out["pairs"][trial + "_minus_" + control] = comp
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--same", action="store_true")
    group.add_argument("--formal", nargs="+", choices=["v76g", "v76null"])
    parser.add_argument("--step", type=int, choices=range(3, 65))
    args = parser.parse_args()
    if args.step and not args.formal:
        parser.error("--step requires --formal")
    if args.formal:
        step = args.step or 24
        report = analyze(["vanilla", *args.formal], step=step)
        atomic_json(D / f"benchmarks{step}.json", report)
    else:
        report = analyze(["vanilla", "g2", "v76null"] + (["v76g"] if args.same else []))
        atomic_json(D / "benchmarks.json", report)
    for name, m in report["benchmarks"].items():
        print(name, m)
    for name, c in report["pairs"].items():
        print(name, c["delta_pp"], c["ci95_pp"], c["var_pp2"], c["slot_pp"])

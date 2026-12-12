"""Count endpoint changes, keeping shared seeds paired within questions."""

from collections import Counter
import json
from fork_cases import OUT
from fork_summary import load, ci
import numpy as np


def paired(rows, grades):
    selected = {r["j"] for r in rows}
    labels = {(x["j"], x["seed"], x["arm"]): x for x in grades if x["j"] in selected}
    assert len(labels) == 8 * len(rows)
    diff = []
    totals = Counter()
    for j in sorted(selected):
        effects = []
        for seed in range(101, 105):
            a, b = [labels[j, seed, k] for k in ["wrong", "good"]]
            change = int(b["correct"]) - int(a["correct"])
            effects.append(change)
            key = {-1: "lost", 0: "same", 1: "gained"}[change]
            totals[key] += 1
            for x in (a, b):
                totals[x["arm"] + "_correct"] += int(x["correct"])
                totals[x["arm"] + "_" + x["finish"]] += 1
            if a["finish"] == b["finish"] == "stop":
                totals["both_stop"] += 1
                totals["both_stop_net"] += change
        diff.append(float(np.mean(effects)))
    return dict(
        n=len(rows),
        **totals,
        better=sum(d > 0 for d in diff),
        worse=sum(d < 0 for d in diff),
        delta=float(np.mean(diff)),
        ci=ci(diff),
    )


def main():
    rows = load()
    main = [r for r in rows if r["primary"]]
    grades = json.loads((OUT / "grades.json").read_text())["rows"]
    results = {}
    for k, subset in [
        ("all", main),
        ("strict", [r for r in main if not r["sensitive"]]),
        ("early", [r for r in main if r["t_pos"] < 512]),
        ("middle", [r for r in main if r["t_pos"] >= 512]),
        ("teacher_favors_repair", [r for r in main if r["raw_first"] > 0]),
        ("teacher_favors_original", [r for r in main if r["raw_first"] <= 0]),
        ("disagree", [r for r in main if r["raw_first"] > 0 >= r["s24_first"]]),
        ("others", [r for r in main if not r["raw_first"] > 0 >= r["s24_first"]]),
        ("disagree_span", [r for r in main if r["raw_span"] > 0 >= r["s24_span"]]),
        (
            "both_metrics",
            [
                r
                for r in main
                if r["raw_first"] > 0 >= r["s24_first"]
                and r["raw_span"] > 0 >= r["s24_span"]
            ],
        ),
        ("extra", [r for r in rows if not r["primary"]]),
    ]:
        results[k] = paired(subset, grades)
        print(k, results[k])
    assert (
        results["all"]["delta"]
        == json.loads((OUT / "summary.json").read_text())["all"]["rollout"]["hits"][
            "mean"
        ]
    )
    # Exploratory between-group difference, resampling questions in each stratum.
    rng = np.random.default_rng(42)

    def draw(flag):
        effects = [
            (r["good_hits"] - r["wrong_hits"]) / 4
            for r in main
            if (r["raw_first"] > 0 >= r["s24_first"]) == flag
        ]
        return rng.choice(effects, (20000, len(effects))).mean(axis=1)

    results["disagree_minus_others"] = dict(
        delta=results["disagree"]["delta"] - results["others"]["delta"],
        ci=np.quantile(draw(True) - draw(False), [0.025, 0.975]).tolist(),
    )
    (OUT / "outcomes.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

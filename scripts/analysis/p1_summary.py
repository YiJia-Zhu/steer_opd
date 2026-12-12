"""Question-weighted summaries of paired teacher scores, conditional on the four fitted directions."""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import os
import math

import numpy as np

OUT = Path(__file__).resolve().parents[2] / os.environ.get(
    "SPHVMF_P1_OUTPUT", "outputs/step_6_summary/dapo_v1/sphvmf_p1"
)
BANDS = ["1-512", "513-2048", "2049+"]


def decision(e, model):
    values = e[model]
    if e["kind"] in ("natural", "wrong_only"):
        # A complete numeric answer ends with the closing brace, including
        # that token prevents the prefix '2' from also matching '20'.
        pos, neg = map(sum, values)
        return pos, neg, pos > neg
    if "digit" in e:
        pos = values[e["digit"]]
        rest = [x for i, x in enumerate(values) if i != e["digit"]]
        return pos, float(np.logaddexp.reduce(rest)), pos > max(rest)
    return values[0], values[1], values[0] > values[1]


def annotate(e, gate):
    row = {k: v for k, v in e.items() if k not in ("vanilla", "sph")}
    row.update(
        weight=gate["weight"],
        degrees=gate["degrees"],
        origin_ok=e["observed"] == e["correct"],
    )
    for model in ("vanilla", "sph"):
        pos, neg, win = decision(e, model)
        row.update(
            {
                model + "_pos": pos,
                model + "_neg": neg,
                model + "_margin": pos - neg,
                model + "_win": win,
            }
        )
    row["delta"] = row["sph_margin"] - row["vanilla_margin"]
    row["delta_correct_lp"] = row["sph_pos"] - row["vanilla_pos"]
    row["delta_correct_prob"] = math.exp(row["sph_pos"]) - math.exp(row["vanilla_pos"])
    row["flip"] = int(row["sph_win"]) - int(row["vanilla_win"])
    return row


def qmeans(rows, field):
    q = defaultdict(list)
    for r in rows:
        q[r["id"]].append(r[field])
    return np.array([np.mean(items) for items in q.values()])


def boot(a):
    rng = np.random.default_rng(42)
    samples = rng.choice(a, (20000, len(a))).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def summarize(rows):
    if not rows:
        return None
    d = qmeans(rows, "delta")
    result = dict(
        n=len(rows),
        questions=len(d),
        delta=float(d.mean()),
        median=float(np.median(d)),
        abs_delta=float(abs(d).mean()),
        ci=boot(d),
        improved_questions=int((d > 0).sum()),
        worsened_questions=int((d < 0).sum()),
        flips_up=sum(r["flip"] == 1 for r in rows),
        flips_down=sum(r["flip"] == -1 for r in rows),
        vanilla_wins=sum(r["vanilla_win"] for r in rows),
        sph_wins=sum(r["sph_win"] for r in rows),
    )
    for k in (
        "vanilla_margin",
        "sph_margin",
        "delta_correct_lp",
        "delta_correct_prob",
        "degrees",
    ):
        x = qmeans(rows, k)
        result[k] = float(x.mean())
        if k.startswith("delta_"):
            result[k + "_ci"] = boot(x)
    result["batch_delta"] = [
        float(qmeans(b, "delta").mean())
        if (b := [r for r in rows if r["batch"] == i])
        else None
        for i in range(4)
    ]
    return result


def report(records):
    summary = {}
    for kind in [
        "arithmetic",
        "boxed",
        "end",
        "reopen",
        "natural",
        "wrong_only",
        "all_wrong_contexts",
    ]:
        rows = [r for r in records if r["kind"] == kind]
        if kind == "all_wrong_contexts":
            rows = [
                r
                for r in records
                if r["kind"] in ("natural", "wrong_only") and not r["origin_ok"]
            ]
        summary[kind] = {"overall": summarize(rows)}
        for b in BANDS:
            summary[kind][b] = summarize([r for r in rows if r["band"] == b])
        for ok in [True, False]:
            summary[kind]["correct" if ok else "error"] = summarize(
                [r for r in rows if r["origin_ok"] == ok]
            )
    return summary


def gate_stats(grids):
    return {
        b: {
            "n": len(group),
            "questions": len(set(e["id"] for e in group)),
            "active": float(qmeans(group, "active").mean()),
            "mean_degrees": float(qmeans(group, "degrees").mean()),
            "mean_weight": float(qmeans(group, "weight").mean()),
        }
        for b in BANDS
        if (group := [dict(e, active=e["weight"] > 0) for e in grids if e["band"] == b])
    }


def main():
    data = [json.loads((OUT / f"batch_{i}.json").read_text()) for i in range(4)]
    assert len(set(b["binding"] for b in data)) == 1
    records, grids = [], []
    for b in data:
        gates = {(r["id"], r["seed"], r["pos"]): r for r in b["gates"]}
        grids.extend(r for r in b["gates"] if r["grid"])
        for e in b["probes"] + b["natural"]:
            records.append(annotate(e, gates[e["id"], e["seed"], e["pos"]]))
    pairs = json.loads((OUT / "pairs.json").read_text())
    assert len(records) == len(pairs["probes"]) + len(pairs["natural"])
    result = report(records)
    long_ids = {r["id"] for r in grids if r["band"] == "2049+"}
    result.update(
        matched_grids=gate_stats([r for r in grids if r["id"] in long_ids]),
        gate_counts={
            b: sum(e["weight"] > 0 for e in grids if e["band"] == b) for b in BANDS
        },
        event_active=Counter(r["kind"] for r in records if r["weight"] > 0),
        grids=gate_stats(grids),
        prototype_stats=[b["stats"] for b in data],
        repeat_max=[b["repeat_max"] for b in data],
        binding=data[0]["binding"],
    )
    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    fields = list(dict.fromkeys(k for r in records for k in r))
    with (OUT / "decisions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(Counter(r["kind"] for r in records))


if __name__ == "__main__":
    main()

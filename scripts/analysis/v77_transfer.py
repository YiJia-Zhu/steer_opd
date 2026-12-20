"""Select a fixed two-update policy using only the initial DAPO training groups."""
import argparse
from collections import Counter
import csv
from math import comb
from pathlib import Path
from statistics import median

import torch

from v77_eval import compare, grade
from v77_grid_report import STUDENTS, verify_geometry, verify_update
from v77_report import audit, decision
from v77_stage import BASE, activate_verl, bound, read, save, sha
from v77_think import first, second


def coverage(flags):
    """Estimate joint success and normal termination. The unit is one training question."""
    counts, correct, invalid = Counter(), set(), set()
    for q, good, wrong in flags:
        if type(good) is not bool or type(wrong) is not bool or (good and wrong):
            raise ValueError("Conflicting or missing outcomes")
        counts[q] += 1
        if good:
            correct.add(q)
        elif not wrong:
            invalid.add(q)
    if set(counts.values()) != {4}:
        raise ValueError("Each training question requires four outcomes")
    h, n = len(correct-invalid), len(counts)
    p = h/n
    explore = 2*h > n
    # Exact probability of crossing the threshold under empirical group resampling.
    flip = sum(comb(n, j)*p**j*(1-p)**(n-j) for j in range(n+1) if (2*j > n) != explore)
    return dict(total=n, solved=len(correct), invalid_groups=len(invalid), healthy=h,
                resample_flip=flip, explore=explore)


def select(k, *, positive=False):
    path = BASE/k/"grades1.json"
    flags = read(path)["flags"]
    selection = coverage(flags)
    assert selection["total"] == 32
    explore_arm = "repel_sum" if positive else "bare_sum"
    return dict(**selection, grades=sha(path), arm=explore_arm if selection["explore"] else "med_sum")


def signals(k):
    """Measure the sign at fixed natural marks, independently of the branch selection."""
    from v77_context import diagnostics
    sig = torch.load(BASE/k/"signals.pt", map_location="cpu", weights_only=True)
    flags = read(BASE/k/"grades1.json")["flags"]
    masks = [torch.full_like(v, wrong, dtype=torch.bool)
             for (_, _, wrong), v in zip(flags, sig["b"], strict=True)]
    reverse = [-v for v in sig["b"]]
    joint = [torch.stack((torch.zeros_like(a), a, b)).median(dim=0).values
             for a, b in zip(sig["a"], sig["b"], strict=True)]
    stats = {}
    for label, values in [("bare_sum", reverse), ("med_sum", joint)]:
        marks = diagnostics(k, values, masks, signed=True)
        stats[label] = dict(marks=marks, norm=float(torch.cat(values).double().norm()))
    return stats


def verify_arm(k, arm):
    if arm == "med_sum":
        for step in (1, 2):
            verify_update(k, arm, step)
    elif arm in ("bare_sum", "repel_sum"):
        first([arm], k)
        second(arm, True, k)
        for step in (1, 2):
            update = read(BASE/k/arm/f"update{step}.json")
            if arm == "bare_sum":
                assert update["projection"] == {"only_branch": "wrong"}
            else:
                verify_geometry(update, "sum")
    else:
        raise ValueError(arm)
    data, scores = audit(k, arm)
    pilot = grade(k, arm, "pilot")["stats"]
    rows = grade(k, arm, "eval")["rows"]
    metadata = dict(pilot=pilot, aime_median=median(x["length"] for x in rows[500:]),
                    aime_stops=Counter(x["stop"] for x in rows[500:]))
    return data, scores, metadata


def pilot_comparison(k, route):
    """Rebuild both self-reading inputs and compare paired held-out completions."""
    folder = BASE/k
    first(["bare_sum", "repel_sum"], k)
    base = grade(k, "bare_sum", "pilot")
    vanilla = grade(k, "vanilla", "pilot")
    for arm in ("initial", "vanilla", "grpo", "med_sum", "bare_sum", "repel_sum"):
        path = folder/arm
        g = grade(k, arm, "pilot")
        assert g["inputs"] == base["inputs"] == vanilla["inputs"]
        stats = g["stats"]
        record = dict(student=k, healthy_groups=route["healthy"], selected=route["arm"] == arm,
                      method=arm, correct=stats["correct"], normal=stats["stops"].get("stop", 0),
                      truncated=stats["stops"].get("length", 0), repeated=stats["stops"].get("repeat", 0),
                      mean_length=round(stats["length"], 1), think_end=stats["think_ends"])
        assert record["normal"] + record["truncated"] + record["repeated"] == 128
        for name, ref in (("vanilla", vanilla), ("bare", base)):
            diff = compare(g["rows"], ref["rows"], "pilot")
            record.update({f"vs_{name}_{key}": round(value, 3) for key, value in
                           zip(("pp", "low", "high"), [diff["delta_pp"], *diff["ci"]], strict=True)})
        record.update(gpu="", grad_norm="", cosine="", wrong_over_pos="")
        if arm != "initial":
            receipt = bound(path/"step1.pt", path/"update1.json")
            actor = bound(folder/"pilot.json", path/"pilot.json", receipt["updated_model"])
            assert actor["job"] and receipt["arm"] == arm
            record.update(gpu=receipt["gpu"], grad_norm=round(receipt["norm"], 6))
            if arm in ("med_sum", "repel_sum"):
                geo = verify_geometry(receipt, "sum")
                record.update(cosine=round(geo["cosine"], 4), wrong_over_pos=round(geo["ratio"], 4))
        yield record


def run(stage, pilot_csv=None, *, positive=False):
    # Freeze every route before opening any evaluation file. No search over available results.
    name = "coverage_positive" if positive else "coverage"
    routes = {k: select(k, positive=positive) for k in STUDENTS}
    save(BASE/f"{name}_routes.json", routes)
    print(routes, flush=True)
    if stage == "select":
        return
    if stage == "signals":
        for k in STUDENTS:
            stats = signals(k)
            save(BASE/k/"coverage_signals.json", stats)
            for arm, record in stats.items():
                print(k, arm, record["marks"]["error"])
        return
    activate_verl()
    if stage == "pilot":
        rows = [row for k, route in routes.items() for row in pilot_comparison(k, route)]
        with pilot_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return
    scores, results = {}, {}
    for k, route in routes.items():
        arm = route["arm"]
        report, panel, meta = verify_arm(k, arm)
        result = dict(route=route, report=report, **meta)
        save(BASE/k/f"{name}_audit.json", result)
        results[k] = result
        scores[k] = {(name if key == arm else key): value for key, value in panel.items()}
        print(k, arm, scores[k], meta, flush=True)
    outcome = decision(scores, name, initial_gain=True)
    save(BASE/f"{name}_comparison_initial2_win.json", dict(scores=scores, results=results, outcome=outcome))
    print(outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("select", "signals", "pilot", "audit"))
    parser.add_argument("--pilot-csv", type=Path, default=BASE/"coverage_pilot.csv")
    parser.add_argument("--positive", action="store_true", help="Retain P on the exploration branch too")
    torch.set_num_threads(2)
    args = parser.parse_args()
    if args.positive and args.stage not in ("select", "audit"):
        parser.error("The ablation uses the same pilot table and action diagnostics")
    run(args.stage, args.pilot_csv, positive=args.positive)

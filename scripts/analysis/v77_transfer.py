"""Select a fixed two-update policy using only the initial DAPO training groups."""
import argparse
from collections import Counter
from math import comb
from statistics import median

import torch

from v77_eval import grade
from v77_grid_report import STUDENTS, verify_update
from v77_report import audit, decision
from v77_stage import BASE, activate_verl, read, save, sha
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


def select(k):
    path = BASE/k/"grades1.json"
    flags = read(path)["flags"]
    selection = coverage(flags)
    assert selection["total"] == 32
    return dict(**selection, grades=sha(path), arm="bare_sum" if selection["explore"] else "med_sum")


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
    elif arm == "bare_sum":
        first([arm], k)
        second(arm, True, k)
        for step in (1, 2):
            update = read(BASE/k/arm/f"update{step}.json")
            assert update["projection"] == {"only_branch": "wrong"}
    else:
        raise ValueError(arm)
    data, scores = audit(k, arm)
    pilot = grade(k, arm, "pilot")["stats"]
    rows = grade(k, arm, "eval")["rows"]
    metadata = dict(pilot=pilot, aime_median=median(x["length"] for x in rows[500:]),
                    aime_stops=Counter(x["stop"] for x in rows[500:]))
    return data, scores, metadata


def run(stage):
    # Freeze every route before opening any evaluation file. No search over available results.
    routes = {k: select(k) for k in STUDENTS}
    save(BASE/"coverage_routes.json", routes)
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
    scores, results = {}, {}
    for k, route in routes.items():
        arm = route["arm"]
        report, panel, meta = verify_arm(k, arm)
        result = dict(route=route, report=report, **meta)
        save(BASE/k/"coverage_audit.json", result)
        results[k] = result
        scores[k] = {("coverage" if key == arm else key): value for key, value in panel.items()}
        print(k, arm, scores[k], meta, flush=True)
    outcome = decision(scores, "coverage", initial_gain=True)
    save(BASE/"coverage_comparison_initial2_win.json", dict(scores=scores, results=results, outcome=outcome))
    print(outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("select", "signals", "audit"))
    torch.set_num_threads(2)
    run(parser.parse_args().stage)

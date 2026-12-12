"""Paired quick-test results. Keep the four AIME draws together by question."""

from collections import defaultdict

import numpy as np
from results import ci
from study import OUT, read_json

from steer_opd.resumable_core import atomic_json


def main():
    answers = {}
    report = {}
    for arm in ("project", "orig"):
        path = OUT / ("quick2_" + arm)
        records = read_json(path / "eval_rows.json")
        answers[arm] = {
            (r["benchmark"], r["qid"], r["seed"]): int(r["correct"]) for r in records
        }
        assert len(answers[arm]) == 620
        report[arm] = read_json(path / "eval.json")
    assert answers["project"].keys() == answers["orig"].keys()
    for name, n in [("MATH-500", 500), ("AIME2025", 30)]:
        deltas = defaultdict(list)
        for key, score in answers["project"].items():
            if key[0] == name:
                deltas[key[1]].append(score - answers["orig"][key])
        assert len(deltas) == n and all(
            len(v) == (1 if n == 500 else 4) for v in deltas.values()
        )
        report[name] = dict(
            project_minus_orig_pp=ci([100 * np.mean(v) for v in deltas.values()])
        )
    print(report, flush=True)
    atomic_json(OUT / "quick.json", report)


if __name__ == "__main__":
    main()

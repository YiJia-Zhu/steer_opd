"""Paired teacher and student measurements. Resampling unit is a question."""

import csv
import json
from hashlib import sha256
import numpy as np
from fork_cases import OUT

T = ["raw", "full", "prefix", "repeat", "full2"]
S = ["v16", "s16", "v24", "s24"]


def diff(x):
    return x[0] - x[1]


def metrics(records, name):
    def m(k):
        return diff(records[k][name])

    direct = records["branch"]
    good, bad = direct[name + "_span"]
    ab, ba = m("AB"), m("BA")
    yes, no = m("check_good"), m("check_wrong")
    return dict(
        first=m("branch"),
        span=sum(good) - sum(bad),
        per_token=sum(good) / len(good) - sum(bad) / len(bad),
        good_lp=direct[name][0],
        wrong_lp=direct[name][1],
        choice=(ab + ba) / 2,
        robust=min(ab, ba),
        reverse=max(ab, ba),
        check=yes - no,
        accept=yes,
        reject=-no,
        both=min(yes, -no),
    )


def ci(x):
    x = np.asarray(x)
    assert x.size and np.isfinite(x).all()
    return np.quantile(
        np.random.default_rng(42).choice(x, (20000, len(x))).mean(axis=1),
        [0.025, 0.975],
    ).tolist()


def compare(a, b):
    a, b = map(np.array, (a, b))
    change = b - a
    return dict(
        n=len(a),
        base=float(a.mean()),
        treated=float(b.mean()),
        before=int((a > 0).sum()),
        after=int((b > 0).sum()),
        up=int(((a <= 0) & (b > 0)).sum()),
        down=int(((a > 0) & (b <= 0)).sum()),
        mean=float(change.mean()),
        ci=ci(change),
        abs=float(abs(change).mean()),
        maximum=float(abs(change).max()),
    )


def load():
    source = OUT / "cases.json"
    binding = sha256(source.read_bytes()).hexdigest()
    cases = json.loads(source.read_text())
    sections = []
    for models, files in [
        (T, [f"teacher_{i}" for i in range(4)]),
        *[([k], [k]) for k in S],
    ]:
        paths = [OUT / (f + ".json") for f in files]
        if models != T and not all(p.exists() for p in paths):
            continue
        dataset = [{} for _ in cases]
        for path in paths:
            data = json.loads(path.read_text())
            assert data["binding"] == binding
            for r in data["records"]:
                assert r["kind"] not in dataset[r["j"]]
                dataset[r["j"]][r["kind"]] = r
        assert all(len(row) == 5 for row in dataset)
        sections.append((models, dataset))
    result = []
    for j, r in enumerate(cases):
        row = dict(
            j=j,
            **{k: v for k, v in r.items() if k not in ("prefix", "question", "after")},
        )
        for models, dataset in sections:
            branch = dataset[j]["branch"]
            stem = "t" if models == T else "s"
            row.update({stem + "_" + k: branch[k] for k in ["pos", "first", "tokens"]})
            if models == T:
                row.update(weight=branch["weight"], degrees=branch["degrees"])
            for name in models:
                row.update(
                    {name + "_" + k: v for k, v in metrics(dataset[j], name).items()}
                )
        result.append(row)
    if (OUT / "grades.json").exists():
        grades = json.loads((OUT / "grades.json").read_text())
        assert grades["binding"] == binding
        assert len(grades["rows"]) == 8 * len(cases)
        for j, r in enumerate(result):
            for arm in ("good", "wrong"):
                subset = [x for x in grades["rows"] if x["j"] == j and x["arm"] == arm]
                assert sorted(x["seed"] for x in subset) == list(range(101, 105))
                r[arm + "_hits"] = sum(x["correct"] for x in subset)
                for k in ["stop", "repetition", "length"]:
                    r[arm + "_" + k] = sum(x["finish"] == k for x in subset)
    return result


def report(rows):
    summary = {"n": len(rows), "active": sum(r["weight"] > 0 for r in rows)}
    for a, b in [
        ("raw", "full"),
        ("raw", "repeat"),
        ("full", "full2"),
        ("prefix", "full"),
        ("repeat", "full2"),
        ("v24", "s24"),
        ("v16", "s16"),
        ("s16", "s24"),
        ("v16", "v24"),
    ]:
        if b + "_first" not in rows[0] or a + "_first" not in rows[0]:
            continue
        summary[a + "_" + b] = {}
        for key in (
            "first",
            "span",
            "per_token",
            "choice",
            "robust",
            "reverse",
            "check",
            "accept",
            "reject",
            "both",
            "wrong_lp",
            "good_lp",
        ):
            summary[a + "_" + b][key] = compare(
                *[[r[k + "_" + key] for r in rows] for k in (a, b)]
            )
    if all(k + "_first" in rows[0] for k in S):
        summary["change16to24"] = {
            metric: compare(
                *[
                    [
                        r[model + "24_" + metric] - r[model + "16_" + metric]
                        for r in rows
                    ]
                    for model in ("v", "s")
                ]
            )
            for metric in ("first", "span", "per_token", "choice", "wrong_lp", "good_lp")
        }
    if "good_hits" in rows[0]:
        summary["rollout"] = {
            k: compare(
                *[[r[arm + "_" + k] / 4 for r in rows] for arm in ("wrong", "good")]
            )
            for k in ["hits", "stop", "length", "repetition"]
        }
    return summary


def main():
    rows = load()
    main_rows = [r for r in rows if r["primary"]]
    assert len(set(r["id"] for r in main_rows)) == len(main_rows)
    groups = {
        "all": main_rows,
        "strict": [r for r in main_rows if not r["sensitive"]],
        "extra": [r for r in rows if not r["primary"]],
        "early": [r for r in main_rows if r["t_pos"] < 512],
        "middle": [r for r in main_rows if r["t_pos"] >= 512],
        "equal": [r for r in main_rows if diff(r["t_tokens"]) == 0],
        "teacher_right": [r for r in main_rows if r["raw_first"] > 0],
        "teacher_wrong": [r for r in main_rows if r["raw_first"] <= 0],
        "active": [r for r in main_rows if r["weight"] > 0],
    }
    summary = {k: report(group) for k, group in groups.items() if group}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    with (OUT / "decisions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for pair, values in summary["all"].items():
        if not isinstance(values, dict):
            continue
        print(
            pair,
            [
                (
                    k,
                    r["before"],
                    r["after"],
                    round(r["mean"], 4),
                    [round(x, 4) for x in r["ci"]],
                )
                for k, r in values.items()
                if k not in ("reverse", "per_token")
            ],
        )


if __name__ == "__main__":
    main()

"""Compare primary scores to engine repeats, prefix restriction and forced early answers."""

from collections import Counter
import json
import csv
import re
from p1_summary import OUT, decision, qmeans, boot


def changes(rows, left, right):
    if not rows:
        return None
    values = []
    for r in rows:
        d = r[left] - r[right]
        values.append(dict(id=r["id"], delta=d, absolute=abs(d)))
    per_q = qmeans(values, "delta")
    return dict(
        n=len(rows),
        questions=len(per_q),
        delta=float(per_q.mean()),
        ci=boot(per_q),
        mean_abs=float(qmeans(values, "absolute").mean()),
        max_abs=max(v["absolute"] for v in values),
        wins_left=sum(r[left + "_win"] for r in rows),
        wins_right=sum(r[right + "_win"] for r in rows),
        up=sum(r[left + "_win"] and not r[right + "_win"] for r in rows),
        down=sum(not r[left + "_win"] and r[right + "_win"] for r in rows),
    )


def main(stage="control"):
    all_rows = []
    for i in range(4):
        primary = json.loads((OUT / f"batch_{i}.json").read_text())
        ctrl = json.loads((OUT / f"{stage}_{i}.json").read_text())
        assert primary["binding"] == ctrl["binding"]
        for key in ("natural", "probes", "forced"):
            events = (ctrl if key == "forced" else primary)[key]
            assert all(len(res[key]) == len(events) for res in ctrl["results"].values())
            for j, e in enumerate(events):
                row = {k: v for k, v in e.items() if k not in ("vanilla", "sph")}
                row["origin_ok"] = e["observed"] == e["correct"]
                row["family"] = key
                row["echo"] = bool(
                    re.search(
                        r"(?<![0-9])" + re.escape(e["observed"]) + r"(?![0-9])",
                        e["context"],
                    )
                )
                scores = {name: res[key][j] for name, res in ctrl["results"].items()}
                if key != "forced":
                    scores.update(raw1=e["vanilla"], full1=e["sph"])
                for name in scores:
                    pos, neg, win = decision(dict(e, **scores), name)
                    if "digit" in e:
                        row[name + "_observed_lp"] = scores[name][e["actual_digit"]]
                    elif e["kind"] == "end":
                        row[name + "_observed_lp"] = pos
                    elif key != "forced":
                        row[name + "_observed_lp"] = (
                            pos if row["origin_ok"] and e["kind"] != "reopen" else neg
                        )
                    row[name] = pos - neg
                    row[name + "_win"] = win
                all_rows.append(row)
    actual = [r for r in all_rows if r["family"] != "forced"]
    forced = [r for r in all_rows if r["family"] == "forced"]
    summary = {}
    for name, group in [
        ("actual", actual),
        ("late", [r for r in actual if r["pos"] >= 2048]),
        ("after512", [r for r in actual if r["pos"] >= 512]),
        ("first512", [r for r in actual if r["pos"] < 512]),
        ("numeric", [r for r in actual if r["family"] == "natural"]),
        (
            "wrong_context",
            [r for r in actual if r["family"] == "natural" and not r["origin_ok"]],
        ),
        ("arithmetic", [r for r in actual if r["kind"] == "arithmetic"]),
        ("boxed", [r for r in actual if r["kind"] == "boxed"]),
        (
            "boxed_correct",
            [r for r in actual if r["kind"] == "boxed" and r["origin_ok"]],
        ),
        (
            "boxed_wrong",
            [r for r in actual if r["kind"] == "boxed" and not r["origin_ok"]],
        ),
        ("end", [r for r in actual if r["kind"] == "end"]),
        ("forced", forced),
        ("paired", [r for r in actual if r["kind"] == "natural"]),
        ("reopen", [r for r in actual if r["kind"] == "reopen"]),
        ("correct_end", [r for r in actual if r["kind"] == "end" and r["origin_ok"]]),
        (
            "actual_errors",
            [r for r in actual if r["kind"] == "arithmetic" and not r["origin_ok"]],
        ),
        (
            "arithmetic_early",
            [r for r in actual if r["kind"] == "arithmetic" and r["pos"] < 512],
        ),
        (
            "arithmetic_middle",
            [r for r in actual if r["kind"] == "arithmetic" and 512 <= r["pos"] < 2048],
        ),
        (
            "arithmetic_late",
            [r for r in actual if r["kind"] == "arithmetic" and r["pos"] >= 2048],
        ),
        *[(f"cut{t}", [r for r in forced if r["cut"] == t]) for t in (256, 1024, 2304)],
    ]:
        stats = {}
        for a, b in [
            ("sph", "vanilla"),
            ("prefix", "vanilla"),
            ("sph", "prefix"),
            ("sph", "full1"),
            ("vanilla", "raw1"),
            ("repeat", "vanilla"),
        ]:
            if group and a in group[0] and b in group[0]:
                stats[a + "-" + b] = changes(group, a, b)
        summary[name] = stats
    # Compare the change in the teacher score assigned to the observed
    # action, which can differ in sign from the margin change.
    observed = {}
    for kind in ("arithmetic", "boxed", "end", "natural", "wrong_only", "reopen"):
        for ok in (True, False):
            sample = [r for r in actual if r["kind"] == kind and r["origin_ok"] == ok]
            if not sample:
                continue
            values = qmeans(sample, "sph_observed_lp") - qmeans(
                sample, "vanilla_observed_lp"
            )
            observed[kind + ("_correct" if ok else "_incorrect")] = dict(
                n=len(sample),
                questions=len(values),
                delta=float(values.mean()),
                ci=boot(values),
                vanilla=float(qmeans(sample, "vanilla_observed_lp").mean()),
            )
    summary["observed_logprob"] = observed
    summary["echo_final_110_chars"] = dict(
        Counter(
            "correct" if r["origin_ok"] else "wrong"
            for r in actual
            if r["family"] == "natural" and r["echo"]
        )
    )
    (OUT / f"{stage}_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (OUT / f"{stage}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in all_rows for k in row))
        )
        writer.writeheader()
        writer.writerows(all_rows)
    print(len(actual), len(forced))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--bounded", action="store_true")
    main("bounded" if parser.parse_args().bounded else "control")

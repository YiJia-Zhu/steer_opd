"""Frozen subgroups and question-paired inference. No evaluation-time steering."""

import csv
import sys

import numpy as np
import torch
from study import ARMS, OUT, digest, read_json

from steer_opd.resumable_core import atomic_json


def load(name):
    return torch.load(OUT / name, map_location="cpu", weights_only=True)


def save_table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def ci(values):
    x = np.array(values, dtype=float)
    if not len(x):
        return [None] * 3
    rng = np.random.default_rng(42)
    boot = np.concatenate([rng.choice(x, (500, len(x))).mean(1) for _ in range(40)])
    return [float(x.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()]


def all_scores(data, name):
    records = read_json(OUT / (name + ".json"))
    assert records["binding"] == digest(data) and len(records["pairs"]) == len(
        data["cases"]
    )
    return {
        metric: np.array([r[metric] for r in records["pairs"]])
        for metric in ("first", "full")
    }


def diagnostics():
    records = load("profiles.pt")
    items = load("test.pt")
    assert len(items) == len(records) == 32
    scores = {arm: load("heldout_" + arm + ".pt") for arm in ARMS}
    rows = []
    for j, (i, profile) in enumerate(zip(items, records, strict=True)):
        assert i["id"] == profile["id"]
        teacher_mask = profile["valid"]
        orig_open = profile["orig"]["w"] > 0

        def align(token_values):
            values = torch.segment_reduce(
                token_values[: int(i["tl"].sum())], "mean", lengths=i["tl"]
            )
            return torch.repeat_interleave(values, i["sl"])

        for arm in ARMS:
            stats = profile[arm]
            lp = (align(scores[arm][j]) - align(scores["raw"][j])).abs()
            for lo, hi in [(0, 512), (512, 2048), (2048, 100000), (0, 100000)]:
                zone = torch.zeros_like(teacher_mask)
                zone[lo:hi] = True
                m = zone & teacher_mask
                if not m.any():
                    continue
                frac = align(zone.float()) * i["mask"][: len(lp)]
                rate = stats["w"] > 0
                rows.append(
                    dict(
                        id=i["id"],
                        arm=arm,
                        band=f"{lo + 1}-{hi}",
                        n=int(m.sum()),
                        active=float(rate[m].float().mean()),
                        deg=float(stats["deg"][m].mean()),
                        move=float(stats["move"][m].mean()),
                        switched_on=float((rate[m] & ~orig_open[m]).float().mean()),
                        switched_off=float((~rate[m] & orig_open[m]).float().mean()),
                        abs_shift=float((frac * lp).sum() / frac.sum()),
                    )
                )
    save_table("geometry_by_question.csv", rows)
    totals = []
    for band in dict.fromkeys(r["band"] for r in rows):
        for arm in ARMS:
            subset = [r for r in rows if r["arm"] == arm and r["band"] == band]
            totals.append(
                dict(
                    band=band,
                    arm=arm,
                    n=len(subset),
                    tokens=sum(r["n"] for r in subset),
                    **{k: np.mean([r[k] for r in subset]) for k in list(rows[0])[4:]},
                )
            )
    save_table("geometry.csv", totals)
    print(*totals[-5:], sep="\n")
    return totals


def groups(data, teacher, before):
    cases = data["cases"]
    t = teacher["raw"]["full"]
    s = before["full"]
    for kind in (
        "natural",
        "arithmetic",
        "direct",
        "inline",
        "display",
        "observed",
        "integer",
    ):
        main = np.array([c["kind"] == kind for c in cases])
        assert len(set(c["id"] for c in cases if c["kind"] == kind)) == main.sum()
        assert np.isfinite(t[main]).all() and np.isfinite(s[main]).all()
        matched = np.array(
            [
                all(len(c[model][2]) == len(c[model][3]) for model in ("s", "t"))
                for c in cases
            ]
        )
        if kind in ("inline", "display"):
            first = teacher["raw"]["first"]
            tests = dict(
                all=main, T_format=main & (first > 0), S_format=main & (first < 0)
            )
        else:
            tests = dict(
                all=main,
                Tpos_Sneg=main & (t > 0) & (s < 0),
                both_pos=main & (t > 0) & (s > 0),
                Tneg=main & (t < 0),
                Spos=main & (s > 0),
                matched=main & matched,
                Tpos_Sneg_matched=main & matched & (t > 0) & (s < 0),
            )
        for label, mask in tests.items():
            yield kind, label, mask


def calculate():
    torch.set_num_threads(2)
    table = diagnostics()
    data = read_json(OUT / "all_cases.json")
    teacher = {arm: all_scores(data, "all_teacher_" + arm) for arm in ARMS}
    before = all_scores(data, "student_before")
    after = {arm: all_scores(data, "student_" + arm) for arm in ARMS}
    results = []
    subgroups = {}
    for kind, group, mask in groups(data, teacher, before):
        keys = [c["id"] for c, b in zip(data["cases"], mask, strict=True) if b]
        subgroups[kind + "/" + group] = keys
        for metric in ("full", "first"):
            t = teacher["raw"][metric][mask]
            s = before[metric][mask]
            for role, start, scored in [("teacher", t, teacher), ("student", s, after)]:
                y = {a: x[metric][mask] for a, x in scored.items()}
                for arm, z in y.items():
                    delta = z - start
                    row = dict(
                        kind=kind,
                        group=group,
                        metric=metric,
                        role=role,
                        arm=arm,
                        n=len(z),
                        positive_before=int((start > 0).sum()),
                        positive_after=int((z > 0).sum()),
                        improved=int(((start <= 0) & (z > 0)).sum()),
                        regressed=int(((start > 0) & (z <= 0)).sum()),
                        base=float(start.mean()) if len(z) else None,
                    )
                    for key, v in [
                        ("gain", delta),
                        ("project_minus_arm", y["project"] - z),
                    ]:
                        avg, lo, hi = ci(v)
                        row.update({key: avg, key + "_lo": lo, key + "_hi": hi})
                    results.append(row)
                    if (
                        metric == "full"
                        and role == "student"
                        and group == "Tpos_Sneg"
                        and arm == "orig"
                    ):
                        print(kind, row, flush=True)
    save_table("estimates.csv", results)
    assert read_json(OUT / "subgroups.json") == subgroups
    inputs = load("train17_inputs.pt")
    updates = {
        arm: {
            k: v
            for k, v in read_json(OUT / ("student_" + arm + ".json")).items()
            if k != "pairs"
        }
        for arm in ARMS
    }
    assert all(
        x["source"] == inputs["source"] and x["valid"] == inputs["valid"]
        for x in updates.values()
    )
    atomic_json(
        OUT / "validation.json",
        dict(
            geometry=table,
            calibration=read_json(OUT / "cal.json"),
            estimates=results,
            train_shift=inputs["avg"],
            updates=updates,
            binding=digest(data),
        ),
    )
    print("Validation complete.", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["teacher"]:
        torch.set_num_threads(2)
        diagnostics()
    else:
        calculate()

"""Geodesic rotation budgets, boundary crossings and paired likelihood changes."""

import csv
import json
import math
from pathlib import Path
import numpy as np
from theta_probe import OUT, ROOT

MODES = ("axis", "scale", "exact", "weak")


def geometry(theta, projection):
    z = np.clip(np.asarray(projection, dtype=np.float64), -1, 1)
    phi = np.arccos(z)
    w = np.maximum(0, np.tanh(-30 * np.sin(theta / 2) * z))
    old = 0.2 * w * phi
    return dict(
        theta=theta + np.zeros_like(z),
        phi=phi,
        w=w,
        axis=old,
        scale=old * theta / (np.pi / 2),
        exact=0.2 * w * theta,
        weak=old * 0.1,
    )


def describe(v):
    if not len(v):
        return {}
    return {
        **dict(
            zip(
                ["min", "median", "p95", "p99", "max"],
                np.quantile(v, [0, 0.5, 0.95, 0.99, 1]).tolist(),
                strict=True,
            )
        ),
        "mean": float(np.mean(v)),
    }


def rotation_summary(g, mask):
    theta = g["theta"][mask]
    phi = g["phi"][mask]
    w = g["w"][mask]
    on = w > 0
    out = dict(
        n=len(w),
        active=int(on.sum()),
        w_ge_060=int((w >= 0.6).sum()),
        w=describe(w[on]),
        phi=describe(np.degrees(phi[on])),
    )
    for k in MODES:
        delta = g[k][mask]
        out[k] = dict(
            all_mean=float(np.degrees(delta).mean()),
            degrees=describe(np.degrees(delta[on])),
            over_theta=int((delta > theta).sum()),
            cross=int((on & (phi - delta < np.pi / 2)).sum()),
            past_student_projection=int(
                (on & (phi - delta < np.pi / 2 - theta / 2)).sum()
            ),
            maximum_relative=float(np.max(delta / theta)),
        )
    out["scale_minus_exact"] = describe(np.degrees((g["scale"] - g["exact"])[mask][on]))
    return out


def mean_ci(x):
    x = np.asarray(x)
    values = np.random.default_rng(42).choice(x, (20000, len(x))).mean(1)
    return dict(mean=float(np.mean(x)), ci=np.quantile(values, [0.025, 0.975]).tolist())


def stats(arr, mask):
    diff = arr[mask]
    return dict(
        n=len(diff),
        signed=mean_ci(diff),
        abs=float(np.abs(diff).mean()),
        max_abs=float(np.max(np.abs(diff))),
    )


def scores(data):
    action = {}
    for mode, ref in [(k, "raw") for k in (*MODES, "repeat")] + [
        ("exact2", "exact"),
        ("exact", "scale"),
        ("exact", "weak"),
        ("scale", "weak"),
    ]:
        differences = []
        for b in data:
            for u, v in zip(b["actions"][mode], b["actions"][ref], strict=True):
                differences.append(np.array(u) - np.array(v))
        signed = np.array([x.mean() for x in differences])
        action[mode + "-" + ref] = dict(
            n=len(differences),
            signed=mean_ci(signed),
            mean_abs=float(np.mean([abs(x).mean() for x in differences])),
            per_token_p99=float(np.quantile(np.abs(np.concatenate(differences)), 0.99)),
        )
    return action


def fork_stats(data):
    pairs = {int(j): v for b in data for j, v in b["forks"].items()}
    assert set(pairs) == set(range(28))
    with (OUT.parent / "sphvmf_forks" / "decisions.csv").open() as f:
        decisions = list(csv.DictReader(f))
    assert all(r["primary"] == "True" for r in decisions[:28])
    mask = np.array(
        [float(r["raw_first"]) > 0 >= float(r["s24_first"]) for r in decisions[:28]]
    )
    assert mask.sum() == 11
    report = {}
    by_case = [
        dict(index=r["index"], disagree=bool(mask[i]))
        for i, r in enumerate(decisions[:28])
    ]
    for measure in ["first", "span", "observed"]:
        values = {}
        for mode in ("raw", *MODES, "repeat", "exact2"):
            v = []
            for j in range(28):
                g, b = pairs[j][mode]
                val = {"first": g[0] - b[0], "span": sum(g) - sum(b), "observed": b[0]}[
                    measure
                ]
                by_case[j][measure + "_" + mode] = val
                v.append(val)
            values[mode] = np.array(v)
        trimmed = mask & np.array(
            [r["index"] not in ("36", "91") for r in decisions[:28]]
        )
        for name, sel in [
            ("all", np.ones(28, dtype=bool)),
            ("disagree", mask),
            ("disagree_trimmed", trimmed),
        ]:
            section = report.setdefault(name, {}).setdefault(measure, {})
            for mode, scores in values.items():
                section[mode] = stats(scores - values["raw"], sel)
                section[mode]["vs_axis"] = mean_ci((scores - values["axis"])[sel])
                if measure != "observed":
                    section[mode].update(
                        wins=int((scores[sel] > 0).sum()),
                        flips=int(
                            np.sum((scores[sel] > 0) != (values["raw"][sel] > 0))
                        ),
                    )
    with (OUT / "forks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=by_case[0].keys())
        w.writeheader()
        w.writerows(by_case)
    return report


def angles():
    suite = (
        ROOT
        / "outputs/step_5_eval/math500_suite/dapo_formal_spherical_vmf_axis_a020_lr1e6_step24"
    )
    run = Path(json.loads((suite / "summary.json").read_text())["run_dir"])
    rows = []
    for line in (run / "logs/training_events.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec.get("event") != "dynamic_sv_direction":
            continue
        theta = math.radians(rec["prototype_angle_deg"])
        g = geometry(theta, -math.sin(theta / 2))
        rows.append(
            dict(
                step=rec["step"],
                theta=rec["prototype_angle_deg"],
                at_teacher_w=float(g["w"]),
                at_teacher_old=math.degrees(g["axis"]),
                at_teacher_exact=math.degrees(g["exact"]),
                boundary_slope=0.2 * math.pi / 2 * 30 * math.sin(theta / 2),
                scaled_alpha=0.2 * theta / (math.pi / 2),
            )
        )
    assert [r["step"] for r in rows] == list(range(1, 25))
    with (OUT / "training.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    summary = {"training": angles()}
    for name, ids in [("early", [-1]), ("late", range(4))]:
        data = [json.loads((OUT / f"batch_{i}.json").read_text()) for i in ids]
        arrays = [np.load(OUT / f"geometry_{i}.npy") for i in ids]
        theta = np.concatenate(
            [np.full(len(a), b["theta"]) for a, b in zip(arrays, data, strict=True)]
        )
        _, pos, z, _ = np.concatenate(arrays).T
        g = geometry(theta, z)
        summary[name] = dict(
            angles=[math.degrees(b["theta"]) for b in data],
            responses=sum(len(b["rows"]) for b in data),
            prefix=rotation_summary(g, pos < 512),
            tail=rotation_summary(g, pos >= 512),
            actions=scores(data),
        )
        if name == "late":
            summary["forks"] = fork_stats(data)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

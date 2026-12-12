"""Track incorrect responses in the same teacher space across OPD checkpoints."""

from collections import Counter, defaultdict
import csv
import numpy as np
import torch

from centroid_data import NAMES, OUT, records, samples
from p1_student import DIAG
from steer_opd.p0_reference import TEACHER
from steer_opd.resumable_core import atomic_json, digest, read_json

DRAWS = 5000
STEPS = (8, 16, 24)


def dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if (n < 1e-12).any():
        raise ValueError("Empty prototype")
    return x / n


def degrees(x, y):
    return np.degrees(np.arccos(np.clip(dot(unit(x), unit(y)), -1, 1)))


def project(x, s, t):
    """Orthogonal coordinate on the line T+ -> S+; no clipping."""
    gap = dot(s - t, s - t)
    if (gap < 1e-12).any():
        raise ValueError("Coincident anchors")
    return dot(x - t, s - t) / gap


def geometry(x, s, t):
    return dict(
        angle_s=degrees(x, s),
        angle_t=degrees(x, t),
        anchor_angle=degrees(s, t),
        position=project(unit(x), unit(s), unit(t)),
        raw_position=project(x, s, t),
        l2_s=np.linalg.norm(x - s, axis=-1),
        l2_t=np.linalg.norm(x - t, axis=-1),
    )


def grouped(data, label, pool, allowed=None):
    by_id = defaultdict(list)
    for row, h in zip(data["index"], data[pool].numpy(), strict=True):
        key = (row["id"], row["seed"])
        if row["label"] == label and (allowed is None or key in allowed):
            by_id[row["id"]].append(h)
    return {k: np.mean(v, axis=0, dtype=np.float64) for k, v in by_id.items()}


def centroid(group, ids):
    return np.mean([group[q] for q in sorted(ids)], axis=0)


def permutation(data, pool, ids, draws=DRAWS):
    """Shuffle outcomes within questions, preserving the number of correct answers."""
    rng = np.random.default_rng(42)
    rows = defaultdict(list)
    for r, h in zip(data["index"], data[pool].numpy(), strict=True):
        if r["id"] in ids:
            rows[r["id"]].append((r["label"] == "right", h))
    # Row zero is the observed labeling. Use a Gram matrix to compute all angles.
    states, positive, negative = [], [], []
    for q in sorted(ids):
        labels, hidden = zip(*rows[q])
        n, k = len(labels), sum(labels)
        assert 0 < k < n
        masks = rng.random((draws, n)).argsort(axis=1) < k
        masks = np.vstack((labels, masks))
        positive.append(masks / k)
        negative.append((~masks) / (n - k))
        states.extend(hidden)
    h = np.asarray(states, dtype=np.float64)
    gram = h @ h.T
    p, m = np.hstack(positive), np.hstack(negative)
    pg, mg = p @ gram, m @ gram
    cos = dot(pg, m) / np.sqrt(dot(pg, p) * dot(mg, m))
    angles = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return dict(
        observed=angles[0],
        null_median=np.median(angles[1:]),
        p=float(np.mean(angles >= angles[0])),
    )


def length_check(data, pool, ids):
    """Hold prefix depth fixed, or shuffle within the same full-length bin."""
    bins = defaultdict(lambda: defaultdict(list))
    for i, (row, length) in enumerate(zip(data["index"], data["lengths"], strict=True)):
        if row["id"] not in ids or (pool == "prefix" and length < 512):
            continue
        bucket = 0 if pool == "prefix" else int(np.log(length / 512) // np.log(1.5))
        bins[row["id"]][bucket].append(i)
    selected = []
    for group in bins.values():
        # One mixed bin per question. The selection only depends on bin counts.
        options = [
            (len(rows), -bucket, rows)
            for bucket, rows in group.items()
            if len({data["index"][i]["label"] for i in rows}) == 2
        ]
        if options:
            selected.extend(max(options)[2])
    index = [data["index"][i] for i in selected]
    kept = {r["id"] for r in index}
    if not kept:
        return dict(n=0)
    subset = {"index": index, pool: data[pool][selected]}
    return dict(n=len(kept), **permutation(subset, pool, kept))


def estimate(x):
    low, high = np.quantile(x[1:], [0.025, 0.975])
    return [float(x[0]), float(low), float(high)]


def compare(teacher, right, wrong, names, draws=DRAWS):
    """Re-estimate fixed anchors and all wrong centroids in each paired resample."""
    fit = set(teacher) & set(right["base"])
    matched = set(teacher).intersection(*(wrong[n] for n in names))
    if len(matched) < 3:
        return dict(n=len(matched), ids=sorted(matched))
    # Use a common set of positive questions for the contemporaneous anchors.
    solved = set(teacher).intersection(*(right[n] for n in names))
    ids = sorted(fit | matched | solved)
    # Same sampled question weights for both anchors and all checkpoints.
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(ids), [1 / len(ids)] * len(ids), size=draws)
    weights = np.vstack((np.ones(len(ids)), weights))
    keep = np.array([q in matched for q in ids])
    valid = (weights[:, keep].sum(1) > 0) & (
        weights[:, [q in fit for q in ids]].sum(1) > 0
    )
    if solved:
        valid &= weights[:, [q in solved for q in ids]].sum(1) > 0
    weights = weights[valid]
    series = defaultdict(list)
    for start in range(0, len(weights), 256):
        w = weights[start : start + 256]

        def mean(group, selected):
            keys = [q for q in ids if q in selected]
            a = w[:, [q in selected for q in ids]]
            return (a / a.sum(1, keepdims=True)) @ np.stack([group[q] for q in keys])

        s, t = mean(right["base"], fit), mean(teacher, fit)
        if solved:
            t_now = mean(teacher, solved)
        for name in names:
            x = mean(wrong[name], matched)
            values = geometry(x, s, t)
            if solved:
                s_now = mean(right[name], solved)
                values.update(
                    current_s=degrees(x, s_now),
                    current_t=degrees(x, t_now),
                    current_gap=degrees(s_now, t_now),
                    right_position=project(unit(s_now), unit(s), unit(t)),
                    current_position=project(unit(x), unit(s_now), unit(t_now)),
                )
                values["wrong_minus_right"] = (
                    values["position"] - values["right_position"]
                )
            for metric, value in values.items():
                series[name, metric].append(value)
    series = {k: np.concatenate(v) for k, v in series.items()}

    def result(first, second=None):
        return {
            m: estimate(series[first, m] - (series[second, m] if second else 0))
            for m in values
        }

    out = dict(
        n=len(matched),
        ids=sorted(matched),
        fit=len(fit),
        solved_ids=sorted(solved),
        draws=len(weights) - 1,
        points={n: result(n) for n in names},
    )
    if "base" in names:
        out["change"] = {n: result(n, "base") for n in names if n != "base"}
    out["s_minus_v"] = result(names[-1], names[-2])
    return out


def analyze(data, pool):
    teacher = grouped(data["teacher"], "teacher", pool)
    right = {n: grouped(data[n], "right", pool) for n in NAMES}
    wrong = {n: grouped(data[n], "wrong", pool) for n in NAMES}
    fit = set(teacher) & right["base"].keys()
    s0, t0 = centroid(right["base"], fit), centroid(teacher, fit)
    rows, tests, sensitivity = [], {}, {}
    for n in NAMES:
        pos = set(teacher) & right[n].keys()
        neg = set(teacher) & wrong[n].keys()
        mixed = pos & neg
        tests[n] = permutation(data[n], pool, mixed)
        sensitivity[n] = length_check(data[n], pool, mixed)
        for view, anchors, probes in [
            ("fixed", fit, neg),
            ("current", pos, neg),
            ("mixed", mixed, mixed),
        ]:
            if view == "fixed":
                s, t = s0, t0
            else:
                s, t = centroid(right[n], anchors), centroid(teacher, anchors)
            x = centroid(wrong[n], probes)
            g = geometry(x, s, t)
            if view == "mixed":
                np.testing.assert_allclose(
                    tests[n]["observed"], g["angle_s"], atol=1e-6
                )
            rows.append(
                dict(
                    pool=pool,
                    name=n,
                    view=view,
                    fit=len(anchors),
                    wrong=len(probes),
                    **g,
                    right_position=project(
                        unit(centroid(right[n], pos)), unit(s0), unit(t0)
                    ),
                )
            )
    paired = {}
    for step in STEPS:
        names = ["base", f"v{step}", f"s{step}"]
        paired[f"from_base_{step}"] = compare(teacher, right, wrong, names)
        paired[f"both_{step}"] = compare(teacher, right, wrong, names[1:])
    paired["all_steps"] = compare(teacher, right, wrong, NAMES)
    # Require both outcomes for both students on exactly the same questions.
    endpoints = ("v24", "s24")
    mixed_ids = set(teacher).intersection(
        *(g[n] for n in endpoints for g in (right, wrong))
    )

    def mixed_only(group):
        return {n: {q: group[n][q] for q in mixed_ids} for n in endpoints}

    paired["mixed_24"] = compare(
        teacher,
        {"base": right["base"], **mixed_only(right)},
        mixed_only(wrong),
        endpoints,
    )
    # Hold the actual question/seed pairs fixed as an additional sensitivity check.
    names = ["base", "v24", "s24"]
    common = set.intersection(
        *[
            {(r["id"], r["seed"]) for r in data[n]["index"] if r["label"] == "wrong"}
            for n in names
        ]
    )
    restricted = {n: grouped(data[n], "wrong", pool, common) for n in names}
    paired["same_seed_24"] = compare(teacher, right, restricted, names)
    return rows, dict(
        permutation=tests,
        length_check=sensitivity,
        paired=paired,
        anchor_ids=sorted(fit),
    )


def main():
    questions = {q["id"]: q["question"] for q in read_json(DIAG)[:128]}
    data = {}
    counts = {}
    for name in ("teacher", *NAMES):
        d = torch.load(OUT / f"{name}_means.pt", weights_only=True, map_location="cpu")
        src = records(name)
        assert d["binding"] == digest(
            [src, questions, TEACHER, 35, 512, "full", "unsteered"]
        )
        assert d["index"] == [{k: r[k] for k in ("id", "seed", "label")} for r in src]
        data[name] = d
        if name != "teacher":
            labels = read_json(OUT / f"{name}_labels.json")["labels"]
            counts[name] = dict(
                labels=Counter(labels),
                finish=Counter(r["finish"] for r in samples(name)["rows"]),
            )
    rows, summary = [], dict(counts=counts, teacher=len(data["teacher"]["index"]))
    for pool in ("prefix", "full"):
        table, summary[pool] = analyze(data, pool)
        rows.extend(table)
    with (OUT / "distances.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(OUT / "summary.json", summary)
    from centroid_figure import plot

    plot(summary, OUT)


if __name__ == "__main__":
    main()

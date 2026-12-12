"""Replay the proposed history projection on archived positive teacher-space means."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs/step_6_summary/dapo_v1/sphvmf_centroids"
DEST = ROOT / "docs/sphvmf"
NAMES = ("teacher", "base", "v8", "v16", "v24", "s8", "s16", "s24")
POOLS = ("prefix", "full")


def positives(name):
    data = torch.load(SRC / f"{name}_means.pt", map_location="cpu", weights_only=True)
    idx = defaultdict(list)
    for i, row in enumerate(data["index"]):
        if row["label"] == ("teacher" if name == "teacher" else "right"):
            idx[row["id"]].append(i)
    return {
        q: np.stack([data[p].numpy()[ii].mean(0, dtype=np.float64) for p in POOLS])
        for q, ii in idx.items()
    }


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    lengths = norm(x)
    if np.any(lengths < 1e-10):
        raise ValueError("Degenerate direction in historical diagnostic")
    return x / lengths[..., None]


def dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def cosine(x, y):
    return dot(unit(x), unit(y))


def residual(gap, history):
    direction = unit(history)
    removed = dot(gap, direction)[..., None] * direction
    rest = gap - removed
    np.testing.assert_allclose(dot(rest, direction), 0, atol=1e-12)
    np.testing.assert_allclose(
        norm(rest) ** 2 + norm(removed) ** 2, norm(gap) ** 2, atol=1e-12
    )
    return rest


def replay(data, ids, pool, method, step, weights):
    # Three disjoint groups. A and B estimate axes independently, C tests future motion.
    key = method + str(step)
    later = method + str(step + 8) if step < 24 else None
    names = ["teacher", "base", key] + ([later] if later else [])
    mat = {k: np.stack([data[k][q][pool] for q in ids]) for k in names}
    base, teacher, current = (unit(mat[k].mean(0)) for k in ["base", "teacher", key])
    p, g = current - base, teacher - current
    r = residual(g, p)
    row = dict(
        pool=POOLS[pool],
        run=key,
        n=len(ids),
        angle_deg=float(np.rad2deg(2 * np.arcsin(norm(g) / 2))),
        p_norm=norm(p),
        g_norm=norm(g),
        cos_pg=cosine(p, g),
        remaining_norm=norm(r) / norm(g),
        removed_sq=cosine(p, g) ** 2,
    )
    values = defaultdict(list)
    for w in np.array_split(weights, 20):

        def axes(mask):
            x = unit(mask @ mat[key])
            h = x - unit(mask @ mat["base"])
            gap = unit(mask @ mat["teacher"]) - x
            return h, gap, residual(gap, h)

        a, b, c = w.transpose(1, 0, 2)
        ha, ga, ra = axes(a)
        hb, gb, rb = axes(b)
        for label, x, y in [
            ("progress", ha, hb),
            ("gap", ga, gb),
            ("residual", ra, rb),
        ]:
            values[label + "_split"].append(cosine(x, y))
        values["within_pg"].append(cosine(ha, ga))
        values["disjoint_pg"].append(cosine(ha, gb))
        # Projection estimated on A, current batch gap on B, future estimated only on C.
        rb_cross = residual(gb, ha)
        values["cross_remaining"].append(norm(rb_cross) / norm(gb))
        if later:
            future = unit(c @ mat[later]) - unit(c @ mat[key])
            # At equal residual norm, rotate the residual around gb uniformly.
            # Its expected unit vector is (||r||/||g||) * unit(g).
            null = (norm(rb_cross) / norm(gb)) * cosine(gb, future)
            actual = cosine(rb_cross, future)
            values["progress_future"].append(cosine(ha, future))
            values["gap_future"].append(cosine(gb, future))
            values["residual_future"].append(actual)
            values["null_future"].append(null)
            values["extra_drop"].append(null - actual)
            values["removed_future"].append(dot(gb - rb_cross, unit(future)) / norm(gb))
    for name in (
        "progress_split",
        "gap_split",
        "residual_split",
        "within_pg",
        "disjoint_pg",
        "cross_remaining",
        "progress_future",
        "gap_future",
        "residual_future",
        "null_future",
        "extra_drop",
        "removed_future",
    ):
        q = (
            np.quantile(np.concatenate(values[name]), [0.1, 0.5, 0.9])
            if name in values
            else [""] * 3
        )
        row.update(
            {
                name + "_" + suffix: v
                for suffix, v in zip(("p10", "median", "p90"), q, strict=True)
            }
        )
    return row


def time_check(data, ids, pool, method, step, weights):
    """Choose A and B without requiring future success on those questions."""
    key = method + str(step)
    later = method + str(step + 8)
    counts = {}

    def diff(left, right, split):
        ix = [i for i, q in enumerate(ids) if q in data[left] and q in data[right]]
        w = weights[:, split, :][:, ix]
        counts["ABC"[split]] = np.median(w.sum(1))
        assert w.sum(1).min() > 0

        def mean(k):
            return unit(w @ np.stack([data[k][ids[i]][pool] for i in ix]))

        return mean(left) - mean(right)

    p = diff(key, "base", 0)
    g = diff("teacher", key, 1)
    f = diff(later, key, 2)
    r = residual(g, p)
    null = norm(r) / norm(g) * cosine(g, f)
    extra = null - cosine(r, f)
    return dict(
        pool=POOLS[pool],
        run=key,
        **counts,
        progress_future=np.median(cosine(p, f)),
        gap_future=np.median(cosine(g, f)),
        null_future=np.median(null),
        residual_future=np.median(cosine(r, f)),
        extra_drop=np.median(extra),
        extra_p10=np.quantile(extra, 0.1),
        extra_p90=np.quantile(extra, 0.9),
    )


def write_rows(name, rows):
    with (DEST / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: round(float(v), 6) if isinstance(v, (np.floating, float)) else v
                    for k, v in row.items()
                }
            )


def main():
    data = {key: positives(key) for key in NAMES}
    ids = sorted(set.intersection(*(set(g) for g in data.values())))
    assert len(ids) == 62
    ranks = np.random.default_rng(42).random((1000, len(ids))).argsort(axis=1)
    w = np.stack(
        [(ranks >= lo) & (ranks < lo + 20) for lo in (0, 20, 40)], axis=1
    ).astype(float)
    assert (w.sum(axis=1) <= 1).all() and (w.sum(axis=2) == 20).all()
    rows = [
        replay(data, ids, p, m, s, w)
        for p in range(2)
        for m in ("v", "s")
        for s in (8, 16, 24)
    ]
    DEST.mkdir(parents=True, exist_ok=True)
    write_rows("progress.csv", rows)
    diag = ROOT / "data/opd/dapo_diag_n1024_v1/questions_source.json"
    ids = sorted(item["id"] for item in json.loads(diag.read_text())[:128])
    assert len(set(ids)) == 128 and all(set(a) <= set(ids) for a in data.values())
    ranks = np.random.default_rng(42).random((1000, len(ids))).argsort(axis=1)
    w = np.stack(
        [ranks < 42, (ranks >= 42) & (ranks < 85), ranks >= 85], axis=1
    ).astype(float)
    assert (w.sum(axis=1) == 1).all()
    write_rows(
        "time_check.csv",
        [
            time_check(data, ids, p, m, s, w)
            for p in range(2)
            for m in ("v", "s")
            for s in (8, 16)
        ],
    )


if __name__ == "__main__":
    main()

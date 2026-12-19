"""Frozen V7.7 replay. No generation, model loading or parameter updates.

Run with .venv-opd/bin/python scripts/analysis/v77_fusion.py from the repository.
Use --plot-only to render the figure from the small, checked-in audit summary.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "outputs/step_6_summary"
OUT = Path(__file__).resolve().parent / "figures/motivation_DAPO"
STEM = "fig_v77_teacher_fusion"
FLOOR = 0.20
N_BOOT = 10000
# Whole aligned spans only. Never use probe labels, correctness or the other candidate.
MARKER = re.compile(r"(?:\${1,2}|#{2,6}|\*\*|---|\\[\[\]()])")


def formatting(piece: str) -> bool:
    token = piece.strip()
    return bool(piece) and (not token or MARKER.fullmatch(token) is not None)


def weights(a, b, fmt):
    """Compute w with the agreement ratio bounded in [0, 1]. Zero a has no effect."""
    a, b, fmt = np.broadcast_arrays(a, b, fmt)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite advantage")
    r = np.divide(b, a, out=np.zeros_like(a, dtype=float), where=a != 0).clip(0, 1)
    return np.where(fmt, FLOOR + (1 - FLOOR) * r, 1.0)


def methods(a, b, u, fmt):
    return dict(
        a=a,
        b=b,
        u=u,
        reverse=a - b,
        text=a * weights(a, 0, fmt),
        shuffled=a * weights(a, u, fmt),
        all_spans=a * weights(a, b, True),
        all_spans_shuffled=a * weights(a, u, True),
        wa=a * weights(a, b, fmt),
    )


def read(path):
    return json.loads(path.read_text())


def audit_ratios(group, base, candidate, control):
    """Ratios of sums, with the whole question (both layouts/all samples) resampled."""
    ids, ix = np.unique(group, return_inverse=True)
    sums = np.stack([np.bincount(ix, weights=x) for x in (base, candidate, control)], axis=1)
    if sums[:, 0].sum() <= 0:
        raise ValueError("Empty ratio denominator")
    picks = np.random.default_rng(42).integers(len(ids), size=(N_BOOT, len(ids)))
    d, y, z = sums[picks].sum(axis=1).T
    d0, y0, z0 = sums.sum(axis=0)
    ok = d > 0

    def ci(x):
        return np.quantile(100 * x[ok] / d[ok], [0.025, 0.975]).tolist()

    return dict(
        questions=len(ids),
        retained_pct=100 * y0 / d0,
        ci_pct=ci(y),
        matched_minus_shuffled_pp=100 * (y0 - z0) / d0,
        ci_diff_pp=ci(y - z),
        nonempty_bootstrap=int(ok.sum()),
    )


def trace(x, a, b, fmt):
    w = weights(a, b, fmt)
    return {k: v.tolist() for k, v in dict(x=np.asarray(x), a=a, b=b, w=w, wa=a * w).items()}


def whole_forks(cases, scores, tokenizer, matched_floor):
    """Pair both candidates over complete, aligned math continuations."""
    paired = {}
    for r, z in zip(cases["records"], scores["scores"], strict=True):
        if r["kind"] != "branch":
            continue
        spans = []
        start_s = start_t = 0
        for i, j, k, l_end in r["ranges"]:
            assert i == start_s and k == start_t and i < j and k < l_end
            start_s, start_t = j, l_end
            piece = tokenizer.decode(r["tokens"][i:j], skip_special_tokens=False)
            s, b, u = (np.mean(z[name][i:j]) for name in ("original", "same", "shuffled"))
            value = (np.mean(r["teacher"][k:l_end]) - s, b - s, u - s, formatting(piece))
            spans.extend([value] * (j - i))
        assert start_s == len(r["tokens"]) == len(z["original"]) and start_t == len(r["teacher"])
        a, b, u, fmt = map(np.asarray, zip(*spans))
        arms = methods(a, b, u, fmt)
        arms["matched_text"] = a * np.where(fmt, matched_floor, 1.0)
        pair = paired.setdefault(r["index"], {})
        assert r["arm"] not in pair
        pair[r["arm"]] = {k: float(np.mean(v)) for k, v in arms.items()}
    assert len(paired) == 27
    out = {}
    deltas = {}
    for key in next(iter(paired.values()))[0]:
        delta = np.array([v[0][key] - v[1][key] for v in paired.values()])
        deltas[key] = delta
        out[key] = dict(D=float(delta.mean()), positive=int((delta > 0).sum()))
    for key, delta in deltas.items():
        out[key]["gained_vs_a"] = [
            i for i, x, y in zip(paired, deltas["a"], delta, strict=True) if x <= 0 < y
        ]
        out[key]["lost_vs_a"] = [i for i, x, y in zip(paired, deltas["a"], delta, strict=True) if y <= 0 < x]
    for key, control in (("b", "u"), ("wa", "shuffled"), ("all_spans", "all_spans_shuffled")):
        x, y = deltas[key], deltas[control]
        out[key]["vs_shuffled"] = dict(
            gained=[i for i, v, w in zip(paired, x, y, strict=True) if v > 0 >= w],
            lost=[i for i, v, w in zip(paired, x, y, strict=True) if w > 0 >= v],
        )
    return out


def layout_audit(original, teacher, same, shuffled, candidates, fixed):
    """Keep pressure on the student format distinct from the two-sided score gap."""
    s = np.asarray(original)
    a, b, u = [np.asarray(x) - s for x in (teacher, same, shuffled)]
    fmt = np.asarray([[formatting(x) for x in pair] for pair in candidates])
    if s.shape != fmt.shape or s.shape[1] != 2:
        raise ValueError("Expected [teacher format, student format] pairs")
    values = methods(a, b, u, fmt)
    values["matched_text"] = a * np.where(fmt, fixed, 1.0)
    result = {}
    for key, v in values.items():
        # Same local logit-margin derivative as in probes. Only d was sampled.
        c = -v[:, 1] * (1 + np.exp(s[:, 0]) - np.exp(s[:, 1]))
        result[key] = dict(
            penalized=int((c > 0).sum()),
            penalty=float(c.clip(min=0).mean()),
            reward=float((-c).clip(min=0).mean()),
            gap=float(abs(v[:, 0] - v[:, 1]).mean()),
        )
    return result


def granite_heading(rows):
    """Post-hoc natural style check. Select by text independently of the mask."""
    prefix = "**Step 1 – ".encode()
    selected = [r for r in rows if r["raw"].startswith(prefix)]
    out = dict(rows=len(selected), questions=len({r["q"] for r in selected}))
    for name, marker in (("bold", b"**"), ("dash", " –".encode())):
        start = prefix.index(marker)
        locations = []
        for r in selected:
            (idx,) = np.flatnonzero((r["lo"] == start) & (r["hi"] == start + len(marker)))
            locations.append(idx)
        a, b, u, fmt, lp = (
            np.array([r[k][i] for r, i in zip(selected, locations, strict=True)])
            for k in ("a", "b", "u", "fmt", "lp")
        )
        out[name] = dict(
            marked=int(fmt.sum()),
            penalized=int((a < 0).sum()),
            penalty={
                k: float(np.mean((-v).clip(min=0) * (-np.expm1(lp))))
                for k, v in methods(a, b, u, fmt).items()
            },
        )
    return out


def probes(group, pieces, original, teacher, same, shuffled, *, matched_floor=None):
    """Candidate order is [alternative, observed]. Only score the observed action."""
    s = np.asarray(original)
    if s.shape != (len(group), 2) or not np.all(s <= 0):
        raise ValueError("Expected pairs of first-action log probabilities")
    a, b, u = [(np.asarray(x) - s)[:, 1] for x in (teacher, same, shuffled)]
    fmt = np.array([formatting(p) for p in pieces])
    values = methods(a, b, u, fmt)
    if matched_floor is not None:
        values["matched_text"] = a * np.where(fmt, matched_floor, 1.0)
    c = {k: -v * (1 + np.exp(s[:, 0]) - np.exp(s[:, 1])) for k, v in values.items()}
    valid = c["a"] > 0
    out = dict(
        n=len(a),
        questions=len(set(group)),
        markers=int(fmt.sum()),
        methods={},
        median_student_p=float(np.median(np.exp(s[:, 1]))),
        median_teacher_p=float(np.median(np.exp(np.asarray(teacher)[:, 1]))),
    )
    for k, v in c.items():
        out["methods"][k] = dict(
            abs_A=float(np.abs(values[k]).mean()),
            signed_C=float(v.mean()),
            abs_C=float(np.abs(v).mean()),
            positive_C=int((v > 0).sum()),
            recovered=int(((v > 0) & ~valid).sum()),
            lost=int(((v <= 0) & valid).sum()),
            retained_count=int((v[valid] > 0).sum()),
            retained_C_pct=100 * v[valid].clip(min=0).sum() / c["a"][valid].sum() if valid.any() else None,
            sign_flips_vs_a=int((values[k] * a < 0).sum()),
        )
    # A magnitude for formatting, C+ on the external teacher's useful math actions.
    for key, data in [
        ("abs_c", {k: abs(v) for k, v in c.items()}),
        ("positive_c", {k: np.where(valid, v.clip(min=0), 0) for k, v in c.items()}),
    ]:
        if data["a"].sum():
            out[key] = audit_ratios(group, data["a"], data["wa"], data["shuffled"])
    if matched_floor is not None:
        # Reuse the attenuation measured on formatting, never fit on the math cases.
        out["matched_text_floor"] = matched_floor
        paired = audit_ratios(group, *(np.where(valid, c[k], 0) for k in ("a", "wa", "matched_text")))
        out["matched_text_delta_pp"] = paired["matched_minus_shuffled_pp"]
        out["matched_text_ci_pp"] = paired["ci_diff_pp"]
    return out, trace(np.arange(1, len(a) + 1), a, b, fmt)


def constructed():
    d = CACHE / "v76_checks"
    cases, scores = read(d / "cases.json"), read(d / "scores.json")
    assert scores["sha"] == cases["binding"] == sha256((d / "tasks.pt").read_bytes()).hexdigest()
    pairs = [
        (r, z) for r, z in zip(cases["records"], scores["scores"], strict=True) if r["kind"] == "contrast"
    ]
    assert len(pairs) == 440
    assert all(
        r["id"] == t["id"] and (r["fmt"], t["fmt"]) == ("inline", "display")
        for (r, _), (t, _) in zip(pairs[::2], pairs[1::2], strict=True)
    )
    assert len({r["id"] for r, _ in pairs}) == 220
    # Decode the actual candidate, including standalone whitespace.
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(ROOT / "assets/models/Qwen3-4B/tokenizer.json"))
    out = dict(binding=scores["sha"])
    for k, name in enumerate(("format", "arithmetic")):
        df = [
            dict(
                id=r["id"],
                piece=tokenizer.decode([r["tokens"][k][1]]),
                teacher=r["teacher"][k],
                **{field: z[field][k] for field in ("original", "same", "shuffled")},
            )
            for r, z in pairs
        ]
        for layout, rows in [("both", df), ("inline", df[::2]), ("display", df[1::2])]:
            stats, pts = probes(
                *[
                    [r[key] for r in rows]
                    for key in ("id", "piece", "original", "teacher", "same", "shuffled")
                ]
            )
            out[f"{name}_{layout}"] = stats
            if name == "format":
                subset = {"both": pairs, "inline": pairs[::2], "display": pairs[1::2]}[layout]
                candidates = [[tokenizer.decode([t]) for t in r["tokens"][0]] for r, _ in subset]
                stats["directions"] = layout_audit(
                    *[[r[key] for r in rows] for key in ("original", "teacher", "same", "shuffled")],
                    candidates,
                    out["format_both"]["abs_c"]["retained_pct"] / 100,
                )
                for key, res in stats["directions"].items():
                    if key in stats["methods"]:
                        np.testing.assert_allclose(
                            res["penalty"] + res["reward"], stats["methods"][key]["abs_C"]
                        )
            if name == "format" and layout == "inline":
                out["format_trace"] = {key: x[:32] for key, x in pts.items()}

    forks = read(CACHE / "v76_solution/fork_scores.json")
    # V7.6 uses a common-prefix pass for both alternatives, not two different tails.
    ref = read(d / "report.json")
    assert len(forks) == 27
    assert not ({r["id"] for r in forks} & {r["id"] for r, _ in pairs})
    for f, row in zip(forks, ref["details"], strict=True):
        assert f["index"] == row["index"] and f["source"] == row["source"]
        for label, field in [("external", "t"), ("self", "same")]:
            lp = f["original"]
            c = -(f[field][1] - lp[1]) * (1 + np.exp(lp[0]) - np.exp(lp[1]))
            np.testing.assert_allclose(c, row[label]["C"], atol=1e-10)
    stats, pts = probes(
        [f["id"] for f in forks],
        [f["first"][1] for f in forks],
        *[[r[k] for r in forks] for k in ("original", "t", "same", "shuffled")],
        matched_floor=out["format_both"]["abs_c"]["retained_pct"] / 100,
    )
    pts["id"] = [r["index"] for r in forks]
    stats["attenuated"] = [
        dict(index=r["index"], action=r["first"][1], w=w)
        for r, w in zip(forks, pts["w"], strict=True)
        if w < 1
    ]
    out.update(forks=stats, fork_trace=pts)
    out["whole_forks"] = whole_forks(cases, scores, tokenizer, stats["matched_text_floor"])
    np.testing.assert_allclose(stats["methods"]["a"]["signed_C"], ref["arms"]["external"]["C"]["mean"])
    for k, arm in [("a", "external"), ("b", "self"), ("reverse", "reverse")]:
        np.testing.assert_allclose(out["whole_forks"][k]["D"], ref["arms"][arm]["D"]["mean"])
        np.testing.assert_allclose(
            out["format_both"]["methods"][k]["abs_C"], ref["arms"][arm]["style"]["abs_C"]["mean"]
        )
    return out


def frozen_rows(key):
    """Verify request binding and reconstruct b on the exact teacher/student byte spans."""
    import torch

    folder = CACHE / "transfer" / key
    batch = CACHE / "granite41_3b/steps24/v76g/01" if key == "granite" else folder / "first"

    def load(name):
        return torch.load(folder / (name + ".pt"), map_location="cpu", weights_only=True)

    meta = read(folder / "score_meta.json")
    data = load("inputs")
    assert data["binding"] == meta["request"]
    labels = read(batch / "outcomes.json")["rows"]
    wrong = {i for i, r in enumerate(labels) if r["wrong"]}
    refs = {r["q"] for r in labels if r["correct"]}
    scores = {}
    for mode in ("plain", "matched", "shuffled"):
        saved = load(mode)
        assert saved["model"] == meta["model"] and saved["request"] == data["binding"]
        scores[mode] = saved["scores"]
        if mode != "plain":
            assert set(scores[mode]) == wrong
    spec = read(batch / (meta["request"] + ".json"))["payload"]
    path = batch / Path(spec["path"]).name
    assert sha256(path.read_bytes()).hexdigest() == spec["sha256"]
    with np.load(path) as z:
        role = json.loads(z["metadata_utf8"].tobytes())["alignment_roles"].index("student")
        parts = {
            k: np.split(z[k], z[k + "_offsets"][1:-1])
            for k in (
                "unit_bytes",
                "unit_ranges",
                "unit_valid",
                "response_utf8",
                "source_token_ids",
                "student_to_unit",
                "alignment_mask",
            )
        }
    weights_by_rule = data["routed"]
    external = torch.load(batch / "observed_logps.pt", map_location="cpu", weights_only=True)
    replay = read(folder / "replay.json")["stats"]
    count = 0
    for i in sorted(wrong):
        y = parts["source_token_ids"][i]
        assert sha256(y.tobytes()).hexdigest() == labels[i]["sha256"]
        assert y.tolist() == data["rows"][i]["token_ids"] and labels[i]["eos"]
        aligned = parts["alignment_mask"][i].astype(bool)
        pos = np.flatnonzero(aligned)
        unit = parts["student_to_unit"][i][pos]
        assert (unit >= 0).all() and parts["unit_valid"][i][unit].all()
        start, end = parts["unit_ranges"][i][unit, role].T
        assert ((start <= pos) & (pos < end)).all()
        raw = parts["response_utf8"][i].tobytes()
        lo, hi = parts["unit_bytes"][i][unit].T
        pieces = [raw[left:right].decode(errors="replace") for left, right in zip(lo, hi, strict=True)]
        fmt = np.array([formatting(p) for p in pieces])
        plain = scores["plain"][i].double().numpy()
        assert role in (0, 1) and parts["unit_ranges"][i].shape[1] == 2
        t0, t1 = parts["unit_ranges"][i][unit, 1 - role].T
        assert (t0 >= 0).all() and (t1 > t0).all()

        def means(lp, left, right):
            prefix = np.r_[0, lp.cumsum()]
            return (prefix[right] - prefix[left]) / (right - left)

        a = means(external[i].double().numpy(), t0, t1) - means(plain, start, end)
        np.testing.assert_allclose(
            a, weights_by_rule["vanilla"][0][i].double().numpy()[pos], atol=5e-5, rtol=1e-5
        )
        b, u = (
            means(scores[name][i].double().numpy() - plain, start, end) for name in ("matched", "shuffled")
        )
        for name, v in [("reverse", b), ("placebo", u)]:
            replayed = weights_by_rule[name][0][i].double().numpy()[pos] / replay["denom_scale"]
            np.testing.assert_allclose(a - v, replayed, atol=5e-5, rtol=1e-5)
        count += len(a)
        yield dict(
            i=i,
            q=labels[i]["q"],
            source="S+" if labels[i]["q"] in refs else "T+",
            pos=pos,
            a=a,
            b=b,
            u=u,
            fmt=fmt,
            lp=plain[pos],
            lo=lo,
            hi=hi,
            raw=raw,
        )
    assert count == replay["neg_opd_tokens"]


def transfer(key):
    folder = CACHE / "transfer" / key
    rows = list(frozen_rows(key))
    by_index = {r["i"]: r for r in rows}

    def cat(k):
        return np.concatenate([r[k] for r in rows])

    a, b, u, fmt, lp = map(cat, ("a", "b", "u", "fmt", "lp"))
    q = np.concatenate([np.full(len(r["a"]), j) for j, r in enumerate(rows)])
    qid = np.unique([r["q"] for r in rows], return_inverse=True)[1][q]
    values = methods(a, b, u, fmt)
    out = dict(
        request=read(folder / "score_meta.json")["request"],
        wrong_rows=len(rows),
        sources={s: sum(r["source"] == s for r in rows) for s in ("S+", "T+")},
        tokens=len(a),
        format_tokens=int(fmt.sum()),
        changed=int((values["wa"] != a).sum()),
    )
    # Magnitude of direct derivative on the sampled logit, before parameter backprop.
    force = {k: np.abs(v) * (-np.expm1(lp)) for k, v in values.items()}
    for label, mask in [("all", np.ones(len(a), bool)), ("format", fmt), ("other", ~fmt)]:
        out[label] = dict(
            abs_A_mean={k: float(abs(x[mask]).mean()) for k, x in values.items()},
            force_sum={k: float(x[mask].sum()) for k, x in force.items()},
            retained=audit_ratios(qid[mask], *(force[k][mask] for k in ("a", "wa", "shuffled"))),
        )
    if key == "granite":
        out["heading"] = granite_heading(rows)
        cases = read(folder / "cases.json")
        out["audited_errors"] = []
        for idx, case in cases.items():
            r = by_index[int(idx)]
            text = case["error"]["text"].encode()
            assert r["q"] == case["question"] and r["raw"].count(text) == 1
            offset = r["raw"].index(text)
            mask = (r["lo"] < offset + len(text)) & (r["hi"] > offset)
            result = span_stats(r, mask)
            # The old cases file used a separate CPU SDPA pass. Only reuse its
            # preselected byte spans. All scores above come from the shared batch.
            assert mask.sum() == case["error"]["tokens"] and r["source"] == case["reference"]
            out["audited_errors"].append(result)
        row, left, right = 0, 0, 112
    else:
        ar = read(folder / "arithmetic.json")
        assert ar["binding"] == out["request"]
        out["audited_errors"] = []
        for c in ar["cases"]:
            if c["correct"] or c["possible_distance"]:
                continue
            r = by_index[c["row"]]
            assert r["q"] == c["q"]
            m = np.isin(r["pos"], c["first_mismatch"]["actions"])
            out["audited_errors"].append(span_stats(r, m))
        if key != "deepseek_low_sft54":
            return out
        row, left, right = 28, 1608, 1720
    r = by_index[row]
    mask = (r["pos"] >= left) & (r["pos"] < right)
    out["trace"] = trace(*(r[k][mask] for k in ("pos", "a", "b", "fmt")))
    out["trace"].update(row=row, source=r["source"])
    return out


def span_stats(r, mask):
    adv = methods(*(r[k][mask] for k in ("a", "b", "u", "fmt")))
    return dict(row=r["i"], positions=r["pos"][mask].tolist(), **{k: float(v.mean()) for k, v in adv.items()})


def analyze():
    return dict(
        floor=FLOOR,
        bootstrap=N_BOOT,
        constructed=constructed(),
        transfer={
            key: transfer(key)
            for key in ["granite", "granite_low_sft54", "deepseek_low_sft54", "olmo_low_sft54"]
        },
    )


def plot(stats):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    ink, muted = "#132D45", "#415D76"
    red, blue, green, amber = "#CC402D", "#2866A9", "#008165", "#F9BB82"
    plt.rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8298AC",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.25))
    fig.subplots_adjust(left=0.065, right=0.976, top=0.813, bottom=0.115, hspace=0.65, wspace=0.15)
    fig.text(0.028, 0.947, "V7.7   双教师评分与加权结果", size=21, weight="bold")
    fig.text(
        0.029,
        0.902,
        "冻结回放    /    外部教师 Qwen3.5-35B-A3B    /    逐位置原始分数，未平滑",
        color=muted,
        size=11,
    )
    handles = []

    def panel(ax, t, title, sub, xlabel, xticks, ylim, yticks, discrete):
        x, a, b, A = (np.asarray(t[k]) for k in ("x", "a", "b", "wa"))
        np.testing.assert_allclose(A, np.asarray(t["w"]) * a)
        ax.set(xlim=(x[0] - 0.5, x[-1] + 0.5), ylim=ylim, xticks=xticks, yticks=yticks)
        ax.set_xlabel(xlabel, labelpad=5)
        ax.set_ylabel("优势（nat）")
        ax.text(0, 1.159, title, transform=ax.transAxes, weight="bold", size=14)
        ax.text(0, 1.043, sub, transform=ax.transAxes, color=muted, size=10.5)
        ax.grid(axis="y", lw=0.65, color="#DCE4ED")
        ax.axhline(0, ls="-", lw=0.9, color="#8194A6", zorder=1)
        ax.fill_between(x, a, A, color=amber, alpha=0.62, zorder=2, lw=0)
        m = "o" if discrete else None
        (line_b,) = ax.plot(x, b, color=blue, lw=1.55, marker=m, ms=3.1, label=r"$b$  条件自教师", zorder=3)
        (line_a,) = ax.plot(x, a, color=red, lw=2.5, marker=m, ms=4.3, label=r"$a$  外部教师", zorder=4)
        (line_A,) = ax.plot(
            x,
            A,
            color=green,
            lw=1.9,
            ls=(0, (3.4, 2.5)),
            marker=m,
            ms=3.4,
            mfc="white",
            mew=1.05,
            label=r"$A=w\,a$  加权后",
            zorder=5,
        )
        if not handles:
            handles.extend(
                [line_a, line_b, line_A, Patch(facecolor=amber, alpha=0.78, label=r"$a$ 与 $A$ 的差距")]
            )

    def note(ax, t, x, xy, body):
        i = t["x"].index(x)
        ax.annotate(
            body,
            xy=(x, t["a"][i]),
            xytext=xy,
            ha="left",
            va="center",
            fontsize=10,
            linespacing=1.45,
            zorder=6,
            arrowprops=dict(arrowstyle="->", lw=1.05, color=muted),
            bbox=dict(boxstyle="round,pad=.4", fc="white", ec="#B6C8D7", alpha=0.95),
        )

    q = stats["constructed"]
    g, d = (stats["transfer"][k]["trace"] for k in ("granite", "deepseek_low_sft54"))
    style = q["format_both"]["directions"]
    p = 100 * style["wa"]["penalty"] / style["a"]["penalty"]
    left, right = axes[0]
    panel(
        left,
        q["format_trace"],
        "A    等价排版  ·  Qwen3-4B",
        f"展示前 32 题的行内空格。全部 440 处学生排版的平均惩罚下降 {100 - p:.1f}%。",
        "构造题序号",
        [1, 5, 10, 15, 20, 25, 30, 32],
        (-10, 12),
        [-10, -5, 0, 5, 10],
        True,
    )
    t = q["fork_trace"]
    panel(
        right,
        t,
        "B    数学分叉  ·  Qwen3-4B",
        "27 个分叉中，绿色编号的 4 处被削弱。外部方向有误的 3 处仍未修正。",
        "分叉在诊断集中的原始编号",
        t["x"],
        (-22, 2.5),
        [-20, -15, -10, -5, 0],
        True,
    )
    right.set_xticklabels(t["id"], rotation=53, ha="right", fontsize=8.6)
    for label, w in zip(right.get_xticklabels(), t["w"], strict=True):
        if w < 1:
            label.set_color(green)
            label.set_fontweight("bold")
    j = t["id"].index(40)
    note(right, t, t["x"][j], (14, -14.5), f"第 40 题的公式分隔符\n{t['a'][j]:+.2f}  →  {t['wa'][j]:+.2f}")
    left, right = axes[1]
    panel(
        left,
        g,
        "C    原始 Granite-4.1-3B  ·  首批第 0 行",
        "同题学生正解。浅蓝色标出将回文条件错误套在里程差上的片段。",
        "学生 token 位置",
        np.arange(0, 111, 10),
        (-23, 2.5),
        [-20, -15, -10, -5, 0],
        False,
    )
    err = stats["transfer"]["granite"]["audited_errors"][0]["positions"]
    left.axvspan(min(err) - 0.5, max(err) + 0.5, fc="#DCECF9", zorder=0)
    j = g["x"].index(17)
    note(left, g, 17, (28, -13.1), f"位置 17 的公式分隔符\n{g['a'][j]:+.2f}  →  {g['wa'][j]:+.2f}")
    note(left, g, 4, (18, -20.5), f"位置 4 的短横线未被削弱   {g['wa'][4]:+.2f}")
    panel(
        right,
        d,
        "D    DeepSeek-R1-Distill-Qwen-1.5B  ·  低学习率 SFT54",
        "首批第 28 行。8 + 27 + 2 + 2 + 1 被写成 39，正确结果为 40。",
        "学生 token 位置",
        np.arange(1610, 1720, 10),
        (-12, 2),
        [-12, -9, -6, -3, 0],
        False,
    )
    x = stats["transfer"]["deepseek_low_sft54"]["audited_errors"][0]["positions"][0]
    j = d["x"].index(x)
    right.axvspan(x - 0.7, x + 0.7, fc="#DCECF9", zorder=0)
    note(
        right,
        d,
        x,
        (1615, -7.3),
        f"位置 {x} 的错误首位 3\n" + rf"$a=A={d['a'][j]:.3f}$" + "    " + rf"$b={d['b'][j]:.3f}$",
    )
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.977),
        frameon=False,
        ncol=4,
        columnspacing=1.4,
        handlelength=2.9,
        fontsize=11.5,
    )
    fig.text(
        0.065,
        0.027,
        "上排每个点来自独立题目，连线只便于比较。下排为连续轨迹。红绿线重合表示保留外部教师的优势，纵轴范围随面板变化。",
        color=muted,
        fontsize=10.5,
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{STEM}.{ext}", dpi=220, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    path = OUT / (STEM + ".json")
    if not args.plot_only:
        stats = analyze()
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stats, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    plot(read(path))
    print(path)


if __name__ == "__main__":
    main()

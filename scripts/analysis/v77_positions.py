"""Audit frozen scores on actions selected in v77_natural before viewing likelihoods."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json

import numpy as np

from v77_fusion import formatting, methods
from v77_natural import ARCHIVE, CACHE, DEST, MODELS, ROOT, TRAIN, read, result

OUT = ROOT / "scripts/analysis/figures/motivation_DAPO"
STEM = "fig_v77_natural_positions"
ORDER = ("granite", "deepseek", "olmo", "qwen")
FIELDS = ("q", "row", "pos", "relative", "label", "kind", "p", "a", "b", "u", "width", "fmt")


def archived(key, refs):
    import torch

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    folder = ARCHIVE[key]
    labels = read(folder / "outcomes.json")["rows"]
    ids = [i for i, r in enumerate(labels) if r["wrong"]]
    teacher = load(folder / "observed_logps.pt")
    if key == "qwen":
        base = CACHE / "v76_solution"
        meta = read(base / "binding.json")
        assert sha256(next(folder.glob("*.npz")).read_bytes()).hexdigest() == meta["training_batch"]
        assert [dict(i=i, q=labels[i]["q"], sha256=labels[i]["sha256"]) for i in ids] == meta["wrong_rows"]
        questions = read(TRAIN)
        for q, (source, other) in refs.items():
            binding = meta["references"][questions[int(q)]["id"]]
            assert binding["source"] == source[0].upper() and binding["mismatch"] == questions[other]["id"]
        lengths = [r["length"] for r in labels]
        raw = load(CACHE / "v7/replay.pt")["single"].double().numpy().ravel()
        assert len(raw) == sum(lengths)
        plain = np.split(raw, np.cumsum(lengths)[:-1])
        lengths = [lengths[i] for i in ids]

        def aligned(name):
            a = np.load(base / f"{name}.npy")
            assert a.shape == (sum(lengths),)
            return dict(zip(ids, np.split(a, np.cumsum(lengths)[:-1]), strict=True))

        same, control = map(aligned, ("same", "shuffled"))
    else:
        base = CACHE / "transfer/granite"
        meta = read(base / "score_meta.json")
        assert (folder / (meta["request"] + ".json")).exists()

        def bound(name):
            scores = load(base / (name + ".pt"))
            assert scores["model"] == meta["model"] and scores["request"] == meta["request"]
            return scores["scores"]

        plain, same, control = map(bound, ("plain", "matched", "shuffled"))
    for i in ids:
        assert len(plain[i]) == len(same[i]) == len(control[i]) == labels[i]["length"]
        yield i, (teacher[i], plain[i], same[i], control[i])


def new_scores(key):
    from steer_opd.checkpoint_identity import checkpoint_content_id

    s = result(key + "_student")
    ext = result("joint_teacher")
    manifest = read(ROOT / "data/opd/dapo_tpass_splits_manifest_v1.json")
    assert ext["model"] == manifest["teacher_model_content_id"]
    assert s["model"] == checkpoint_content_id(ROOT / "assets/models" / MODELS[key])
    rollout = result(key + "_rollout")
    if "model" in rollout:
        assert s["model"] == rollout["model"]
    inputs = read(DEST / f"{key}_student.json")["inputs"]
    joint = read(DEST / "joint_teacher.json")["inputs"]
    teacher = read(DEST / f"{key}_teacher.json")["inputs"]
    assert set(joint) == set(ext["scores"])
    assert set(inputs) == set(s["scores"])
    for i, r in inputs.items():
        assert r["y"] == rollout["rows"][int(i)]["y"]
        assert joint[f"{key}_{i}"] == teacher[i]
        assert len(ext["scores"][f"{key}_{i}"]) == len(teacher[i]["y"])

        def expand(name):
            a = np.full(len(r["y"]), np.nan)
            if name in s["scores"][i]:
                a[r["positions"]] = s["scores"][i][name]
            return a

        yield int(i), (ext["scores"][f"{key}_{i}"], expand("plain"), expand("same"), expand("shuffled"))


def fork_coverage(rows):
    pairs = digits = common = 0
    for a, b in combinations(rows, 2):
        if a["q"] != b["q"] or not (a["normal"] and b["normal"]) or (a["ok"] and b["ok"]):
            continue
        pairs += 1
        first = next(((x, y) for x, y in zip(a["text"], b["text"]) if x != y), None)
        if first is None:
            continue
        common += 1
        digits += int(all(x in "0123456789+-=" for x in first))
    return dict(pairs=pairs, differing=common, both_digit_or_sign=digits)


def collect(key):
    path = DEST / f"{key}_labels.json"
    meta = read(path)
    assert sha256((DEST / f"{key}_text.json").read_bytes()).hexdigest() == meta["text_sha"]
    rows = read(DEST / f"{key}_text.json")
    refs = read(DEST / f"{key}_refs.json")
    scores = dict(archived(key, refs) if key in ARCHIVE else new_scores(key))
    data = []
    for c in meta["cases"]:
        i = c["i"]
        assert rows[i]["wrong"] and rows[i]["q"] == c["q"]
        assert rows[i]["text"].encode()[c["lo"] : c["hi"]] == c["piece"].encode()
        ext, plain, same, shuffled = scores[i]

        def mean(v):
            return float(np.mean(np.asarray(v[c["left"] : c["right"]], dtype=float)))

        t = float(np.mean(np.asarray(ext[c["start"] : c["end"]], dtype=float)))
        s, b, u = map(mean, (plain, same, shuffled))
        assert np.isfinite([t, s, b]).all() and max(t, s, b) <= 1e-5
        assert np.isfinite(u) == (refs[str(c["q"])][1] is not None)
        # Span geometric mean. A single token is its actual sampling-model probability.
        data.append(
            [
                c["q"],
                i,
                c["left"],
                c["relative"],
                c["label"],
                c["kind"],
                float(np.exp(s)),
                t - s,
                b - s,
                u - s if np.isfinite(u) else None,
                c["right"] - c["left"],
                formatting(c["piece"]),
            ]
        )
    return dict(
        sha256=sha256(path.read_bytes()).hexdigest(),
        fork_coverage=fork_coverage(rows),
        refs=refs,
        correct=sum(r["ok"] for r in rows),
        wrong=sum(r["wrong"] for r in rows),
        multi_token=sum(c["right"] > c["left"] + 1 for c in meta["cases"]),
        points=data,
    )


def controls(points, target, caliper=0.05):
    """Greedy, no replacement. Never inspect a, b, or u while matching."""
    edges = []
    for i, r in enumerate(points):
        if r["label"] != target:
            continue
        for j, s in enumerate(points):
            if s["label"] != "style" or r["q"] != s["q"]:
                continue
            dp, dt = abs(r["p"] - s["p"]), abs(r["relative"] - s["relative"])
            if dp <= caliper and dt <= 0.25:
                edges.append((r["row"] != s["row"], dp / caliper + dt / 0.25, i, j))
    used, matched = set(), []
    for _, _, i, j in sorted(edges):
        if not {i, j}.intersection(used):
            used.update([i, j])
            matched.append((points[i], points[j]))
    return matched


def pair_stats(pairs, tolerance=0.0):
    """Each question gets one vote across all its pairs, regardless of length."""
    if not pairs:
        return dict(n=0, questions=0)
    grouped = defaultdict(list)
    for x, y in pairs:
        grouped[x["q"]].append((x, y))
    result = dict(
        n=len(pairs),
        questions=len(grouped),
        same_row=sum(x["row"] == y["row"] for x, y in pairs),
        median_gap=float(np.median([abs(x["p"] - y["p"]) for x, y in pairs])),
    )
    for k in ("a", "b", "u"):
        rates = {}
        for q, group in grouped.items():
            if group[0][0][k] is None:
                continue
            rates[str(q)] = float(
                np.mean(
                    [(y[k] - x[k] > tolerance) + 0.5 * (abs(y[k] - x[k]) <= tolerance) for x, y in group]
                )
            )
        result[k] = rates
    return result


def summarize(model):
    rows = [dict(zip(FIELDS, row, strict=True)) for row in model["points"]]
    counts = {}
    for name in ("style", "valid", "error", "repair", "attempt", "final", "sibling"):
        subset = [r for r in rows if name in (r["label"], r["kind"])]
        a, b = np.array([[r["a"], r["b"]] for r in subset]).reshape(-1, 2).T
        counts[name] = dict(
            n=len(subset),
            questions=len({x["q"] for x in subset}),
            a_neg=int((a < 0).sum()),
            b_neg=int((b < 0).sum()),
            strong_weak=int(((a < -1) & (abs(b) < 0.1)).sum()),
            strong_both=int(((a < -1) & (b < -1)).sum()),
            p_median=float(np.median([x["p"] for x in subset])) if subset else None,
        )
    tests = {name: pair_stats(controls(rows, name)) for name in ("valid", "error", "final", "repair")}
    tests["tight"] = pair_stats(controls(rows, "error", 0.02))
    tests["single"] = pair_stats(controls([r for r in rows if r["width"] == 1], "error"))
    tests["within_row"] = pair_stats([(x, y) for x, y in controls(rows, "error") if x["row"] == y["row"]])
    tests["arithmetic"] = pair_stats(controls([r for r in rows if r["kind"] != "review"], "error"))
    tests["near_ties"] = pair_stats(controls(rows, "error"), tolerance=0.1)
    return dict(groups=counts, matched=tests, origins=dict(Counter(r["kind"] for r in rows)))


def pool(stats, test):
    # One vote per question, averaging over students that have a pair for that question.
    by_q = defaultdict(list)
    n = 0
    for item in stats.values():
        match = item["matched"][test]
        n += match["n"]
        for q in match.get("u", {}):
            by_q[int(q)].append([match[k][q] for k in ("a", "b", "u")])
    if not by_q:
        return dict(pairs=n, questions=0)
    rates = np.array([np.mean(rows, axis=0) for rows in by_q.values()])
    ix = np.random.default_rng(42).integers(0, len(rates), size=(10000, len(rates)))
    delta = rates[:, 1] - rates[:, 2]
    return dict(
        pairs=n,
        questions=len(by_q),
        a_b_u=rates.mean(0).tolist(),
        b_minus_u=float(delta.mean()),
        interval=np.quantile(delta[ix].mean(1), [0.025, 0.975]).tolist(),
    )


def classify(models):
    """Can a local boundary learned from other questions distinguish matched actions?

    Pool actual errors and matched style actions across students. Keep the same
    question, even in other students, out of the neighbor set for both actions.
    """
    samples = []
    for key, model in models.items():
        rows = [dict(zip(FIELDS, row, strict=True)) for row in model["points"]]
        for x, y in controls(rows, "error"):
            if x["u"] is not None:
                samples.append((key, x["q"], x, y))

    def involved(key, q):
        return {q, models[key]["refs"][str(q)][1]}

    blocked = {q: set.union(*(involved(k, t) for k, t, *_ in samples if t == q)) for _, q, *_ in samples}
    out = {}
    for features in ("p", "a", "b", "au", "ab"):
        scores = defaultdict(list)
        for key, q, x, y in samples:
            train = [
                r
                for k, qid, *pair in samples
                if not involved(k, qid).intersection(blocked[q])
                for r in pair
            ]
            if len(train) < 5:
                continue
            vectors = np.array([[r[f] for f in features] for r in train])
            for label, action in enumerate((x, y)):
                d = np.sum((vectors - np.array([action[f] for f in features])) ** 2, axis=1)
                cut = np.partition(d, 4)[4]
                votes = (d < cut) + (d == cut) * ((5 - (d < cut).sum()) / (d == cut).sum())
                correct = votes[label::2].sum()
                scores[(q, key)].append(1.0 if correct > 2.5 else 0.5 if correct == 2.5 else 0.0)
        qmean = defaultdict(list)
        for (q, _), values in scores.items():
            qmean[q].append(float(np.mean(values)))
        out[features] = {str(q): float(np.mean(v)) for q, v in qmean.items()}
    metrics = {f: float(np.mean(list(d.values()))) for f, d in out.items() if d}
    for f in ("a", "au"):
        delta = np.array([v - out[f][q] for q, v in out["ab"].items()])
        if len(delta):
            idx = np.random.default_rng(42).integers(0, len(delta), size=(10000, len(delta)))
            metrics["ab_minus_" + f] = dict(
                diff=float(delta.mean()), interval=np.quantile(delta[idx].mean(1), [0.025, 0.975]).tolist()
            )
    return metrics


def fusion(models):
    """Post-hoc check of the existing V7.7 formula at the same 44 matched pairs."""
    grouped = defaultdict(lambda: defaultdict(list))
    changes = Counter()
    for key, m in models.items():
        rows = [dict(zip(FIELDS, r, strict=True)) for r in m["points"]]
        for error, style in controls(rows, "error"):
            both = [style, error]
            if error["u"] is None:
                continue
            for r in both:
                changes[r["label"]] += int(r["fmt"])
            scores = methods(*(np.array([r[f] for r in both]) for f in ("a", "b", "u", "fmt")))
            grouped[error["q"]][key].append(
                {
                    arm: [float(s > e) + 0.5 * (s == e), max(-s, 0.0), max(-e, 0.0)]
                    for arm, (s, e) in scores.items()
                }
            )
    by_arm = {}
    for arm in ("a", "text", "wa", "shuffled", "all_spans", "all_spans_shuffled"):
        values = []
        for group in grouped.values():
            values.append(
                np.mean([np.mean([r[arm] for r in pairs], axis=0) for pairs in group.values()], axis=0)
            )
        by_arm[arm] = np.mean(values, axis=0).tolist()
    return dict(mask_hits=dict(changes), rank_stylepenalty_errorpenalty=by_arm)


def plot(models, stats, aggregate):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    navy, muted = "#122D45", "#435F78"
    plt.rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 11,
            "text.color": navy,
            "axes.labelcolor": muted,
            "axes.edgecolor": "#A0B0C2",
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    design = {
        "style": ("排版与衔接", "o", "#3274BA", 17, 0.23),
        "valid": ("局部正确", "^", "#008366", 33, 0.65),
        "error": ("中间错误", "x", "#C43020", 68, 0.98),
        "repair": ("有效自纠", "D", "#8037AF", 75, 1.0),
    }
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.9))
    fig.subplots_adjust(left=0.070, right=0.975, bottom=0.136, top=0.809, wspace=0.168, hspace=0.61)
    fig.text(0.032, 0.943, "V7.7    真实错答中的排版与推理", size=22, weight="bold")
    fig.text(
        0.033,
        0.901,
        r"原始权重   /   32 题 × 每题 4 次   /   外部教师 Qwen3.5-35B-A3B   /   只画正常结束的错答，分数来自实际采样动作",
        size=11.5,
        color=muted,
    )
    handles = [
        Line2D([], [], ls="", marker=marker, ms=8, color=color, mew=1.7, label=label)
        for label, marker, color, _, _ in design.values()
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.981),
        columnspacing=1.2,
        handletextpad=0.25,
        fontsize=11.5,
    )
    panels = {k: [dict(zip(FIELDS, p, strict=True)) for p in m["points"]] for k, m in models.items()}
    largest = max(
        abs(r[f]) for rr in panels.values() for r in rr if r["label"] in design for f in ("a", "b")
    )
    limit = max(30, largest * 1.16)
    ticks = [x for x in [-100, -30, -10, -3, -1, -0.3, 0, 0.3, 1, 3, 10, 30, 100] if abs(x) <= limit]
    names = ["Granite-4.1-3B", "DeepSeek-R1-Distill-Qwen-1.5B", "Olmo-3-7B-Instruct", "Qwen3-4B"]
    for ax, k, name, letter in zip(axes.ravel(), ORDER, names, "ABCD", strict=True):
        group = stats[k]["groups"]
        ax.text(0, 1.18, f"{letter}    {name}", fontsize=14, weight="bold", transform=ax.transAxes)
        counts = "    ".join(f"{name} {group[label]['n']}" for label, (name, *_) in design.items())
        ax.text(
            0,
            1.062,
            f"{models[k]['wrong']} 条正常错答     /     " + counts,
            size=10.5,
            color=muted,
            transform=ax.transAxes,
        )
        ax.set_xscale("asinh", linear_width=0.22)
        ax.set_yscale("asinh", linear_width=0.22)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xticks=ticks, yticks=ticks)
        ax.set_xticklabels([str(t) for t in ticks], fontsize=9)
        ax.set_yticklabels([str(t) for t in ticks], fontsize=9)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(color="#E0E8EE", lw=0.55)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#8CA5B9", lw=1)
        ax.axvline(0, color="#8CA5B9", lw=1)
        ax.set_xlabel(r"外部教师  $a$  (nat)", labelpad=4)
        ax.set_ylabel(r"条件自教师  $b$  (nat)")
        for j, (label, (_, marker, color, size, alpha)) in enumerate(design.items()):
            pts = [r for r in panels[k] if r["label"] == label]
            ax.scatter(
                [r["a"] for r in pts],
                [r["b"] for r in pts],
                marker=marker,
                s=size,
                color=color,
                alpha=alpha,
                linewidth=1.9 if label == "error" else 0,
                zorder=3 + j,
            )
    fig.add_artist(Line2D([0.035, 0.976], [0.076, 0.076], transform=fig.transFigure, color="#D1DAE4"))
    fig.text(
        0.035,
        0.047,
        "四图共用刻度，双曲反正弦变换放大零点附近，标签仍为原始分数。负值表示相对原学生降低该动作的概率。每点一个对齐跨度，重复点未抖动。",
        size=10.6,
        color=muted,
    )
    n = sum(s["groups"]["error"]["n"] for s in stats.values())
    match = aggregate["error"]
    fig.text(
        0.035,
        0.019,
        f"{n} 个中间错误中，{match['pairs']} 个可与同题、置信度和位置相近的风格动作配对，覆盖 {match['questions']} 题。最终答案和未改对的自纠尝试另计。",
        size=10.6,
        color=navy,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"{STEM}.{ext}", dpi=200, metadata={"CreationDate": None} if ext == "pdf" else None
        )
    plt.close(fig)
    # Show every eligible pair, so easy near-zero wins and strong reversals remain visible.
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.2))
    fig.subplots_adjust(left=0.079, right=0.973, top=0.788, bottom=0.143, hspace=0.68, wspace=0.19)
    fig.text(0.035, 0.943, "同一道题中，教师更反对数学错误还是排版？", size=20, weight="bold")
    fig.text(
        0.036,
        0.886,
        "每根竖线代表一组配对    /    原学生概率差 ≤ 0.05    /    相对位置差 ≤ 0.25    /    同一学生、同一道题，优先同一条回答",
        color=muted,
    )
    style = [
        ("a", "外部教师 a", "s", "#167269"),
        ("b", "同题自教师 b", "o", "#C73526"),
        ("u", "错配自教师 u", "D", "#778AA6"),
    ]
    handles = [
        Line2D([], [], ls="", marker=mark, ms=8, color=color, label=label)
        for _, label, mark, color in style
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.975, 0.984),
        columnspacing=1.2,
        handletextpad=0.25,
    )
    pairs = {
        key: sorted(
            controls(rows, "error"), key=lambda pair: (pair[0]["q"], pair[0]["row"], pair[0]["pos"])
        )
        for key, rows in panels.items()
    }
    high = max(
        20,
        max(
            abs(y[f] - x[f])
            for vv in pairs.values()
            for x, y in vv
            for f in ("a", "b", "u")
            if x[f] is not None
        )
        * 1.15,
    )
    ticks = [t for t in (-100, -30, -10, -3, -1, -0.2, 0, 0.2, 1, 3, 10, 30, 100) if abs(t) <= high]
    for ax, k, name in zip(axes.ravel(), ORDER, names, strict=True):
        vv = pairs[k]
        m = stats[k]["matched"]["error"]
        ax.text(
            0,
            1.17,
            f"{name}     {len(vv)} 对  /  {m['questions']} 题",
            transform=ax.transAxes,
            weight="bold",
            size=13.5,
        )
        rates = "       ".join(
            f"{label}  {np.mean(list(m[f].values())):.1%}" for f, label, _, _ in style if m.get(f)
        )
        ax.text(
            0, 1.05, "按题平均，差值为正的比例     " + rates, transform=ax.transAxes, color=muted, size=10.1
        )
        ax.set_yscale("asinh", linear_width=0.18)
        ax.set(
            xlim=(-0.65, max(0.65, len(vv) - 0.35)), ylim=(-high, high), yticks=ticks, xticks=range(len(vv))
        )
        ax.set_yticklabels([str(t) for t in ticks], fontsize=9)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([str(x["q"]) for x, y in vv], fontsize=9)
        ax.set_xlabel("训练题序号（从 0 开始，重复表示多组配对）")
        ax.set_ylabel("风格分数 − 错误分数  (nat)")
        ax.grid(axis="y", lw=0.5, color="#DFE6EC")
        ax.axhline(0, lw=1.1, color=muted)
        for i, (x, y) in enumerate(vv):
            ax.axvline(i, color="#D3DCE5", lw=0.9, zorder=1)
            for j, (f, _, mark, color) in enumerate(style):
                if x[f] is not None:
                    ax.scatter(
                        i + (j - 1) * 0.14,
                        y[f] - x[f],
                        marker=mark,
                        color=color,
                        s=42,
                        edgecolors="white",
                        lw=0.6,
                        zorder=3,
                    )
    fig.text(
        0.036,
        0.051,
        "零线上方表示错误动作的分数更低，下方表示风格动作的分数更低。分差接近零时即使排序正确，实际作用也可能很小。平分计半，纵轴放大零点附近。",
        color=muted,
    )
    a, b, u = match["a_b_u"]
    low, high = match["interval"]
    fig.text(
        0.036,
        0.018,
        f"按题汇总    外部教师 {a:.1%}     同题自教师 {b:.1%}     错配自教师 {u:.1%}        /        同题减错配  {(b - u) * 100:+.1f} 个百分点，按题重抽 95% 区间 [{100 * low:.1f}, {100 * high:.1f}]。",
        color=navy,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"{STEM}_matched.{ext}",
            dpi=200,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-json", action="store_true")
    parser.add_argument("--keys", nargs="+", choices=ORDER, default=ORDER)
    args = parser.parse_args()
    path = OUT / f"{STEM}.json"
    models = read(path)["models"] if args.from_json else {k: collect(k) for k in args.keys}
    stats = {k: summarize(m) for k, m in models.items()}
    for k, s in stats.items():
        print(k, s["groups"]["error"], s["matched"]["error"])
    if args.keys != ORDER:
        return
    aggregate = {test: pool(stats, test) for test in stats["qwen"]["matched"]}
    accuracy = classify(models)
    audit = dict(
        fields=FIELDS,
        stats=stats,
        models=models,
        aggregate=aggregate,
        accuracy=accuracy,
        fusion=fusion(models),
    )
    print(aggregate, accuracy, audit["fusion"])
    if args.from_json:
        assert json.loads(json.dumps(audit)) == read(path)
    else:
        path.write_text(json.dumps(audit, allow_nan=False) + "\n")
    plot(models, stats, aggregate)


if __name__ == "__main__":
    main()

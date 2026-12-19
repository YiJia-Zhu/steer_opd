"""Can frozen teacher scores distinguish equivalent layouts from math decisions?

Run with .venv-opd/bin/python scripts/analysis/v77_separation.py. With --from-json
all diagnostics and plots use only the anonymous, checked-in numerical points.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import re

import numpy as np

from v77_fusion import CACHE, OUT, frozen_rows, read

STEM = "fig_v77_score_separation"
K = 25
FEATURES = {"a": [0], "b": [1], "au": [0, 2], "ab": [0, 1], "student": [3]}
LABELS = ("style", "correct", "wrong")


def points(original, teacher, same, shuffled):
    """Keep both actions in the archive's order, subtracting the same log p_S."""
    s = np.asarray(original)
    x = np.stack([teacher, same, shuffled, original], axis=-1).astype(float)
    if x.shape != s.shape + (4,) or not np.isfinite(x).all() or (x > 0).any():
        raise ValueError("Expected finite log probabilities for each action")
    x[..., :3] -= s[..., None]
    return x


def arithmetic(expr):
    """Independently verify the integer labels, including products and signed sums."""
    expr = expr.replace(r"\cdot", "*").replace(r"\times", "*").replace(" ", "")
    if not re.fullmatch(r"\d+(?:[-+*]\d+)*", expr):
        raise ValueError(expr)
    total = 0
    for term in re.findall(r"[-+]?\d+(?:\*\d+)*", expr):
        product = 1
        for x in term.split("*"):
            product *= int(x)
        total += product
    return total


def blocks(records):
    """Group each question with its control and identical arithmetic expressions."""
    ids = {r["id"]: i for i, r in enumerate(records)}
    groups = np.arange(len(records))
    exprs = {}
    for i, r in enumerate(records):
        for j in (ids[r["control"]], exprs.setdefault(r["expr"], i)):
            groups[groups == groups[j]] = groups[i]
    return np.unique(groups, return_inverse=True)[1]


def extract():
    folder = CACHE / "v76_checks"
    cases, scores = read(folder / "cases.json"), read(folder / "scores.json")
    assert scores["sha"] == cases["binding"] == sha256((folder / "tasks.pt").read_bytes()).hexdigest()
    probes = []
    records = []
    for r, z in zip(cases["records"], scores["scores"], strict=True):
        if r["kind"] != "contrast":
            continue
        assert int(r["answer"]) == arithmetic(r["expr"]) != int(r["wrong"])
        assert all(left != right for left, right in r["tokens"])
        if r["fmt"] == "inline":
            assert len(probes) == 2 * len(records)
            records.append(r)
        else:
            assert r["fmt"] == "display" and len(probes) == 2 * len(records) - 1
            assert all(r[k] == records[-1][k] for k in ("id", "expr", "answer", "wrong", "control"))
        probes.append(points(z["original"], r["teacher"], z["same"], z["shuffled"]))
    ids = {r["id"] for r in records}
    assert len(ids) == len(records) == 220 and len(probes) == 440
    assert {r["control"] for r in records} == ids and all(r["control"] != r["id"] for r in records)
    forks = read(CACHE / "v76_solution/fork_scores.json")
    assert len(forks) == len({r["id"] for r in forks}) == 27
    assert not ids.intersection(r["id"] for r in forks)
    real = [points(r["original"], r["t"], r["same"], r["shuffled"]) for r in forks]
    # Reuse the natural heading identified in §12.3, irrespective of scores and F.
    heading, questions = [], set()
    prefix = "**Step 1 – ".encode()
    for row in frozen_rows("granite"):
        if not row["raw"].startswith(prefix):
            continue
        questions.add(row["q"])
        pair = []
        for token in (b"**", " –".encode()):
            start = prefix.index(token)
            (i,) = np.flatnonzero((row["lo"] == start) & (row["hi"] == start + len(token)))
            pair.append([float(row[name][i]) for name in ("a", "b", "u", "lp")])
        heading.append(pair)
    assert not ids.intersection(questions) and len(questions) == 17 and len(heading) == 55
    return dict(
        binding=cases["binding"],
        columns=["a", "b", "u", "log_p_student"],
        order=[
            "inline then display",
            "alternative layout, student layout, valid digit, invalid digit",
        ],
        controlled=np.array(probes).reshape(220, 2, 4, 4).tolist(),
        block=blocks(records).tolist(),
        fork_index=[r["index"] for r in forks],
        fork_reference=[r["source"] for r in forks],
        fork_both_digits=[all(t.isdigit() for t in r["first"]) for r in forks],
        forks=np.array(real).tolist(),
        granite_heading=heading,
        granite_questions=len(questions),
    )


def fold_ids(block):
    sizes = np.bincount(block)
    loads = np.zeros(5, int)
    assigned = np.empty(len(sizes), int)
    for i in np.argsort(-sizes, kind="stable"):
        fold = loads.argmin()
        assigned[i] = fold
        loads[fold] += sizes[i]
    return assigned[block]


def neighbors(train, y, test, k):
    """Euclidean neighbors in raw nats. Split the last vote over exact ties."""
    d = np.sum((test[:, None, :] - train[None, :, :]) ** 2, axis=-1)
    cut = np.partition(d, k - 1, axis=1)[:, k - 1, None]
    inside, edge = d < cut, d == cut
    fraction = (k - inside.sum(1)) / edge.sum(1)
    votes = (inside + edge * fraction[:, None]) @ np.eye(3)[y]
    # Equal priors for each task, including the one-sided layout check.
    counts = np.bincount(y, minlength=3)
    binary = (votes[:, 0] / counts[0] < votes[:, 1:].sum(1) / counts[1:].sum()).astype(int)
    three = (votes / counts).argmax(1)
    return np.column_stack((binary, three))


def classify(x, extra, fold, k, student_only=False):
    """Each held-out question contributes both layouts and every selected action."""
    cols = [1, 2, 3] if student_only else [0, 1, 2, 3]
    x = x[:, :, cols, :]
    shape = x.shape[:-1]
    labels = np.broadcast_to(np.array([0, 0, 1, 2])[cols], shape)
    pred = np.empty((*shape, 2), dtype=int)
    for j in np.unique(fold):
        hold = fold == j
        pred[hold] = neighbors(
            x[~hold].reshape(-1, x.shape[-1]),
            labels[~hold].ravel(),
            x[hold].reshape(-1, x.shape[-1]),
            k,
        ).reshape(-1, *shape[1:], 2)
    transferred = neighbors(x.reshape(-1, x.shape[-1]), labels.ravel(), extra, k)
    return pred, transferred


def per_question(pred):
    # Macro recall per question. All questions have the same class counts.
    style, math = pred[:, :, :-2], pred[:, :, -2:]
    binary = ((style[..., 0] == 0).mean((1, 2)) + (math[..., 0] == 1).mean((1, 2))) / 2
    three = ((style[..., 1] == 0).mean((1, 2)) + (math[..., 1] == [1, 2]).sum(2).mean(1)) / 3
    return np.column_stack((binary, three))


def summary(pred, transfer, data):
    confusion = []
    for col, y, size in [(0, [0, 0, 1, 1], 2), (1, [0, 0, 1, 2], 3)]:
        ix = size * np.asarray(y[-pred.shape[2] :]) + pred[..., col]
        confusion.append(np.bincount(ix.ravel(), minlength=size**2).reshape(size, size).tolist())
    n = len(data["fork_index"])
    forks = transfer[: 2 * n].reshape(n, 2, 2)
    heading = transfer[2 * n :].reshape(-1, 2, 2)
    return dict(
        macro_pct=(100 * per_question(pred).mean(0)).tolist(),
        confusion=confusion,
        forks_predicted_math=forks[..., 0].sum(0).tolist(),
        wrong_as_math=np.asarray(data["fork_index"])[forks[:, 1, 0] == 1].tolist(),
        digit_forks_predicted_math=forks[data["fork_both_digits"], :, 0].sum(0).tolist(),
        forks_correct_class=(forks[..., 1] == [1, 2]).sum(0).tolist(),
        heading_predicted_style=(heading[..., 0] == 0).sum(0).tolist(),
    )


def compare(hit, block):
    """Paired percentile intervals, resampling whole blocks of fixed OOF results."""
    n = np.bincount(block)
    ix = np.random.default_rng(42).integers(0, len(n), size=(10000, len(n)))
    denom = n[ix].sum(1)
    result = {}
    for key in ("a", "au"):
        delta = 100 * (hit["ab"] - hit[key])
        ci = []
        for d in delta.T:
            samples = np.bincount(block, weights=d)[ix].sum(1) / denom
            ci.append(np.quantile(samples, [0.025, 0.975]).tolist())
        result["ab_minus_" + key] = dict(pp=delta.mean(0).tolist(), ci95=ci)
    return result


def describe(x):
    a, b, _, s = x.reshape(-1, 4).T
    return dict(
        n=len(a),
        a_negative=int((a < 0).sum()),
        both_negative=int(((a < 0) & (b < 0)).sum()),
        near_origin=int(((abs(a) <= 0.1) & (abs(b) <= 0.1)).sum()),
        strong_a_negative=int((a < -1).sum()),
        strong_both_negative=int(((a < -1) & (b < -1)).sum()),
        strong_a_weak_b=int(((a < -1) & (abs(b) < 0.1)).sum()),
        median_a=float(np.median(a)),
        median_b=float(np.median(b)),
        median_student_p=float(np.median(np.exp(s))),
    )


def analyze(data):
    x, block, real, heading = (
        np.asarray(data[k]) for k in ("controlled", "block", "forks", "granite_heading")
    )
    fold = fold_ids(block)
    extra = np.concatenate((real, heading)).reshape(-1, 4)
    result = dict(
        k=K,
        blocks=len(set(block)),
        fold_sizes=np.bincount(fold).tolist(),
        metrics=["style vs math", "style vs correct vs wrong"],
        classes=list(LABELS),
        groups={
            "layout": describe(x[:, :, :2]),
            "student_layout": describe(x[:, :, 1]),
            "digit_correct": describe(x[:, :, 2]),
            "digit_wrong": describe(x[:, :, 3]),
            "fork_correct": describe(real[:, 0]),
            "fork_wrong": describe(real[:, 1]),
            "granite_heading": describe(heading),
        },
    )
    for name, k, student_only in [
        ("main", K, False),
        ("student_layout_only", K, True),
        ("k11", 11, False),
        ("k51", 51, False),
    ]:
        hits, methods = {}, {}
        for key, features in FEATURES.items():
            pred, transfer = classify(x[..., features], extra[:, features], fold, k, student_only)
            hits[key] = per_question(pred)
            methods[key] = summary(pred, transfer, data)
        result[name] = dict(methods=methods, **compare(hits, block))
    return result


def plot(data, stats):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    navy, muted = "#112E47", "#405D77"
    blue, green, red, indigo = "#2B70B4", "#008261", "#CB432D", "#57409C"
    plt.rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 11,
            "text.color": navy,
            "axes.labelcolor": muted,
            "axes.edgecolor": "#95A7B6",
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.2))
    fig.subplots_adjust(left=0.075, right=0.973, top=0.797, bottom=0.129, wspace=0.18, hspace=0.63)
    fig.text(
        0.037,
        0.944,
        r"V7.7    仅凭 $a$ 和 $b$ 能区分排版与推理吗？",
        size=21,
        weight="bold",
    )
    fig.text(
        0.038,
        0.901,
        "冻结评分    /    外部教师 Qwen3.5-35B-A3B    /    每点为一个候选动作，坐标均为线性刻度",
        color=muted,
    )
    symbols = [
        ("o", blue, "等价排版"),
        ("^", green, "正确分支首动作"),
        ("x", red, "错误分支首动作"),
    ]
    handles = [Line2D([], [], ls="", marker=m, color=c, ms=8, mew=1.6, label=t) for m, c, t in symbols]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.982, 0.982),
        ncol=3,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.0,
        fontsize=11.5,
    )

    def setup(ax, title, caption, xlim, ylim, xticks, yticks):
        ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks)
        ax.text(0, 1.18, title, transform=ax.transAxes, size=14.2, weight="bold")
        ax.text(0, 1.055, caption, transform=ax.transAxes, size=10.5, color=muted)
        ax.set_xlabel(r"外部教师  $a$  (nat)", labelpad=4)
        ax.set_ylabel(r"条件自教师  $b$  (nat)", labelpad=4)
        ax.set_axisbelow(True)
        ax.grid(lw=0.6, color="#DFE7EE")
        ax.axhline(0, lw=0.9, color="#8298AE", zorder=1)
        if xlim[0] < 0 < xlim[1]:
            ax.axvline(0, lw=0.9, color="#8298AE", zorder=1)

    def scatter(ax, x, label, alpha, size):
        m, color, _ = symbols[label]
        a, b = x.reshape(-1, 4)[:, :2].T
        ax.scatter(
            a,
            b,
            marker=m,
            color=color,
            s=size,
            alpha=alpha,
            linewidths=1.3 if label == 2 else 0,
            zorder=2 + label,
        )

    def callout(ax, xy, xytext, msg, color):
        ax.annotate(
            msg,
            xy,
            xytext,
            size=10,
            color=color,
            weight="bold",
            zorder=6,
            arrowprops=dict(arrowstyle="->", lw=1.05, color=color),
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.9),
        )

    x = np.asarray(data["controlled"])
    real = np.asarray(data["forks"])
    h = np.asarray(data["granite_heading"])
    g = stats["groups"]
    ax, zoom, actual, granite = axes.ravel()
    setup(
        ax,
        "A   Qwen3-4B   ·   220 题构造对照",
        "880 个排版动作与 440 对正误数字。错误数字和排版在右侧大量重叠。",
        (-10, 24),
        (-11.5, 17),
        np.arange(-10, 24, 5),
        np.arange(-10, 17, 5),
    )
    tiny = np.array([-0.1, -0.05, 0, 0.05, 0.1])
    counts = [g[name]["near_origin"] for name in ("layout", "digit_correct", "digit_wrong")]
    setup(
        zoom,
        "B   放大图 A 原点附近",
        f"两路分数都在 ±0.1 nat 内的动作有 {counts[0]} 个排版、{counts[1]} 个正确数字、{counts[2]} 个错误数字。",
        (-0.1, 0.1),
        (-0.1, 0.1),
        tiny,
        tiny,
    )
    for panel in (ax, zoom):
        scatter(panel, x[:, :, :2], 0, 0.36, 22)
        scatter(panel, x[:, :, 2], 1, 0.62, 31)
        scatter(panel, x[:, :, 3], 2, 0.60, 25)
    callout(ax, (0, 0), (-9, 7.3), "原点附近见图 B", navy)
    setup(
        actual,
        "C   Qwen3-4B   ·   27 个真实数学分叉",
        "每个分叉取修正和原错两个首动作。淡蓝点复用图 A 的 440 个学生排版动作。",
        (-11, 15),
        (-22, 9),
        [-10, -5, 0, 5, 10, 15],
        [-20, -15, -10, -5, 0, 5],
    )
    scatter(actual, x[:, :, 1], 0, 0.30, 23)
    scatter(actual, real[:, 0], 1, 0.90, 57)
    scatter(actual, real[:, 1], 2, 0.94, 53)
    for index, xytext in ((109, (-10.5, 5.2)), (13, (1.8, -18.6))):
        xy = real[data["fork_index"].index(index), 1, :2]
        b = "≈ 0" if abs(xy[1]) < 0.005 else f"≈ {xy[1]:.2f}"
        callout(actual, xy, xytext, f"第 {index} 题  b {b}", red)
    setup(
        granite,
        "D   原始 Granite   ·   真实标题中的两种排版动作",
        f"{data['granite_questions']} 题的 {len(h)} 条回答以 “**Step 1 – ” 开头。两路分数同时低于 −1 的有 "
        f"{g['granite_heading']['strong_both_negative']} 个动作。",
        (-24, -5),
        (-6.5, 2.2),
        [-24, -20, -16, -12, -8, -5],
        [-6, -4, -2, 0, 2],
    )
    granite.scatter(
        *h[:, 0, :2].T,
        marker="o",
        color=blue,
        s=34,
        alpha=0.70,
        lw=0,
        label="标题开头的 **",
    )
    granite.scatter(
        *h[:, 1, :2].T,
        marker="D",
        color=indigo,
        s=29,
        alpha=0.68,
        lw=0,
        label="编号后的短横线 –",
    )
    granite.legend(loc="lower right", frameon=False, fontsize=10.5)
    methods = stats["main"]["methods"]
    a, au, ab = (methods[k]["macro_pct"][0] for k in ("a", "au", "ab"))
    detected = methods["ab"]["forks_predicted_math"][1]
    fig.add_artist(Line2D([0.04, 0.973], [0.062, 0.062], transform=fig.transFigure, color="#D0DBE5"))
    fig.text(
        0.04,
        0.025,
        f"图 A 按题分组五折验证，排版与算术二分类平衡准确率    单看 a  {a:.2f}%     加入错配参考  {au:.2f}%     加入同题参考  {ab:.2f}%"
        f"      /      后者迁移到图 C，只把 {detected}/27 个原错首动作识别为数学。",
        color=navy,
        size=11,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"{STEM}.{ext}",
            dpi=200,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-json", action="store_true")
    args = parser.parse_args()
    path = OUT / f"{STEM}.json"
    data = read(path)["points"] if args.from_json else extract()
    stats = analyze(data)
    if args.from_json:
        assert stats == read(path)["stats"]
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(stats=stats, points=data), allow_nan=False) + "\n")
    plot(data, stats)
    print(path)


if __name__ == "__main__":
    main()

"""Plot the locked two-update comparison produced by v77_report.py gate."""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).parent / "figures/motivation_DAPO/fig_v77_gate"
STUDENTS = {"qwen": "Qwen", "deepseek": "DeepSeek", "granite": "Granite", "olmo": "Olmo"}
ARMS = {"initial": "原始", "vanilla": "vanilla", "grpo": "GRPO", "gate": "梯度检验"}
INK, MUTED = "#132943", "#4b6379"
COLORS = {"initial": "#1268b0", "vanilla": "#bd510b"}


def for_archive(report):
    """Keep scores, source digests and decisions. Leave hardware and job IDs in the local audit."""
    for panel in report["results"].values():
        for arm, row in panel.items():
            run = row.pop("provenance", None)
            if arm == "gate":
                row["updates"] = [{k: u[k] for k in ("step", "gate", "coverage")} for u in run["updates"]]
    return report


def plot(report):
    assert report["candidate"] == "gate" and set(report["results"]) == set(STUDENTS)
    plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
                         "font.size": 11, "pdf.fonttype": 42, "text.color": INK})
    fig = plt.figure(figsize=(13.5, 6.25), facecolor="white")
    ax = fig.add_axes([.486, .198, .262, .55])
    ax.set_ylim(-.5, 3.5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    fig.text(.035, .913, "V7.7    跨家族蒸馏的两步快测", size=20, weight="bold")
    fig.text(.035, .847, "MATH-500 ×1 和 AIME 2025 avg@4 各占一半，表中为等权准确率（%）", color=MUTED)
    fig.legend(handles=[Line2D([], [], marker=m, color=COLORS[a], lw=2, label=label)
                        for a, m, label in [("initial", "o", "相对原始模型"), ("vanilla", "s", "相对 vanilla OPD")]],
               loc="center right", bbox_to_anchor=(.973, .914), frameon=False, ncol=2)
    columns = [.17, .24, .31, .395]
    for x, label in zip(columns, ARMS.values(), strict=True):
        fig.text(x, .774, label, ha="center", weight="bold")
    fig.text(.035, .774, "学生", weight="bold")
    fig.text(.643, .774, "梯度检验相对两项对照的增益（pp）", ha="center", weight="bold")
    fig.text(.899, .774, "错答监督来源", ha="center", weight="bold")
    intervals = []
    for i, (key, name) in enumerate(STUDENTS.items()):
        panel = report["results"][key]
        scores = [panel[a]["stats"]["correct_suite"]["numerator"] for a in ARMS]
        y = .198 + (3.5-i)*.55/4
        fig.add_artist(Line2D([.035, .966], [y+.55/8]*2, color="#d5dfe6", lw=.8))
        fig.text(.035, y, name, va="center", weight="bold")
        for x, a, n in zip(columns, ARMS, scores, strict=True):
            fig.text(x, y, f"{n/60:.2f}", va="center", ha="center",
                     weight="bold" if a == "gate" else "normal", size=12)
        for ref, offset, marker in [("initial", .166, "o"), ("vanilla", -.166, "s")]:
            stats = panel["gate"]["comparisons"][ref]["correct"]
            d = stats["delta_pp"]
            lo, hi = stats["ci"]
            assert math.isclose(d, (scores[-1]-scores[list(ARMS).index(ref)])/60, abs_tol=1e-9)
            intervals.extend([lo, hi])
            c = COLORS[ref]
            ax.hlines(3-i+offset, lo, hi, color=c, lw=2)
            ax.scatter(d, 3-i+offset, s=49, marker=marker, facecolor=c, edgecolor="white", zorder=3)
            fig.text(.783, y+offset*.55/4, f"{d:+.2f}", color=c, va="center", ha="center", size=10)
        source = ["蒸馏" if r["gate"]["accepted"] else "组内" for r in panel["gate"]["updates"]]
        assert len(source) == 2
        fig.text(.899, y, "  →  ".join(source), va="center", ha="center")
    ax.set_xlim(min(-1, min(intervals))-.6, max(1, max(intervals))+.6)
    ax.tick_params(axis="x", labelsize=10, length=0, pad=6, colors=MUTED)
    ax.axvline(0, lw=1.2, color=MUTED, ls="--", zorder=0)
    ax.grid(axis="x", color="#e2eaf0", zorder=0)
    ax.set_axisbelow(True)
    fig.text(.035, .093, "横线为按题配对重抽的 95% 区间。每题的 4 个 AIME 样本一同重抽，区间不含重复训练的波动。", color=MUTED)
    fig.text(.035, .042, "由左到右为第一、二步错答监督。蒸馏使用外部与自读分数之差，组内使用负奖励。正答始终使用教师加权的组内奖励。", color=MUTED)
    for ext in (".png", ".pdf"):
        fig.savefig(OUT.with_suffix(ext), dpi=200, metadata={"CreationDate": None} if ext == ".pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, help="Export an audited comparison, or redraw the archived figure")
    args = parser.parse_args()
    path = OUT.with_suffix(".json")
    data = json.loads((args.report or path).read_text())
    if args.report:
        data = for_archive(data)
    plot(data)
    if args.report:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

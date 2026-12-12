"""Reproduce the short report's plot from the public aggregate tables."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

dest = Path(__file__).resolve().parents[3] / "docs/sphvmf"


def table(name):
    with (dest / name).open() as stream:
        return list(csv.DictReader(stream))


ink, muted, blue, orange, teal = "#162f44", "#526b7c", "#286495", "#ad5a20", "#02776e"
plt.rcParams.update(
    {
        "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
        "font.size": 11,
        "text.color": ink,
        "axes.unicode_minus": False,
    }
)
g = {x["arm"]: x for x in table("gate.csv") if x["band"] == "1-100000"}
rows = {
    (r["kind"], r["group"]): r
    for r in table("estimates.csv")
    if r["role"] == "student" and r["metric"] == "full" and r["arm"] == "orig"
}
fig = plt.figure(figsize=(12, 5.25))
fig.text(
    0.034, 0.887, "投影大幅减少了旋转，单步纠错增益未见提高", fontsize=20, weight="bold"
)
fig.text(
    0.035,
    0.81,
    "从原版第 16 步分支，共用 128 条训练轨迹，统一重置 AdamW。右图仅比较完整正误候选的分差。",
    color=muted,
)
fig.text(0.035, 0.695, "01    投影后保留了多少？", fontsize=13, weight="bold")
fig.text(0.492, 0.695, "02    投影版减原版的学生分差增量", fontsize=13, weight="bold")
left = fig.add_axes([0.14, 0.215, 0.26, 0.405])
right = fig.add_axes([0.65, 0.215, 0.30, 0.405])
for ax in (left, right):
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="both", length=0, colors=muted, pad=8, labelsize=10)
    ax.grid(axis="x", color="#e4e9ed")
    ax.set_ylim(-0.55, 3.55)
left.set_xlim(0, 100)
left.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
left.set_yticks([3, 2, 1, 0], ["差向量长度", "开启率", "平均转角", "留出改分"])
for y, key in zip([3, 2, 1, 0], ["norm", "active", "deg", "abs_shift"]):
    pct = 100 * float(g["project"][key]) / float(g["orig"][key])
    left.barh(y, 100, height=0.36, color="#eef2f5")
    left.barh(y, pct, height=0.36, color=teal)
    left.text(pct + 2.2, y, f"{pct:.2f}%", va="center", color=teal, weight="bold")
right.set_xlim(-0.0075, 0.0045)
right.set_xticks([-0.006, -0.003, 0, 0.003])
right.xaxis.set_major_formatter(
    FuncFormatter(lambda x, p: "0" if x == 0 else f"{x:+.3f}")
)
right.axvline(0, color=muted, lw=1)
labels = []
for y, (kind, group) in zip(
    [3, 2, 1, 0],
    [
        ("direct", "Tpos_Sneg"),
        ("integer", "Tpos_Sneg"),
        ("direct", "all"),
        ("integer", "all"),
    ],
):
    r = rows[kind, group]
    tag = "DAPO" if kind == "direct" else "合成算术"
    scope = "纠错" if group == "Tpos_Sneg" else "全体"
    labels.append(f"{tag} {scope}  ({r['n']})")
    x, lo, hi = [float(r["project_minus_arm" + k]) for k in ("", "_lo", "_hi")]
    color = blue if kind == "direct" else orange
    right.plot([lo, hi], [y, y], color=color, lw=2.25, solid_capstyle="round")
    right.scatter(x, y, color=color, zorder=4, s=54, edgecolor="white", linewidth=0.8)
right.set_yticks([3, 2, 1, 0], labels)
fig.text(
    0.035,
    0.064,
    "左图以原版各项为 100%。纠错组限定裸教师选对、更新前学生选错。横线为按题配对 bootstrap 的 95% 区间，单位 nat。",
    fontsize=10,
    color=muted,
)
fig.savefig(dest / "validation.png", dpi=170, facecolor="white")

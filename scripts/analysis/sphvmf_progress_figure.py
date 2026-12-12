"""Geometry and held-out directional cosines for the sphVMF research note."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

dest = Path(__file__).resolve().parents[2] / "docs/sphvmf"
with (dest / "progress.csv").open() as f:
    data = {(r["pool"], r["run"]): r for r in csv.DictReader(f)}
ink, muted, blue, orange, green = "#162f44", "#526b7c", "#286495", "#ad5a20", "#02776e"
plt.rcParams.update(
    {
        "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
        "font.size": 11,
        "text.color": ink,
        "axes.unicode_minus": False,
    }
)
fig = plt.figure(figsize=(12.8, 5.6))
fig.text(0.032, 0.9, "历史位移能解释多少后续移动？", fontsize=20, weight="bold")
fig.text(
    0.033,
    0.828,
    "左图示意教师表示空间内的方向分解。右图用原版 sphVMF 已有轨迹回看，未训练投影版。",
    color=muted,
)
fig.text(0.035, 0.72, "01    只对剩余差距定义引导轴", fontsize=13, weight="bold")
fig.text(0.467, 0.72, "02    与后续 8 步位移的余弦", fontsize=13, weight="bold")
ax = fig.add_axes([0.035, 0.19, 0.39, 0.47])
ax.set_xlim(-1.48, 2.4)
ax.set_ylim(-0.98, 1.48)
ax.set_aspect("equal")
ax.axis("off")


def arrow(start, end, col):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>", color=col, lw=2.3, mutation_scale=15, shrinkA=0, shrinkB=0
        ),
    )


ax.plot([0, 1.7, 1.7], [1.08, 1.08, 0], ls="--", color="#94a7b5")
ax.plot([0, 1.7], [0, 0], ls="--", color="#94a7b5")
ax.plot([0.14, 0.14, 0], [0, 0.14, 0.14], color=muted, lw=1)
arrow((-1.15, 0), (0, 0), ink)
arrow((0, 0), (1.7, 1.08), blue)
arrow((0, 0), (0, 1.08), green)
arrow((0, 0), (0, -0.78), orange)
ax.scatter([-1.15, 0, 1.7], [0, 0, 1.08], s=32, color=ink, zorder=5)
ax.text(-1.15, -0.22, "初始学生", ha="center")
ax.text(0.14, -0.22, "当前学生")
ax.text(1.7, 1.23, "教师正答", ha="center")
ax.text(-0.7, 0.14, "历史位移 p", ha="center")
ax.text(1.13, 0.31, "当前差距 g", color=blue)
ax.text(-0.1, 0.75, "残差 r", color=green, ha="right")
ax.text(0.12, -0.75, "引导轴 −r", color=orange, weight="bold")
ax = fig.add_axes([0.562, 0.220, 0.41, 0.365])
ax.set_xlim(0, 1)
ax.set_ylim(-0.6, 3.55)
ax.set_yticks(
    [3, 2, 1, 0], ["前 512   8→16", "前 512  16→24", "全文   8→16", "全文  16→24"]
)
ax.tick_params(length=0, labelcolor=muted, pad=6)
ax.spines[:].set_visible(False)
ax.grid(axis="x", lw=0.6, color="#dee7eb")
items = [
    ("gap", "原差距", blue),
    ("null", "等长随机对照期望", muted),
    ("residual", "投影残差", green),
]
for y, key in zip(
    range(3, -1, -1),
    [("prefix", "s8"), ("prefix", "s16"), ("full", "s8"), ("full", "s16")],
):
    ax.hlines(y, 0, 1, color="#e2e8eb", zorder=1)
    for metric, _, col in items:
        x = float(data[key][metric + "_future_median"])
        ax.scatter(
            x, y, color=col, s=66, zorder=3, marker="D" if metric == "null" else "o"
        )
        ax.text(x, y + 0.155, f"{x:.3f}", ha="center", color=col, fontsize=9)
for x, (metric, name, col) in zip([0.473, 0.585, 0.785], items):
    fig.text(
        x,
        0.637,
        ("◆" if metric == "null" else "●") + "  " + name,
        color=col,
        fontsize=10,
    )
fig.text(
    0.033,
    0.056,
    "固定 62 题。各次用互不重叠的三组题估计历史位移、当前差距与后续位移，图中为 1,000 次分组的中位数。",
    color=muted,
    fontsize=10,
)
fig.savefig(dest / "progress.png", dpi=175)

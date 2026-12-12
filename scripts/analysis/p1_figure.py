"""Plot diagnostics from primary scores only. No inference."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from p1_summary import OUT, BANDS


def main():
    result = json.loads((OUT / "summary.json").read_text())
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 11,
            "text.color": "#142a40",
            "axes.labelcolor": "#233e58",
            "xtick.color": "#35536b",
            "ytick.color": "#35536b",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#bccdd6",
            "axes.unicode_minus": False,
        }
    )
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.13]}
    )
    fig.subplots_adjust(left=0.085, right=0.975, wspace=0.39, bottom=0.23, top=0.74)
    fig.text(
        0.05,
        0.93,
        "SphVMF  |  门控主要集中在开头，原始答案偏好几乎不变",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.05,
        0.86,
        "Step 24 学生   /   DAPO 留出集 128 题 × 4 次采样   /   冻结教师 L35，α = 0.20",
        fontsize=11,
        color="#466277",
    )
    for a in [ax, bx]:
        a.set_axisbelow(True)
        a.grid(axis="x", color="#e2eaf0")
    teal = "#007e80"
    blue = "#365b89"
    ax.set_title("A    各段门控开启比例", loc="left", weight="bold", pad=12)
    for i, (label, color, key) in enumerate(
        [
            ("可用的全部题目", blue, "grids"),
            ("同一组长回答（62 题）", teal, "matched_grids"),
        ]
    ):
        x = [100 * result[key][b]["active"] for b in BANDS]
        y = np.array([2, 1, 0]) - 0.27 * i
        ax.barh(y, x, height=0.205, color=color, label=label)
        for k, v in enumerate(x):
            ax.text(v + 0.68, y[k], f"{v:.2f}%", fontsize=10, va="center", color=color)
    ax.set_yticks([1.865, 0.865, -0.135], ["1–512", "513–2048", "2049+"])
    ax.set_xlim(0, 45)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("开启比例（%），按题等权")
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.025))
    bx.set_title("B    真实候选答案的得分差", loc="left", weight="bold", pad=12)
    bx.axvline(0, color="#718396", lw=1)
    for i, (key, label, color) in enumerate(
        [("vanilla_margin", "原教师", blue), ("sph_margin", "SphVMF", teal)]
    ):
        values = [result["natural"][k][key] for k in ("correct", "error")]
        y = np.array([1, 0]) - 0.25 * i
        bx.barh(y, values, height=0.195, color=color, label=label)
        for k, v in enumerate(values):
            bx.text(
                v - np.sign(v) * 0.5,
                y[k],
                f"{v:+.2f}",
                ha="right" if v > 0 else "left",
                va="center",
                color="white",
                fontsize=10,
            )
    bx.set_yticks([0.875, -0.125], ["原回答正确", "原回答错误"])
    bx.set_xlabel("正确答案与错误答案的对数概率差（nat）")
    bx.tick_params(axis="y", length=0)
    bx.set_xlim(-16, 16)
    bx.legend(frameon=False, fontsize=9, loc="lower right")
    fig.text(
        0.05,
        0.039,
        "左图按第一个采样种子每 64 个位置估算一次门控。右图对 28 道题的两种上下文分别评分，正值表示更偏好正确答案。",
        fontsize=10,
        color="#466277",
    )
    fig.savefig(OUT / "findings.png", dpi=155)
    fig.savefig(OUT / "findings.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

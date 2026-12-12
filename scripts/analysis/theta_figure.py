"""Angle curves for the logged endpoints. Curves are analytical, not rollout counts."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from theta_summary import geometry, OUT


def main():
    data = json.loads((OUT / "summary.json").read_text())
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 11,
            "text.color": "#172f45",
            "axes.labelcolor": "#284862",
            "xtick.color": "#3c556a",
            "ytick.color": "#3c556a",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#bdd0da",
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.1), sharey=True)
    fig.subplots_adjust(left=0.078, right=0.978, wspace=0.12, top=0.73, bottom=0.23)
    fig.text(
        0.045,
        0.91,
        "SphVMF  |  单个 token 能转过师生等距面吗？",
        weight="bold",
        size=18,
    )
    fig.text(
        0.045,
        0.837,
        "正式日志的两个原型夹角   /   α = 0.20，κ = 30   /   曲线高于灰色虚线时，旋转后更接近学生原型",
        size=11,
        color="#435f72",
    )
    x = np.linspace(0, 12, 401)
    for ax, r in zip(axs, [data["training"][0], data["training"][-1]], strict=True):
        theta = r["theta"]
        g = geometry(np.radians(theta), -np.sin(np.radians(x)))
        y = np.degrees(g["axis"])
        ax.fill_between(x, x, y, where=y > x, color="#fce4d4", alpha=0.78)
        ax.set_title(
            f"Step {r['step']}     θ = {theta:.3f}°",
            loc="left",
            fontsize=13,
            weight="bold",
        )
        ax.grid(axis="y", color="#e4eaee")
        ax.plot(x, y, color="#bc5126", lw=2.6, label="原版 Axis")
        ax.plot(x, x, color="#8293a1", lw=1.6, ls="--", label="恰好转到等距面")
        ax.plot(
            x,
            np.degrees(g["scale"]),
            color="#3869ac",
            lw=1.6,
            ls="--",
            label="按 θ / 90° 缩放",
        )
        ax.plot(
            x, np.degrees(g["exact"]), color="#00847c", lw=2.1, label="精确按 θ 旋转"
        )
        ax.set(xlim=(0, 12), ylim=(0, 16), xlabel="旋转前距等距面的角度 x（度）")
        ax.set_yticks(range(0, 17, 4))
        for key, color in [("old", "#b2441b"), ("exact", "#006d66")]:
            v = r["at_teacher_" + key]
            ax.scatter(theta / 2, v, c=color, zorder=5, s=36, edgecolor="white")
            ax.annotate(
                f"{v:.2f}°",
                (theta / 2, v),
                xytext=(-42, 6 if key == "old" else 9),
                textcoords="offset points",
                color=color,
                weight="bold",
            )
    axs[0].set_ylabel("单次转角（度）")
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        frameon=False,
    )
    fig.text(
        0.5,
        0.02,
        "圆点表示隐藏方向恰等于教师原型的理论例子。横轴不代表训练步数或出现频率。",
        ha="center",
        color="#466277",
        size=10,
    )
    fig.savefig(OUT / "angles.png", dpi=160)
    fig.savefig(OUT / "angles.pdf")


if __name__ == "__main__":
    main()

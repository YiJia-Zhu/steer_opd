"""Plot matched trajectories and paired differences on fixed axes."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(summary, out):
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "font.size": 11,
            "text.color": "#152b40",
            "axes.labelcolor": "#244057",
            "xtick.color": "#35536b",
            "ytick.color": "#35536b",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#bccdd6",
            "axes.unicode_minus": False,
        }
    )
    fig, axs = plt.subplots(
        2, 2, figsize=(12, 7.6), gridspec_kw={"width_ratios": [1.13, 1]}
    )
    fig.subplots_adjust(
        left=0.105, right=0.953, top=0.80, bottom=0.16, wspace=0.30, hspace=0.5
    )
    fig.text(0.046, 0.925, "错误轨迹在初始师生方向上的移动", fontsize=20, weight="bold")
    fig.text(
        0.046,
        0.865,
        "冻结教师 L35    /    0 = 教师正确原型    /    1 = 初始学生正确原型    /    0.5 = 与两者等距",
        color="#466276",
    )
    steps = [0, 8, 16, 24]
    for i, (pool, label) in enumerate(
        [("prefix", "前 512 个 token"), ("full", "完整回答")]
    ):
        a, b = axs[i]
        fixed = summary[pool]["paired"]["all_steps"]["points"]
        a.axhline(0.5, ls=":", color="#758da4", lw=1.3)
        for key, color, method in [
            ("v", "#bf5625", "Vanilla OPD"),
            ("s", "#087990", "sphVMF"),
        ]:
            y = [fixed["base"]["position"][0]] + [
                fixed[f"{key}{j}"]["position"][0] for j in steps[1:]
            ]
            a.plot(steps, y, "o-", lw=2.4, ms=7, label=method, color=color)
        a.set_title(
            f"{label}   |   错误均值的投影", loc="left", fontsize=12, weight="bold"
        )
        a.set_xticks(steps)
        a.set_xlim(-1, 25)
        a.set_ylim(min(-0.04, a.get_ylim()[0]), max(1.05, a.get_ylim()[1]))
        a.set_xlabel("训练步数")
        a.grid(axis="y", alpha=0.18)
        a.set_ylabel("投影坐标")
        if i == 0:
            a.legend(frameon=False, ncol=2, fontsize=10, loc="lower left")
        b.set_title(
            "同题投影差   |   sphVMF 减 Vanilla", loc="left", fontsize=12, weight="bold"
        )
        b.axvline(0, color="#758da4", ls=":", lw=1.3)
        labels = []
        for j, step in enumerate(steps[1:]):
            result = summary[pool]["paired"][f"from_base_{step}"]
            x, lo, hi = result["s_minus_v"]["position"]
            b.plot([lo, hi], [j, j], color="#425e76", lw=2)
            b.scatter([x], [j], color="#087990", s=48, zorder=3)
            labels.append(f"{step} 步  ({result['n']} 题)")
        b.set_yticks(range(3), labels)
        b.set_ylim(2.55, -0.55)
        b.tick_params(axis="y", length=0)
        b.grid(axis="x", alpha=0.18)
        b.set_xlabel("← 更偏教师                   更偏初始学生 →")
    bound = max(abs(v) for a in axs[:, 1] for v in a.get_xlim())
    for b in axs[:, 1]:
        b.set_xlim(-bound, bound)
    n = summary["prefix"]["paired"]["all_steps"]["n"]
    fig.text(
        0.046,
        0.045,
        f"左图固定全程出现错答的 {n} 题。右图按各步与起点共同错题配对，横线为 95% 区间。两图均限教师答对的题。",
        fontsize=10,
        color="#466276",
    )
    for ext in ("png", "pdf"):
        fig.savefig(out / f"centroids.{ext}", dpi=175)
    plt.close(fig)

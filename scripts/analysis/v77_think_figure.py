"""Redraw the Qwen answer-format checks from the per-suite CSV, without model files."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).parent / "figures/motivation_DAPO"
INK, MUTED, TEAL, RUST = "#152f48", "#50667b", "#007c77", "#ad4d13"
GROUPS = [
    ("原始", [("initial", "关闭 thinking"), ("thinking_on", "开启 thinking")]),
    ("V7.6", [("old_vanilla", "vanilla OPD"), ("old_g2", "G2  ·  正答 P，错答 a"),
              ("old_v76null", "错配参考"), ("old_v76g", "V7.6g  ·  同题参考")]),
    ("V7.7", [("vanilla", "vanilla OPD"), ("grpo", "完整 GRPO"), ("med_sum", "Med"),
              ("pcgrad", "旧投影（未触发）"), ("gate", "旧门控（两步均接收）")]),
    ("新消融", [("positive_sum", "仅正答 P"), ("attract_sum", "正答 P，错答 +b"),
              ("repel_sum", "正答 P，错答 −b"), ("bare_sum", "仅错答 −b")])
]


def plot(source, target):
    with source.open() as f:
        table = {(r["arm"], r["suite"]): r for r in csv.DictReader(f)}
    plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
                         "font.size": 11, "text.color": INK})
    fig = plt.figure(figsize=(13.5, 9), facecolor="white")
    fig.text(.032, .942, "Qwen3-4B    两步准确率与思考格式", size=20, weight="bold")
    fig.text(.032, .898, "MATH-500 与 AIME 2025 各占一半。除原始开启组外，提示末尾均已填入空思考块。", color=MUTED)
    headers = [(.361, "等权准确率（%）"), (.517, "严格分"), (.615, "AIME 长度中位数"),
               (.741, "正常结束"), (.832, "原生收尾"), (.924, "首位闭标签")]
    for x, title in headers:
        fig.text(x, .838, title, ha="center", weight="bold")
    fig.text(.032, .838, "组别", weight="bold")
    fig.text(.105, .838, "训练或模板", weight="bold")
    y = .796
    for label, arms in GROUPS:
        fig.add_artist(Line2D([.032, .965], [y+.021]*2, color="#c7d5df"))
        fig.text(.032, y, label, va="center", weight="bold", color=MUTED)
        for name, title in arms:
            m, a = table[name, "MATH"], table[name, "AIME"]
            assert (int(m["n"]), int(a["n"])) == (500, 120)
            score, strict = [(6*int(m[k])+25*int(a[k]))/60 for k in ("correct", "strict")]
            start, end = .285, .285 + .158*score/100
            fig.add_artist(Line2D([start, .443], [y]*2, lw=7, color="#eff3f6", solid_capstyle="butt"))
            fig.add_artist(Line2D([start, end], [y]*2, lw=7, color="#2e678b", solid_capstyle="butt"))
            fig.text(.105, y, title, va="center")
            fig.text(.476, y, f"{score:.2f}", va="center", ha="right", weight="bold")
            fig.text(.517, y, f"{strict:.2f}", va="center", ha="center")
            fig.text(.615, y, f'{float(a["median_length"]):,.1f}'.removesuffix(".0"), va="center", ha="center")
            for x, field, color in [(.741, "stops", INK), (.832, "heading_box_close", TEAL),
                                    (.924, "first_close", RUST)]:
                value = int(m[field]) + int(a[field])
                fig.text(x, y, str(value), va="center", ha="center", color=color if value else "#8093a4",
                         weight="bold" if value and field != "stops" else "normal")
            y -= .0415
        y -= .007
    fig.text(.032, .106, "严格分要求正常结束且最后一个答案框正确。右三列为 620 条中的条数，AIME 长度按生成 token 计。", color=MUTED)
    fig.text(.032, .069, "原生收尾指依次出现 **Final Answer**、完整答案框、</think>。首位闭标签指第一个生成的 token 就是 </think>。", color=MUTED)
    fig.text(.032, .032, "P 只奖励正常正答。b 衡量读参考后原动作的对数概率变化。旧门控与旧投影都使用了差分。不同批次和设备存在数值波动。", color=MUTED)
    fig.savefig(target, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot(OUT / "v77_think.csv", OUT / "fig_v77_think.png")

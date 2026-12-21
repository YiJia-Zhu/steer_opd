"""Generate a publication-style schematic diagram for V6.1 (Sample-Routed Spherical CS-OPD)."""

from pathlib import Path
import math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent project palette
C_INK = "#172f45"
C_SUB = "#466074"
C_TEACHER = "#bc5126"
C_TEACHER_LIGHT = "#fdf0e8"
C_STUDENT = "#00847c"
C_STUDENT_LIGHT = "#e6f5f3"
C_BLUE = "#2f64a8"
C_BLUE_LIGHT = "#ebf2fb"
C_PURPLE = "#6b4ca8"
C_PURPLE_LIGHT = "#f2eefb"
C_GRAY = "#6e8190"
C_GRAY_LIGHT = "#f2f5f7"
C_BORDER = "#c4d3de"
C_BG_BOX = "#f8fbfd"
C_RED_SOFT = "#b93d3d"
C_RED_LIGHT = "#fceeee"


def box(ax, x, y, w, h, fc=C_BG_BOX, ec=C_BORDER, lw=1.4, radius=12, zorder=3, ls="-"):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, size=12, color=C_INK, ha="left", va="center", bold=False, zorder=10, linespacing=1.28):
    return ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        ha=ha,
        va=va,
        weight="bold" if bold else "normal",
        zorder=zorder,
        linespacing=linespacing,
    )


def arrow(ax, p1, p2, color=C_SUB, lw=1.7, ls="-", rad=0.0, scale=13, zorder=6):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_left_pipeline(ax):
    txt(ax, 34, 128, "(a)  V6.1 单步训练与 SRPO 样本分流框架", 15.5, C_INK, bold=True)

    # Step 1: Rollout
    box(ax, 58, 154, 742, 74, fc=C_STUDENT_LIGHT, ec=C_STUDENT, lw=1.6)
    txt(ax, 76, 178, "1. 学生批内采样（裸学生 Qwen3-4B）", 13.0, C_STUDENT, bold=True)
    txt(
        ax,
        76,
        207,
        r"每批 32 题 $\times$ 4 条 = 128 条轨迹   ·   训练生成上限缩至 8,192 tok（评测保持 16,384）   ·   记录 $\log \pi_{S,\mathrm{old}}$",
        10.5,
        C_SUB,
    )

    arrow(ax, (429, 228), (429, 256), C_SUB, lw=1.8)

    # Step 2: 4-way grading
    box(ax, 58, 256, 742, 68, fc=C_BG_BOX, ec=C_BLUE, lw=1.5)
    txt(ax, 76, 278, "2. CPU 四态判分 + 1–512 周期长循环检测", 13.0, C_BLUE, bold=True)
    txt(
        ax,
        76,
        305,
        r"按正常 EOS / 复读检测 / $\backslash\mathrm{boxed}\{\}$ 校验拆分为三主类并赋二值奖励 $r \in \{0,1\}$；同题兼具 $S^+, S^-$ 组成配对集 $\mathcal{M}_k$",
        10.2,
        C_SUB,
    )

    # Branching arrows from Step 2 to three lanes:
    # Lane order: Left = S+, Middle = invalid, Right = S- (zero crossing!)
    cx_sp, cx_inv, cx_sm = 174, 429, 684
    ax.plot([429, 429], [324, 344], color=C_SUB, lw=1.6, zorder=5)
    ax.plot([cx_sp, cx_sm], [344, 344], color=C_SUB, lw=1.6, zorder=5)
    arrow(ax, (cx_sp, 344), (cx_sp, 368), C_STUDENT, lw=1.8)
    arrow(ax, (cx_inv, 344), (cx_inv, 368), C_GRAY, lw=1.8)
    arrow(ax, (cx_sm, 344), (cx_sm, 368), C_TEACHER, lw=1.8)

    # Lane 1 (Left): S+
    box(ax, 58, 368, 232, 86, fc=C_STUDENT_LIGHT, ec=C_STUDENT, lw=1.5)
    txt(ax, cx_sp, 390, r"$S^+$ 正常正答   $(r = 1)$", 12.2, C_STUDENT, ha="center", bold=True)
    txt(ax, cx_sp, 426, "正常 EOS + 无重复\n答案框验证正确", 10.2, C_SUB, ha="center")

    # Lane 2 (Middle): invalid
    box(ax, 313, 368, 232, 86, fc=C_GRAY_LIGHT, ec=C_GRAY, lw=1.4, ls="--")
    txt(ax, cx_inv, 390, r"$\mathrm{invalid}$ 未判分   $(r = 0)$", 12.2, C_GRAY, ha="center", bold=True)
    txt(ax, cx_inv, 426, "1–512 周期复读 / 8K 触顶\n或无答案框（严禁估方向）", 10.0, C_SUB, ha="center")

    # Lane 3 (Right): S-
    box(ax, 568, 368, 232, 86, fc=C_TEACHER_LIGHT, ec=C_TEACHER, lw=1.5)
    txt(ax, cx_sm, 390, r"$S^-$ 正常错答   $(r = 0)$", 12.2, C_TEACHER, ha="center", bold=True)
    txt(ax, cx_sm, 426, "正常 EOS + 无重复\n答案框验证错误", 10.2, C_SUB, ha="center")

    # Downward arrows from row 2 to row 3
    arrow(ax, (cx_sp, 454), (cx_sp, 514), C_STUDENT, lw=1.8)
    arrow(ax, (cx_inv, 454), (cx_inv, 514), C_GRAY, lw=1.6, ls="--")
    arrow(ax, (cx_sm, 454), (cx_sm, 514), C_TEACHER, lw=1.8)

    # Clean non-crossing corridor arrow from invalid (middle) -> S+ GRPO (left)
    ax.plot([cx_inv - 62, cx_inv - 62], [454, 484], color=C_GRAY, ls=":", lw=1.5, zorder=6)
    ax.plot([cx_inv - 62, cx_sp + 56], [484, 484], color=C_GRAY, ls=":", lw=1.5, zorder=6)
    arrow(ax, (cx_sp + 56, 484), (cx_sp + 56, 514), C_GRAY, lw=1.5, ls=":", scale=11)
    box(ax, 214, 469, 174, 28, fc="#ffffff", ec=C_BORDER, lw=0.95, radius=6, zorder=7)
    txt(
        ax,
        301,
        483,
        r"$r=0$ 参与 $\bar{r}_q$，抬高 $S^+$",
        9.0,
        C_GRAY,
        ha="center",
        bold=True,
        zorder=8,
    )

    # Row 3a (Left): Dr.GRPO
    box(ax, 58, 514, 232, 134, fc="#f2fbfa", ec=C_STUDENT, lw=1.6)
    txt(ax, cx_sp, 536, "3a. Dr.GRPO 正优势强化", 11.8, C_STUDENT, ha="center", bold=True)
    txt(ax, cx_sp, 571, r"$A_{i,t} = \lambda_{\mathrm{grpo}}\,(1 - \bar{r}_q)$", 12.0, C_INK, ha="center")
    txt(
        ax,
        cx_sp,
        615,
        "• 不追教师风格，零跨家族冲突\n• 强化正常收尾与正确路径\n• 全对题 (r̄ = 1) 自动归零",
        9.3,
        C_SUB,
        ha="center",
    )

    # Row 3b (Middle): invalid masked
    box(ax, 313, 514, 232, 134, fc=C_RED_LIGHT, ec=C_RED_SOFT, lw=1.4, ls="--")
    txt(ax, cx_inv, 536, "3b. 隔离屏蔽（默认不更新）", 11.8, C_RED_SOFT, ha="center", bold=True)
    txt(ax, cx_inv, 571, r"$\mathrm{Mask} = 0\;\;(\mathrm{DAPO\ Filtering})$", 10.6, C_RED_SOFT, ha="center")
    txt(
        ax,
        cx_inv,
        615,
        "• 绝不喂复读后缀进梯度\n• 避免误罚 8K 未写完推理\n• 可选开关：干净前缀低权回收",
        9.3,
        C_SUB,
        ha="center",
    )

    # Row 3c (Right): Steered OPD
    box(ax, 568, 514, 232, 134, fc="#fff7f2", ec=C_TEACHER, lw=1.6)
    txt(ax, cx_sm, 536, "3c. 球面引导教师 OPD", 11.8, C_TEACHER, ha="center", bold=True)
    txt(
        ax,
        cx_sm,
        571,
        r"$A_b = \overline{\log\pi_{T'}}_b - \overline{\log\pi_{S,\mathrm{old}}}_b$",
        11.2,
        C_INK,
        ha="center",
    )
    txt(
        ax,
        cx_sm,
        615,
        "• 仅对 S- 开启教师 L35 旋转\n• 右图 (b) 原论文 proto-SLERP\n• 队列不足/过旧回退原教师",
        9.3,
        C_SUB,
        ha="center",
    )

    # Merge into Step 4: Robust Loss & Update (clean non-crossing!)
    arrow(ax, (cx_sp, 648), (cx_sp, 704), C_STUDENT, lw=1.8)
    arrow(ax, (cx_sm, 648), (cx_sm, 704), C_TEACHER, lw=1.8)
    txt(ax, cx_inv, 676, r"$\times$ 不进入有效位置集 $\mathcal{V}$", 10.0, C_RED_SOFT, ha="center", bold=True)

    box(ax, 58, 704, 742, 114, fc=C_BLUE_LIGHT, ec=C_BLUE, lw=1.7)
    txt(ax, 76, 728, "4. 稳健归一化损失与学生更新（消除稀疏批梯度爆炸）", 13.0, C_BLUE, bold=True)
    txt(
        ax,
        76,
        764,
        r"$\mathcal{L}_{\mathrm{V6.1}} = -\frac{1}{\max(|\mathcal{V}_{S^+}\cup\mathcal{V}_{S^-}|,\; N_{\mathrm{ref}})} \sum_{t \in \mathcal{V}} \mathrm{stopgrad}\!\left(A_{i(t),t}^{\mathrm{V6.1}}\right)\log\pi_\theta(y_t\mid x,y_{<t})$",
        11.8,
        C_INK,
    )
    txt(
        ax,
        76,
        798,
        r"分母下限 $N_{\mathrm{ref}}=40{,}000$（杜绝单条错答绑架梯度）  ·  无 $S^-$ 仅 $S^+$/invalid 时照常走 GRPO 锚定  ·  仅 $|\mathcal{V}|=0$ 跳过更新",
        9.6,
        C_SUB,
    )

    # Loop-back dashed line on far left
    ax.plot([58, 28, 28, 48], [761, 761, 191, 191], color=C_BLUE, ls="--", lw=1.5, zorder=5)
    arrow(ax, (42, 191), (57, 191), C_BLUE, lw=1.5, scale=11)
    ax.text(
        17,
        476,
        "下一训练步（裸学生策略持续更新）",
        fontsize=10.2,
        color=C_BLUE,
        rotation=90,
        ha="center",
        va="center",
        weight="bold",
    )

    # Direct clean connector between Panel (a) right edge (S- OPD) and Panel (b)
    arrow(ax, (800, 566), (866, 434), C_TEACHER, lw=1.9, ls="-", rad=0.14, scale=13, zorder=8)
    arrow(ax, (866, 456), (800, 588), C_TEACHER, lw=1.5, ls="--", rad=-0.12, scale=11, zorder=8)
    box(ax, 804, 486, 62, 46, fc="#ffffff", ec=C_TEACHER, lw=1.0, radius=7, zorder=9)
    txt(ax, 835, 509, "L35 旋转\n重打分", 8.5, C_TEACHER, ha="center", bold=True, zorder=10)

    # Clean connector from Step 2 (M_k paired questions) straight right to Panel (b) Ring Buffer
    arrow(ax, (800, 286), (866, 206), C_PURPLE, lw=1.6, ls="-", rad=-0.10, scale=12, zorder=8)
    box(ax, 804, 224, 62, 34, fc="#ffffff", ec=C_PURPLE, lw=1.0, radius=6, zorder=9)
    txt(ax, 835, 241, r"配对 $\mathcal{M}_k$", 8.5, C_PURPLE, ha="center", bold=True, zorder=10)


def draw_right_sphere(ax):
    # Vertical separator
    ax.plot([835, 835], [118, 842], color=C_BORDER, lw=1.1, zorder=1)

    txt(
        ax,
        866,
        128,
        "(b)  同题滑动队列与原论文 Spherical Steering（冻结教师 L35）",
        15.0,
        C_INK,
        bold=True,
    )

    # Top bar: Ring Buffer + 1D-LDA
    box(ax, 866, 152, 774, 82, fc=C_PURPLE_LIGHT, ec=C_PURPLE, lw=1.4)
    txt(ax, 882, 175, "同题配对 FIFO 滑动队列（容量 W = 32 题） + 1D-LDA 集中度估计", 12.0, C_PURPLE, bold=True)
    txt(
        ax,
        882,
        208,
        r"零注入读取 $\mathcal{M}_k$ 的 $S^+/S^-$ 全文 L35  $\rightarrow$  聚合单位原型 $u_+, u_-$  &  估算 $\kappa_{\mathrm{LDA}} = \Delta\mu_m / \sigma_{\mathrm{pool}}^2$"
        + "\n"
        + r"无配对时复用队列并按 $s_{\mathrm{conf}} = \frac{N_{\mathrm{buf}}}{N_{\mathrm{buf}}+M_0}\,\gamma^{t_{\mathrm{stale}}}$ 衰减；$N_{\mathrm{buf}}<4$ 或 $t_{\mathrm{stale}}>8$ 回退原教师",
        9.4,
        C_SUB,
    )

    # Sphere schematic box (left of Panel b)
    box(ax, 866, 248, 434, 304, fc="#fcfefe", ec=C_BORDER, lw=1.2, radius=10)
    txt(ax, 1083, 267, r"教师 L35 单位超球面：远离 $u_+$、拉近 $u_-$", 11.4, C_INK, ha="center", bold=True)

    # Hypersphere arc centered at O=(1083, 492), R=160
    ox, oy, R = 1083.0, 490.0, 160.0
    ang_deg = np.linspace(26, 154, 240)
    ang = np.radians(ang_deg)
    ax.plot(ox + R * np.cos(ang), oy - R * np.sin(ang), color=C_INK, lw=2.0, zorder=4)

    # Equidistant line m=0 at 90 deg
    ax.plot([ox, ox], [oy, oy - R - 20], color=C_GRAY, ls="--", lw=1.3, zorder=4)
    txt(ax, ox - 8, oy - R - 24, r"$m = 0$ 等距面", 9.0, C_GRAY, ha="right", bold=True)

    # Shaded wedges
    t_left = np.radians(np.linspace(90, 150, 80))
    ax.fill(
        np.concatenate([[ox], ox + R * np.cos(t_left), [ox]]),
        np.concatenate([[oy], oy - R * np.sin(t_left), [oy]]),
        color=C_TEACHER_LIGHT,
        alpha=0.45,
        zorder=2,
    )
    t_right = np.radians(np.linspace(30, 90, 80))
    ax.fill(
        np.concatenate([[ox], ox + R * np.cos(t_right), [ox]]),
        np.concatenate([[oy], oy - R * np.sin(t_right), [oy]]),
        color=C_STUDENT_LIGHT,
        alpha=0.45,
        zorder=2,
    )

    ax.scatter([ox], [oy], color=C_INK, s=24, zorder=8)
    txt(ax, ox, oy + 12, r"$O$", 10.0, C_INK, ha="center", bold=True)

    def pt(deg, s=1.0):
        r = math.radians(deg)
        return (ox + R * s * math.cos(r), oy - R * s * math.sin(r))

    p_uminus = pt(130)
    p_uplus = pt(48)
    p_h = pt(63)
    p_hprime = pt(79)

    arrow(ax, (ox, oy), p_uminus, C_TEACHER, lw=2.2, scale=12, zorder=6)
    arrow(ax, (ox, oy), p_uplus, C_STUDENT, lw=2.2, scale=12, zorder=6)
    arrow(ax, (ox, oy), p_h, C_BLUE, lw=2.0, scale=11, zorder=7)
    arrow(ax, (ox, oy), p_hprime, C_PURPLE, lw=2.2, scale=11, zorder=7)

    ax.scatter(*p_uminus, color=C_TEACHER, s=38, zorder=9)
    ax.scatter(*p_uplus, color=C_STUDENT, s=38, zorder=9)
    ax.scatter(*p_h, color=C_BLUE, s=38, zorder=9)
    ax.scatter(*p_hprime, color=C_PURPLE, s=42, zorder=9)

    # Highlight SLERP arc from 63° to 79°
    arc_rot = np.radians(np.linspace(63, 79, 40))
    ax.plot(ox + R * np.cos(arc_rot), oy - R * np.sin(arc_rot), color=C_PURPLE, lw=4.2, zorder=8)
    arrow(ax, pt(62, 1.09), pt(80, 1.09), C_PURPLE, lw=1.7, rad=0.14, scale=10, zorder=9)

    # Well-separated labels inside box (zero clipping, zero overlap!)
    txt(ax, p_uminus[0] - 8, p_uminus[1] - 18, r"$u_- = u_{S^-,T}$" + "\n(目标原型·拉近)", 9.2, C_TEACHER, ha="right", bold=True)
    txt(ax, p_uplus[0] + 10, p_uplus[1] - 2, r"$u_+ = u_{S^+,T}$" + "\n(对抗原型·远离)", 9.2, C_STUDENT, ha="left", bold=True)
    txt(ax, pt(61, 1.18)[0] + 8, pt(61, 1.18)[1] - 2, r"$\hat{h}$ (输入)", 9.2, C_BLUE, ha="left", bold=True)
    txt(ax, pt(79, 1.18)[0] + 4, pt(79, 1.18)[1] - 6, r"$\hat{h}'$ (SLERP)", 9.2, C_PURPLE, ha="left", bold=True)

    # Zone descriptions positioned cleanly away from arrows
    txt(ax, ox - 92, oy - 48, r"$S^-$ 侧 ($\Delta \leq 0$)" + "\n死区不动\n防过度推向错答", 8.8, C_TEACHER, ha="center", bold=True)
    txt(ax, ox + 108, oy - 44, r"$S^+$ 侧 ($\Delta > 0$)" + "\n触发 proto-SLERP\n" + r"朝 $u_-$ 旋转 $t\cdot\psi$", 8.8, C_STUDENT, ha="center", bold=True)

    # Formula bar at bottom of sphere box
    box(ax, 878, 508, 410, 34, fc="#ffffff", ec=C_PURPLE, lw=1.0, radius=7, zorder=8)
    txt(
        ax,
        1083,
        525,
        r"$t = \alpha\, s_{\mathrm{conf}}\, \Delta,\quad \hat{h}' = \mathrm{SLERP}(\hat{h},\, u_-,\, t),\quad \|h'\|_2 = \|h\|_2$",
        9.6,
        C_INK,
        ha="center",
        zorder=9,
    )

    # Right summary card of Panel (b)
    box(ax, 1314, 248, 326, 304, fc=C_BG_BOX, ec=C_BORDER, lw=1.2, radius=10)
    txt(ax, 1330, 270, "原论文公式与关键性质", 11.6, C_INK, bold=True)

    items = [
        (
            "1. vMF 置信度门控",
            r"$\Delta = p_+ - p_- = \tanh(\frac{1}{2}\kappa_{\mathrm{LDA}}\,\hat{h}^\top(u_+-u_-))$" + "\n仅当 Δ > β (=0) 时触发，单侧防过推",
            C_BLUE,
        ),
        (
            "2. 朝目标原型测地线旋转",
            r"基准角 $\psi = \angle(\hat{h}, u_-)$（响应级 ~17°，" + "\ntoken 级更大），无需额外角度重缩放",
            C_PURPLE,
        ),
        (
            "3. 严格保范数",
            r"$\|h'\|_2 = \|h\|_2$，不破坏 RMSNorm 尺度；" + "\n消除旧版 V6 加法 66.4% 扰动爆炸",
            C_TEACHER,
        ),
        (
            "4. 滑动队列平滑兜底",
            "W = 24–32 时方向余弦 0.82–0.95；\n单批无配对时不突停，平滑衰减/回退",
            C_STUDENT,
        ),
    ]
    for idx, (head, desc, col) in enumerate(items):
        yy = 294 + idx * 63
        box(ax, 1326, yy, 302, 55, fc="#ffffff", ec=col, lw=1.0, radius=7, zorder=4)
        txt(ax, 1336, yy + 15, head, 9.7, col, bold=True, zorder=5)
        txt(ax, 1336, yy + 39, desc, 8.4, C_SUB, zorder=5, linespacing=1.22)


def draw_bottom_right_charts(fig, ax):
    # Clean header well above the two subplots
    txt(ax, 866, 582, "(c)  离线实测佐证：1D-LDA 门控曲线与滑动队列稳定性", 14.2, C_INK, bold=True)

    # Subplot coordinates: bottom=0.082, height=0.205 -> top=0.287 -> y_px = 880*(1-0.287) = 627 (45px gap below header!)
    ax1 = fig.add_axes([0.546, 0.082, 0.194, 0.205])
    m = np.linspace(-0.008, 0.012, 300)
    d_base = np.maximum(0.0, np.tanh(0.5 * 185.75 * m))
    d_sft = np.maximum(0.0, np.tanh(0.5 * 263.67 * m))
    ax1.axvspan(-8, 0.0, color=C_TEACHER_LIGHT, alpha=0.55)
    ax1.axvspan(0.0, 12, color=C_STUDENT_LIGHT, alpha=0.45)
    ax1.axvline(0.0, color=C_GRAY, ls="--", lw=1.1)
    ax1.plot(m * 1000, d_sft, color=C_PURPLE, lw=2.2, label=r"sft54 ($\kappa$=264)")
    ax1.plot(m * 1000, d_base, color=C_BLUE, lw=1.8, ls="--", label=r"base ($\kappa$=186)")
    ax1.set_xlim(-8, 12)
    ax1.set_ylim(-0.04, 1.06)
    ax1.set_title(r"(c1) vMF 单侧门控 $\Delta = \max(0,\, p_+ - p_-)$", fontsize=9.6, fontweight="bold", color=C_INK, pad=6)
    ax1.set_xlabel(r"余弦边际 $m = \hat{h}^\top(u_+ - u_-)\;(\times 10^{-3})$", fontsize=8.6, color=C_SUB)
    ax1.set_ylabel(r"置信差 $\Delta$", fontsize=8.6, color=C_SUB)
    ax1.tick_params(labelsize=8.0, colors=C_SUB)
    ax1.text(-4.0, 0.54, "死区\nΔ = 0\n(不旋转)", fontsize=8.2, color=C_TEACHER, ha="center", weight="bold")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.41, 0.99), fontsize=7.6, frameon=True, facecolor="white", edgecolor=C_BORDER)
    ax1.grid(alpha=0.22, lw=0.6)

    ax2 = fig.add_axes([0.782, 0.082, 0.188, 0.205])
    Ws = np.array([1, 2, 4, 8, 16, 24, 32])
    cos_base = np.array([0.244, 0.271, 0.375, 0.537, 0.707, 0.816, 0.890])
    old_pert = np.array([18.43, 13.46, 10.28, 7.73, 5.78, 5.03, 4.68])

    ax2_r = ax2.twinx()
    l1 = ax2.plot(Ws, cos_base, "o-", color=C_STUDENT, lw=2.1, ms=4.5, label="方向余弦稳定性 (↑)")
    l2 = ax2_r.plot(Ws, old_pert, "s--", color=C_TEACHER, lw=1.8, ms=4.2, label="旧版 V6 扰动中位 % (↓)")
    ax2.axvspan(24, 33.5, color=C_STUDENT_LIGHT, alpha=0.55, zorder=0)
    ax2.set_xlim(0, 33.5)
    ax2.set_ylim(0.15, 1.04)
    ax2_r.set_ylim(0, 22)
    ax2.set_xticks([1, 4, 8, 16, 24, 32])
    ax2.set_title("(c2) 滑动队列容量 W 实测稳定性", fontsize=9.6, fontweight="bold", color=C_INK, pad=6)
    ax2.set_xlabel("队列同题数 W（推荐 W = 24–32）", fontsize=8.6, color=C_SUB)
    ax2.set_ylabel("方向余弦", fontsize=8.5, color=C_STUDENT)
    ax2_r.set_ylabel("旧版扰动 (%)", fontsize=8.5, color=C_TEACHER)
    ax2.tick_params(axis="y", labelsize=8.0, colors=C_STUDENT)
    ax2.tick_params(axis="x", labelsize=8.0, colors=C_SUB)
    ax2_r.tick_params(axis="y", labelsize=8.0, colors=C_TEACHER)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(C_TEACHER)
    ax2.grid(alpha=0.22, lw=0.6)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="center right", bbox_to_anchor=(0.98, 0.48), fontsize=7.2, frameon=True, facecolor="white", edgecolor=C_BORDER)


def main():
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "text.color": C_INK,
            "axes.labelcolor": C_SUB,
            "xtick.color": C_SUB,
            "ytick.color": C_SUB,
            "axes.edgecolor": C_BORDER,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
        }
    )

    fig = plt.figure(figsize=(16.8, 8.8), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1680), ylim=(880, 0))
    ax.axis("off")

    # Header
    txt(
        ax,
        34,
        40,
        "V6.1 · Sample-Routed Spherical CS-OPD：正答 GRPO 分流与错答球面引导蒸馏",
        21.0,
        C_INK,
        bold=True,
    )
    txt(
        ax,
        34,
        78,
        "冻结教师 Qwen3.5-35B-A3B (L35)  →  裸学生 Qwen3-4B   |   训练上限 8K / 评测 16K   |   原论文 Spherical Steering (2602.08169) + 动态 1D-LDA κ",
        11.8,
        C_SUB,
    )
    ax.plot([34, 1640], [104, 104], color=C_BORDER, lw=1.2)

    draw_left_pipeline(ax)
    draw_right_sphere(ax)
    draw_bottom_right_charts(fig, ax)

    out_png = OUT_DIR / "v61_pipeline.png"
    fig.savefig(out_png, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()

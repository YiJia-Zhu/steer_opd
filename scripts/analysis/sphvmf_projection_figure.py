"""Plot the proposed V5.1 ablation in the original sphVMF pipeline layout."""

import math

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

if __package__:
    from . import sphvmf_pipeline_figure as base
else:
    import sphvmf_pipeline_figure as base

plt = base.plt
INK, SUB, LINE = base.C_INK, base.C_SUB, base.C_BORDER
BLUE, TEAL, RUST = base.C_BLUE, base.C_STUDENT, base.C_TEACHER
# The angle between -g and -r follows from cos(p, g) in train17_geometry.json.
COS_PG = 0.7662086486816406
THETA_DEG = 14.015
ALPHA, WEIGHT = 0.2, 0.5  # Illustrative token, not measured online gate output.
DELTA_DEG = ALPHA * WEIGHT * THETA_DEG


def label(ax, x, y, text, size=14, color=INK, align="left", bold=False, **kw):
    ax.text(
        x,
        y,
        text,
        fontsize=size,
        color=color,
        va="center",
        ha=align,
        weight="bold" if bold else "normal",
        zorder=10,
        **kw,
    )


def arrow(ax, start, end, color, width=2, size=15, **kwargs):
    base.draw_arrow(
        ax, start, end, color=color, lw=width, mutation_scale=size, **kwargs
    )


def training(ax):
    label(ax, 32, 141, "(a)  训练流程与教师评分", 17, bold=True)
    steps = [
        ("1   学生独立答题", "每批 32 题，每题采样 4 次。", TEAL, base.C_STUDENT_LIGHT),
        (
            "2   教师读取师生正答",
            "取同题师生正答的前 512 个 token。",
            SUB,
            base.C_BG_BOX,
        ),
        (
            "3   用完整差异算门控",
            "V5 和 V5.1 都用它决定转多少。",
            BLUE,
            base.C_BLUE_LIGHT,
        ),
        (
            "4   旋转教师隐状态",
            "V5.1 去掉与历史位移平行的分量。",
            RUST,
            base.C_TEACHER_LIGHT,
        ),
        ("5   教师打分，学生更新", "用教师给出的分数做 OPD 更新。", SUB, base.C_BG_BOX),
    ]
    for i, (name, body, color, fill) in enumerate(steps):
        x, y, width, height = 63, 180 + i * 117, 377, 91
        edge = LINE if color == SUB else color
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0,rounding_size=13",
                facecolor=fill,
                edgecolor=edge,
                lw=1.4,
            )
        )
        label(ax, x + 18, y + 28, name, 15.5, color if color != SUB else INK, bold=True)
        label(ax, x + 18, y + 64, body, 13.0, SUB)
        if i:
            arrow(ax, (x + width / 2, y - 25), (x + width / 2, y - 1), SUB, 1.55, 13)
    ax.plot([63, 32, 32, 52], [693, 693, 225, 225], color=BLUE, ls="--", lw=1.4)
    label(
        ax,
        32,
        459,
        "下一批",
        13,
        BLUE,
        "center",
        rotation=90,
        bbox=dict(fc="white", ec="none", pad=4),
    )
    arrow(ax, (32, 225), (63, 225), BLUE, 1.6)
    arrow(ax, (443, 576), (481, 576), RUST, 2, 17)


def example():
    # In the (p, g) plane history points left, -g points up and right.
    # Choose a unit state with m > 0, so both arms are active. The illustration
    # uses kappa*m as the gate input and does not assume a fitted V5 kappa.
    full = np.array([COS_PG, math.sqrt(1 - COS_PG**2), 0.0])
    residual = np.array([0.0, 1.0, 0.0])
    state = np.array([0.0, -0.05, math.sqrt(1 - 0.05**2)])
    paths = []
    for target in (full, residual):
        cos_phi = state @ target
        phi = math.acos(cos_phi)
        tangent = (target - cos_phi * state) / math.sin(phi)

        def arc(stop):
            a = np.linspace(0, stop, 150)[:, None]
            return np.cos(a) * state + np.sin(a) * tangent

        paths.append((arc(phi), arc(math.radians(DELTA_DEG))))
    return paths


def globe(ax, paths):
    label(ax, 503, 141, "(b)  同一个 token，两个旋转目标", 17, bold=True)
    cx, cy, r = 761, 447, 222
    tilt = math.radians(9)

    def view(xyz):
        x, y, z = xyz.T
        return np.stack(
            [cx + r * x, cy - r * (y * np.cos(tilt) - z * np.sin(tilt))], axis=-1
        )

    # Orthographic globe. The faint grid is purely a spatial reference.
    ax.add_patch(Circle((cx, cy), r, fc="#f6f9fc", ec="none"))
    t = np.linspace(-np.pi / 2, np.pi / 2, 220)
    for degrees in (-60, -30, 0, 30, 60):
        a = math.radians(degrees)
        meridian = np.column_stack(
            (np.sin(a) * np.cos(t), np.sin(t), np.cos(a) * np.cos(t))
        )
        ax.plot(*view(meridian).T, lw=0.85, color="#d6e3ea", zorder=1)
        if degrees:
            arc = math.acos(-math.tan(tilt) * math.tan(a))
            q = np.linspace(-arc, arc, 220)
            parallel = np.column_stack(
                (
                    np.sin(q) * np.cos(a),
                    np.full_like(q, np.sin(a)),
                    np.cos(q) * np.cos(a),
                )
            )
            ax.plot(*view(parallel).T, lw=0.85, color="#d6e3ea", zorder=1)
    a = np.linspace(0, np.pi, 200)
    ax.plot(
        cx + r * np.cos(a), cy - r * np.sin(tilt) * np.sin(a), ls=":", color=LINE, lw=1
    )
    ax.plot(
        cx + r * np.cos(a), cy + r * np.sin(tilt) * np.sin(a), ls="--", color=LINE, lw=1
    )
    ax.add_patch(Circle((cx, cy), r, fill=False, ec=INK, lw=1.6, zorder=2))

    original, new = [view(path) for path, _ in paths]
    origin = original[0]
    vx, vy = original[-1]
    # The projection falls on the vertical target ray before renormalizing.
    ax.add_patch(Polygon([*original, (cx, vy)], fc="#dce9f7", alpha=0.55))
    ax.plot([cx, vx], [vy, vy], color="#768b9d", ls="--", lw=1.8, zorder=3)
    ax.plot([cx, cx + 14, cx + 14], [vy + 14, vy + 14, vy], color=SUB, lw=1)
    for path, color in [(original, BLUE), (new, TEAL)]:
        ax.plot(*path[:-8].T, lw=3.1, color=color, zorder=4)
        arrow(ax, path[-13], path[-1], color, 2.8, 21)
    label(ax, 760, 197, "V5.1  只向上", 15.5, TEAL, "center", True)
    label(ax, 939, 243, "V5  向右上", 15.5, BLUE, "center", True)
    label(
        ax,
        842,
        vy - 22,
        "去掉向右的分量",
        12.2,
        SUB,
        "center",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9),
    )
    ax.scatter(*origin, s=93, color=INK, zorder=8, ec="white", lw=1)
    ax.add_patch(Circle(origin, 20, fill=False, ec=RUST, lw=1.6, ls="--", zorder=7))
    label(ax, 722, origin[1], "当前 token", 14, INK, "right", True)
    label(ax, 799, origin[1], "局部放大见右图", 12.0, RUST)
    # A translated copy of the history direction, not prototype locations.
    arrow(ax, (890, 559), (632, 559), SUB, 2.2, 16)
    label(ax, 761, 595, "学生正答的历史位移向左", 13.6, SUB, "center", True)
    label(ax, 761, 703, "长箭头表示旋转目标。", 13.7, INK, "center")
    label(ax, 761, 736, "这个 token 只沿箭头转过一小段。", 13.7, INK, "center")


def gate(fig, ax):
    label(ax, 1050, 141, "(c)  两版用同一条门控曲线", 17, bold=True)
    chart = fig.add_axes([1105 / 1560, 1 - 384 / 795, 404 / 1560, 193 / 795])
    z = np.linspace(-1.5, 4, 440)
    z0 = 2 * np.arctanh(WEIGHT)
    chart.axvspan(-1.5, 0, color=base.C_STUDENT_LIGHT, alpha=0.8)
    chart.axvspan(0, 4, color=base.C_TEACHER_LIGHT, alpha=0.44)
    chart.axvline(0, color=base.C_GRAY, lw=1.2, ls="--")
    chart.plot(z, np.maximum(0, np.tanh(z / 2)), lw=2.8, color=RUST)
    chart.plot([-1.5, z0, z0], [WEIGHT, WEIGHT, 0], color=SUB, ls="--", lw=1.2)
    chart.scatter([z0], [WEIGHT], s=77, fc=RUST, ec="white", lw=1, zorder=4)
    chart.text(-0.75, 0.79, "不旋转", ha="center", color=TEAL, weight="bold", size=13)
    chart.text(
        1.32, 0.34, f"示例  w = {WEIGHT:g}", color=RUST, size=13.3, weight="bold"
    )
    chart.set(
        xlim=(-1.5, 4),
        ylim=(-0.04, 1.04),
        xticks=[-1, 0, 1, 2, 3, 4],
        yticks=[0, 0.5, 1],
        ylabel="门控权重  w",
    )
    chart.tick_params(labelsize=11.3, length=3)
    chart.set_xlabel(
        r"完整师生差异给出的信号  $\kappa_{\rm LDA}\,m$", labelpad=2, fontsize=12.6
    )
    chart.yaxis.label.set_size(12.4)


def zoom(ax, paths):
    label(ax, 1050, 489, "(d)  放大起点，比较旋转后的落点", 16.0, bold=True)
    # Project onto an orthonormal tangent basis at the token. For the same
    # arc length both endpoints lie on the same circle in this view.
    origin = np.array([1177, 688])
    radius = 120
    state = paths[0][1][0]
    basis = np.array([[1.0, 0, 0], np.cross([1.0, 0, 0], state)])
    delta = math.radians(DELTA_DEG)
    a = np.linspace(-0.08, math.pi * 0.67, 200)
    ax.plot(
        origin[0] + radius * np.cos(a),
        origin[1] - radius * np.sin(a),
        ls="--",
        lw=1.4,
        color=LINE,
    )
    for (_, short), color in zip(paths, [BLUE, TEAL], strict=True):
        pts = origin + radius * (short @ basis.T) / np.sin(delta)
        arrow(ax, origin, pts[-1], color, 3, 19)
        ax.scatter(*pts[-1], s=58, color=color, ec="white", lw=1, zorder=8)
    ax.scatter(*origin, s=78, color=INK, ec="white", lw=1, zorder=9)
    label(ax, 1161, 696, "起点", 13, INK, "right", True)
    label(ax, 1177, 540, "V5.1", 14.5, TEAL, "center", True)
    label(ax, 1285, 609, "V5", 14.5, BLUE, bold=True)
    label(ax, 1429, 580, f"都转 {DELTA_DEG:.1f}°", 18.5, INK, "center", True)
    label(ax, 1429, 617, "方向不同", 14.3, SUB, "center")
    label(ax, 1429, 649, "落点不同", 14.3, SUB, "center")
    label(
        ax,
        1285,
        736,
        rf"示例转角  $ {ALPHA:g}\,\times\,{WEIGHT:g}\,\times\,{THETA_DEG:.0f}^\circ={DELTA_DEG:.1f}^\circ$",
        14.3,
        RUST,
        "center",
        True,
    )


def draw():
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 3,
            "text.color": INK,
            "axes.labelcolor": SUB,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "axes.edgecolor": LINE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(15.6, 7.95), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1560), ylim=(795, 0), aspect="equal")
    ax.axis("off")
    label(
        ax,
        32,
        43,
        "sphVMF  /  V5.1 候选方案　教师的隐状态朝哪个方向转？",
        23,
        bold=True,
    )
    label(
        ax,
        34,
        87,
        "冻结教师 Qwen3.5-35B-A3B  ·  第 35 层      /      学生 Qwen3-4B      /      两版保留相同的门控和转角预算，只改变旋转方向。",
        14,
        SUB,
    )
    ax.plot([32, 1528], [112, 112], color=LINE, lw=1)
    ax.plot([1026, 1026], [142, 748], color=LINE, lw=1)
    paths = example()
    training(ax)
    globe(ax, paths)
    gate(fig, ax)
    zoom(ax, paths)
    for ext in ("png", "pdf"):
        fig.savefig(
            base.OUT_DIR / f"sphvmf_projection.{ext}", dpi=220, facecolor="white"
        )
    plt.close(fig)


if __name__ == "__main__":
    draw()

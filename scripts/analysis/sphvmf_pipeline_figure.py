"""Generate a publication-style overview figure of the SphVMF-OPD pipeline and true-scale hypersphere geometry."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc, Rectangle
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Project palette (consistent with theta_figure.py / centroid_figure.py)
C_INK = "#172f45"
C_SUB = "#435f72"
C_TEACHER = "#bc5126"
C_TEACHER_LIGHT = "#fce4d4"
C_STUDENT = "#00847c"
C_STUDENT_LIGHT = "#e3f4f2"
C_BLUE = "#3869ac"
C_BLUE_LIGHT = "#eaf1fa"
C_GRAY = "#7f92a1"
C_BORDER = "#c5d4de"
C_BG_BOX = "#f8fbfc"
C_WARN = "#9c3d1a"


def draw_box(ax, x, y, w, h, title, body, fc=C_BG_BOX, ec=C_BORDER, title_color=C_INK, lw=1.4):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.024",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + 0.028,
        y + h - 0.025,
        title,
        fontsize=9.5,
        fontweight="bold",
        color=title_color,
        va="top",
        ha="left",
        zorder=4,
    )
    ax.text(
        x + 0.028,
        y + h - 0.066,
        body,
        fontsize=8.1,
        color=C_SUB,
        va="top",
        ha="left",
        linespacing=1.34,
        zorder=4,
    )


def draw_arrow(ax, p1, p2, color=C_SUB, lw=1.5, rad=0.0, ls="-", mutation_scale=12, zorder=5):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_panel_a(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.01,
        0.99,
        "(a) Online Paired Prototype & OPD Training Loop",
        fontsize=11.4,
        fontweight="bold",
        color=C_INK,
        va="top",
    )

    bx, bw = 0.085, 0.85

    draw_box(
        ax,
        bx,
        0.795,
        bw,
        0.14,
        "1. On-Policy Student Rollout (Bare Student)",
        "Qwen3-4B samples 32 questions × 4 trajectories (≤16K).\n"
        "No student-side steering; evaluated strictly as bare model.",
        fc=C_STUDENT_LIGHT,
        ec=C_STUDENT,
        title_color="#006660",
    )

    draw_box(
        ax,
        bx,
        0.605,
        bw,
        0.135,
        "2. In-Batch Paired Positive Filter (S+, T+)",
        "Keep normal-EOS & correct student rollouts S+ paired with\n"
        "passing saved teacher references T+ (~21.1 / 32 Qs per batch).",
        fc=C_BG_BOX,
        ec=C_BORDER,
    )

    draw_box(
        ax,
        bx,
        0.395,
        bw,
        0.155,
        "3. Frozen Teacher L35 Prototype Capture (Unsteered)",
        "Pool first 512 teacher tokens of S+ & T+ at Layer 35 (no EMA):\n"
        r"$\mu_T=\overline{h}_{T^+}^{(35,\leq 512)},\ \mu_S=\overline{h}_{S^+}^{(35,\leq 512)}$  $\Rightarrow$  $u_t, u_s,\ v=\mathrm{Norm}(u_s\!-\!u_t)$",
        fc=C_BLUE_LIGHT,
        ec=C_BLUE,
        title_color="#254c82",
    )

    draw_box(
        ax,
        bx,
        0.20,
        bw,
        0.14,
        "4. Steered Teacher Scoring (All Positions, L35)",
        "Inject ConceptPair(u_t, u_s) into frozen Qwen3.5-35B L35.\n"
        "Per-token vMF gate w + norm-preserving SLERP  →  panel (b).",
        fc=C_TEACHER_LIGHT,
        ec=C_TEACHER,
        title_color=C_WARN,
        lw=1.7,
    )

    draw_box(
        ax,
        bx,
        0.02,
        bw,
        0.125,
        "5. Span-Aligned Sampled OPD Update",
        "Cross-tokenizer span alignment + mask_rep (w≤64), lr=1e-6.\n"
        "Student moves closer to teacher  →  prototype angle θ shrinks.",
        fc=C_BG_BOX,
        ec=C_BORDER,
    )

    cx = bx + bw / 2
    draw_arrow(ax, (cx, 0.793), (cx, 0.748), color=C_SUB)
    draw_arrow(ax, (cx, 0.603), (cx, 0.558), color=C_SUB)
    draw_arrow(ax, (cx, 0.393), (cx, 0.348), color=C_SUB)
    draw_arrow(ax, (cx, 0.198), (cx, 0.153), color=C_SUB)

    loop_x = 0.032
    ax.plot([bx, loop_x, loop_x, bx - 0.008], [0.082, 0.082, 0.865, 0.865], color=C_BLUE, lw=1.6, ls="--", zorder=2)
    draw_arrow(ax, (loop_x + 0.004, 0.865), (bx - 0.002, 0.865), color=C_BLUE, lw=1.6)
    ax.text(
        0.014,
        0.475,
        "Next Step: Implicit Annealing (θ: 17.2° → 9.4°)",
        fontsize=8.0,
        color=C_BLUE,
        fontweight="bold",
        rotation=90,
        va="center",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
        zorder=6,
    )

    draw_arrow(ax, (bx + bw + 0.008, 0.27), (0.995, 0.27), color=C_TEACHER, lw=2.1, mutation_scale=14)


def draw_panel_b(ax):
    ax.set_xlim(-1.26, 1.46)
    ax.set_ylim(-0.46, 1.48)
    ax.set_aspect("equal")
    ax.set_anchor("S")
    ax.axis("off")

    R = 1.0
    # Upper hemisphere shading: Teacher side (m>0, x<0) vs Student side (m<=0, x>=0)
    ang_left = np.linspace(np.pi / 2, np.pi, 200)
    ang_right = np.linspace(0, np.pi / 2, 200)
    ax.fill(
        np.concatenate([[0], R * np.cos(ang_left), [0]]),
        np.concatenate([[0], R * np.sin(ang_left), [0]]),
        color=C_TEACHER_LIGHT,
        alpha=0.45,
        zorder=1,
    )
    ax.fill(
        np.concatenate([[0], R * np.cos(ang_right), [0]]),
        np.concatenate([[0], R * np.sin(ang_right), [0]]),
        color=C_STUDENT_LIGHT,
        alpha=0.45,
        zorder=1,
    )

    # Sphere arc (unit hypersphere scaled by ||h||)
    ang_all = np.linspace(-0.07 * np.pi, 1.07 * np.pi, 320)
    ax.plot(R * np.cos(ang_all), R * np.sin(ang_all), color=C_INK, lw=1.8, zorder=2)

    # Subtle 3D equator ellipse
    ell_t = np.linspace(0, np.pi, 200)
    ax.plot(R * np.cos(ell_t), 0.13 * R * np.sin(ell_t), color=C_BORDER, lw=0.85, ls=":", zorder=2)
    ax.plot(R * np.cos(ell_t), -0.13 * R * np.sin(ell_t), color=C_BORDER, lw=1.0, ls="--", zorder=2)

    # Origin
    ax.scatter([0], [0], color=C_INK, s=26, zorder=8)
    ax.text(0.0, -0.095, r"$O$", fontsize=9.5, color=C_INK, fontweight="bold", ha="center")

    # === TRUE-SCALE ANGLES (Step 1: theta = 17.2 deg, median active phi = 92.3 deg) ===
    theta_deg = 17.2
    ang_ut_deg = 90.0 + theta_deg / 2.0   # 98.6 deg (Teacher prototype, red)
    ang_us_deg = 90.0 - theta_deg / 2.0   # 81.4 deg (Student prototype, green)
    ang_uh_deg = 92.3                     # 92.3 deg (TRUE median active token, black -> between red & green!)

    # Exact SLERP rotation for x=2.3 deg, theta=17.2 deg, kappa=30, alpha=0.2
    x_rad = np.radians(ang_uh_deg - 90.0)
    m_val = 2.0 * np.sin(np.radians(theta_deg / 2.0)) * np.sin(x_rad)
    w_val = max(0.0, float(np.tanh(15.0 * m_val)))
    delta_deg = 0.2 * w_val * ang_uh_deg  # ~3.29 deg
    ang_uh_new_deg = ang_uh_deg - delta_deg  # ~89.0 deg

    ut = np.array([np.cos(np.radians(ang_ut_deg)), np.sin(np.radians(ang_ut_deg))])
    us = np.array([np.cos(np.radians(ang_us_deg)), np.sin(np.radians(ang_us_deg))])
    uh = np.array([np.cos(np.radians(ang_uh_deg)), np.sin(np.radians(ang_uh_deg))])
    uh_new = np.array([np.cos(np.radians(ang_uh_new_deg)), np.sin(np.radians(ang_uh_new_deg))])

    # Shaded prototype cone [81.4 deg, 98.6 deg]
    cone_t = np.linspace(np.radians(ang_us_deg), np.radians(ang_ut_deg), 60)
    ax.fill(
        np.concatenate([[0], R * np.cos(cone_t), [0]]),
        np.concatenate([[0], R * np.sin(cone_t), [0]]),
        color="#d9e6f5",
        alpha=0.55,
        zorder=1.5,
    )

    # Bisector (Equidistant plane m = 0, 90 deg)
    ax.plot([0, 0], [0, 1.08], color=C_GRAY, lw=1.2, ls="--", zorder=3)

    # Prototype rays (TRUE angles 98.6 deg and 81.4 deg)
    draw_arrow(ax, (0, 0), tuple(ut * 0.99), color=C_TEACHER, lw=2.0, mutation_scale=11, zorder=5)
    draw_arrow(ax, (0, 0), tuple(us * 0.99), color=C_STUDENT, lw=2.0, mutation_scale=11, zorder=5)
    # Current hidden state ray u_h (TRUE 92.3 deg, right between red u_t and green u_s!)
    draw_arrow(ax, (0, 0), tuple(uh * 0.99), color=C_INK, lw=1.9, mutation_scale=10, zorder=6)

    # Points on sphere
    ax.scatter([ut[0]], [ut[1]], color=C_TEACHER, s=42, zorder=8, edgecolors="white", lw=0.7)
    ax.scatter([us[0]], [us[1]], color=C_STUDENT, s=42, zorder=8, edgecolors="white", lw=0.7)
    ax.scatter([uh[0]], [uh[1]], color=C_INK, s=42, zorder=9, edgecolors="white", lw=0.7)
    ax.scatter([uh_new[0]], [uh_new[1]], color=C_BLUE, s=42, zorder=9, edgecolors="white", lw=0.7)

    # Short blue geodesic arc on main sphere from u_h (92.3) to u_h' (89.0)
    geod_t = np.linspace(np.radians(ang_uh_deg), np.radians(ang_uh_new_deg), 30)
    ax.plot(1.0 * np.cos(geod_t), 1.0 * np.sin(geod_t), color=C_BLUE, lw=3.0, zorder=8)

    # Contrastive axis v along +x (0 deg, strictly perpendicular to m=0!)
    draw_arrow(ax, (0, 0), (1.03, 0.0), color=C_BLUE, lw=2.4, mutation_scale=13, zorder=6)
    ax.scatter([1.0], [0.0], color=C_BLUE, s=44, zorder=8, edgecolors="white", lw=0.8)
    ax.text(
        1.06,
        0.02,
        r"$v = \frac{u_s - u_t}{\|u_s - u_t\|}$" + "\n" + r"($v \perp u_s\!+\!u_t$)",
        fontsize=8.3,
        color=C_BLUE,
        fontweight="bold",
        va="center",
        ha="left",
    )

    # Right-angle marker (90 deg between m=0 and v)
    sq = 0.08
    ax.plot([0, sq, sq], [sq, sq, 0], color=C_GRAY, lw=1.0, zorder=4)

    # TRUE 92.3 deg angle arc between blue v (0 deg) and black u_h (92.3 deg)!
    arc_phi = Arc((0, 0), 0.42, 0.42, angle=0, theta1=0.0, theta2=ang_uh_deg, color=C_WARN, lw=1.6, ls="-.", zorder=5)
    ax.add_patch(arc_phi)
    ax.text(
        0.24,
        0.20,
        r"$\phi = \angle(u_h, v) = 92.3^\circ$" + "\n(true scale!)",
        fontsize=7.9,
        color=C_WARN,
        fontweight="bold",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_TEACHER, alpha=0.92, lw=0.7),
        zorder=7,
    )

    # Theta arc (true 17.2 deg between red u_t and green u_s)
    arc_th = Arc((0, 0), 0.70, 0.70, angle=0, theta1=ang_us_deg, theta2=ang_ut_deg, color=C_INK, lw=1.2, zorder=4)
    ax.add_patch(arc_th)
    ax.annotate(
        r"$\theta = 17.2^\circ$" + "\n(→ 9.4°)",
        xy=(-0.03, 0.355),
        xytext=(-0.44, 0.36),
        fontsize=7.6,
        color=C_INK,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color=C_INK, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_BORDER, alpha=0.94, lw=0.8),
        zorder=7,
    )

    # External leader-arrow callouts pointing OUTWARD from the sphere
    ax.annotate(
        r"$u_t$ (Teacher, $98.6^\circ$)",
        xy=(ut[0], ut[1]),
        xytext=(-0.92, 1.18),
        fontsize=8.2,
        color=C_TEACHER,
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color=C_TEACHER, lw=1.1, connectionstyle="arc3,rad=-0.10"),
        zorder=9,
    )
    ax.annotate(
        r"$u_h$ (input, $92.3^\circ$)",
        xy=(uh[0], uh[1]),
        xytext=(-0.44, 1.32),
        fontsize=8.2,
        color=C_INK,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color=C_INK, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        zorder=9,
    )
    ax.annotate(
        r"$u_h'$ (SLERP, $89.0^\circ$)",
        xy=(uh_new[0], uh_new[1]),
        xytext=(0.30, 1.32),
        fontsize=8.2,
        color=C_BLUE,
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=0.12"),
        zorder=9,
    )
    ax.annotate(
        r"$u_s$ (Student, $81.4^\circ$)",
        xy=(us[0], us[1]),
        xytext=(0.48, 1.14),
        fontsize=8.2,
        color=C_STUDENT,
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color=C_STUDENT, lw=1.1, connectionstyle="arc3,rad=0.10"),
        zorder=9,
    )
    ax.text(
        0.0,
        1.10,
        r"$m=0$",
        fontsize=7.6,
        color=C_SUB,
        ha="center",
        va="bottom",
        fontweight="bold",
    )

    # Region labels
    ax.text(
        -0.67,
        0.14,
        "Teacher side\n" + r"$m>0,\ w>0$",
        fontsize=7.8,
        color=C_WARN,
        ha="center",
        va="center",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_TEACHER, alpha=0.88, lw=0.7),
        zorder=6,
    )
    ax.text(
        0.65,
        0.54,
        "Student side\n" + r"$m \leq 0,\ w = 0$" + "\n(Dead zone)",
        fontsize=7.8,
        color="#006660",
        ha="center",
        va="center",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_STUDENT, alpha=0.88, lw=0.7),
        zorder=6,
    )

    # === Compact Zoom-in Inset on top-left showing the narrow [81.4, 98.6] spherical cap ===
    cap_box = Rectangle((-0.175, 0.962), 0.35, 0.062, fill=False, edgecolor=C_BLUE, lw=0.95, ls="--", zorder=7)
    ax.add_patch(cap_box)

    ins = ax.inset_axes([0.005, 0.485, 0.345, 0.255])
    ins.set_xlim(-0.20, 0.20)
    ins.set_ylim(0.955, 1.046)
    ins.set_facecolor("white")
    for sp in ins.spines.values():
        sp.set_edgecolor(C_BLUE)
        sp.set_linewidth(1.0)
    ins.set_xticks([])
    ins.set_yticks([])

    ins.axvspan(-0.20, 0.0, color=C_TEACHER_LIGHT, alpha=0.45, zorder=0)
    ins.axvspan(0.0, 0.20, color=C_STUDENT_LIGHT, alpha=0.45, zorder=0)
    ins.axvline(0.0, color=C_GRAY, lw=1.0, ls="--", zorder=2)

    z_ang = np.linspace(np.radians(77), np.radians(103), 120)
    ins.plot(np.cos(z_ang), np.sin(z_ang), color=C_INK, lw=1.5, zorder=3)

    z_geod = np.linspace(np.radians(ang_uh_deg), np.radians(ang_uh_new_deg), 40)
    ins.plot(np.cos(z_geod), np.sin(z_geod), color=C_BLUE, lw=3.0, zorder=6)
    ins.annotate(
        "",
        xy=(uh_new[0], uh_new[1]),
        xytext=(uh[0] * 0.5 + uh_new[0] * 0.5, 1.0005),
        arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=1.8),
        zorder=7,
    )

    # Additive off-sphere arrow cleanly below title
    add_z = np.array([uh[0] + 0.072, uh[1] + 0.014])
    ins.annotate(
        "",
        xy=(add_z[0], add_z[1]),
        xytext=(uh[0], uh[1]),
        arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=1.2, ls=":"),
        zorder=5,
    )
    ins.text(add_z[0] + 0.010, add_z[1] + 0.002, "Additive\n(off-sphere)", fontsize=6.2, color=C_SUB, style="italic", va="center")

    ins.scatter([ut[0], uh[0], uh_new[0], us[0]], [ut[1], uh[1], uh_new[1], us[1]],
                color=[C_TEACHER, C_INK, C_BLUE, C_STUDENT], s=30, zorder=8, edgecolors="white", lw=0.6)
    ins.text(ut[0] - 0.006, ut[1] - 0.014, r"$u_t$", fontsize=7.5, color=C_TEACHER, fontweight="bold", ha="center")
    ins.text(uh[0] - 0.022, uh[1] - 0.015, r"$u_h$", fontsize=7.5, color=C_INK, fontweight="bold", ha="center")
    ins.text(uh_new[0] + 0.022, uh_new[1] - 0.015, r"$u_h'$", fontsize=7.5, color=C_BLUE, fontweight="bold", ha="center")
    ins.text(us[0] + 0.006, us[1] - 0.014, r"$u_s$", fontsize=7.5, color=C_STUDENT, fontweight="bold", ha="center")
    ins.text(0.0, 1.036, "Zoom-in: cap [81.4°–98.6°]", fontsize=6.7, color=C_BLUE, fontweight="bold", ha="center", va="center")
    ins.text(0.0, 0.963, r"$x\!=\!2.3^\circ \to \delta\!=\!3.3^\circ$ (SLERP)", fontsize=6.5, color=C_INK, ha="center", va="center")

    # Clean bottom summary box
    ax.text(
        0.09,
        -0.31,
        "Key difference vs. original Spherical Steering (ICML 2026):\n"
        r"• Original (proto): rotates toward $u_s$ (small angle, risks content collapse)" + "\n"
        r"• Our sphVMF (axis): rotates toward $v \perp (u_s\!+\!u_t)$ (true $\phi\!\approx\!92^\circ$, norm-preserving)",
        fontsize=7.6,
        color=C_INK,
        ha="center",
        va="center",
        linespacing=1.36,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f5f8fa", edgecolor=C_BORDER, lw=0.9),
        zorder=6,
    )


def draw_panel_c(ax_top, ax_bot):
    # --- Panel (c1): vMF Confidence Gate w(m) ---
    m = np.linspace(-0.04, 0.08, 400)
    kappa = 30.0
    p_t = 1.0 / (1.0 + np.exp(-kappa * m))
    w_relu = np.maximum(0.0, 2.0 * p_t - 1.0)

    ax_top.axvspan(-0.04, 0.0, color=C_STUDENT_LIGHT, alpha=0.65, zorder=0)
    ax_top.axvspan(0.0, 0.08, color=C_TEACHER_LIGHT, alpha=0.35, zorder=0)
    ax_top.axvline(0.0, color=C_GRAY, lw=1.1, ls="--", zorder=2)

    ax_top.plot(m, p_t, color=C_GRAY, lw=1.3, ls="--", label=r"Soft $p_T=\sigma(30m)$", zorder=3)
    ax_top.plot(m, w_relu, color=C_TEACHER, lw=2.3, label=r"ReLU $w=\max(0,\tanh(15m))$", zorder=4)

    m_s1 = np.arctanh(0.609) / 15.0
    m_s24 = np.arctanh(0.435) / 15.0
    ax_top.scatter([m_s1, m_s24], [0.609, 0.435], color=[C_WARN, C_BLUE], s=34, zorder=6, edgecolors="white", lw=0.8)
    ax_top.annotate(
        "Step 1 max\n(w=0.61)",
        xy=(m_s1, 0.609),
        xytext=(0.050, 0.42),
        fontsize=7.3,
        color=C_WARN,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_WARN, lw=0.9),
    )
    ax_top.annotate(
        "Step 24 max\n(w=0.44)",
        xy=(m_s24, 0.435),
        xytext=(0.036, 0.12),
        fontsize=7.3,
        color=C_BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=0.9),
    )

    ax_top.text(-0.02, 0.80, "Dead zone\nw = 0", fontsize=7.6, color="#006660", ha="center", fontweight="bold")
    ax_top.set_title("(c1) vMF Confidence Gate (κ = 30)", loc="left", fontsize=10.6, fontweight="bold", color=C_INK, pad=6)
    ax_top.set_xlabel(r"Cosine margin $m = u_h \cdot (u_t - u_s)$", fontsize=8.3, color=C_SUB)
    ax_top.set_ylabel("Gate weight", fontsize=8.3, color=C_SUB)
    ax_top.set_xlim(-0.04, 0.08)
    ax_top.set_ylim(-0.04, 1.06)
    ax_top.set_yticks([0.0, 0.5, 1.0])
    ax_top.grid(axis="y", color="#e4eaee", lw=0.8)
    ax_top.legend(loc="upper left", bbox_to_anchor=(0.30, 0.99), frameon=True, facecolor="white", framealpha=0.88, edgecolor=C_BORDER, fontsize=7.3)

    # --- Panel (c2): Implicit Annealing via Shrinking theta ---
    x_deg = np.linspace(0.0, 9.0, 300)
    x_rad = np.radians(x_deg)
    phi_rad = np.pi / 2.0 + x_rad

    for theta_deg, col, lbl in [
        (17.19, C_TEACHER, "Step 1 (θ=17.2°, crosses m=0)"),
        (9.43, C_STUDENT, "Step 24 (θ=9.4°, no crossing)"),
    ]:
        th = np.radians(theta_deg)
        m_val = 2.0 * np.sin(th / 2.0) * np.sin(x_rad)
        w_val = np.maximum(0.0, np.tanh(15.0 * m_val))
        delta_deg = np.degrees(0.2 * w_val * phi_rad)
        ax_bot.plot(x_deg, delta_deg, color=col, lw=2.2, label=lbl, zorder=4)
        if theta_deg > 12.2:
            ax_bot.fill_between(x_deg, x_deg, delta_deg, where=delta_deg > x_deg, color=C_TEACHER_LIGHT, alpha=0.65, zorder=2)

    ax_bot.plot(x_deg, x_deg, color=C_GRAY, lw=1.3, ls="--", label="Crossing line (δ = x)", zorder=3)

    ax_bot.set_title("(c2) Implicit Annealing as θ Shrinks (α = 0.2)", loc="left", fontsize=10.6, fontweight="bold", color=C_INK, pad=6)
    ax_bot.set_xlabel(r"Angle past boundary $x = \phi - 90^\circ$ (deg)", fontsize=8.3, color=C_SUB)
    ax_bot.set_ylabel(r"Rotation $\delta$ (deg)", fontsize=8.3, color=C_SUB)
    ax_bot.set_xlim(0, 9.0)
    ax_bot.set_ylim(0, 12.6)
    ax_bot.set_yticks([0, 4, 8, 12])
    ax_bot.grid(axis="y", color="#e4eaee", lw=0.8)
    ax_bot.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.90, edgecolor=C_BORDER, fontsize=7.2)

    ax_bot.text(
        8.75,
        0.75,
        "Step 24 active rate by position:\n1–512: 36.0% | 513–2K: 2.4% | 2K+: 0.13%",
        fontsize=7.0,
        color=C_INK,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f5f8fa", edgecolor=C_BORDER, lw=0.8),
        zorder=6,
    )


def main():
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK SC"],
            "font.size": 9.5,
            "text.color": C_INK,
            "axes.labelcolor": C_SUB,
            "xtick.color": C_SUB,
            "ytick.color": C_SUB,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": C_BORDER,
        }
    )

    fig = plt.figure(figsize=(16.6, 6.9), facecolor="white")

    fig.text(
        0.022,
        0.955,
        "SphVMF-OPD: Online Spherical Activation Rotation for Cross-Family On-Policy Distillation",
        fontsize=15.0,
        fontweight="bold",
        color=C_INK,
    )
    fig.text(
        0.022,
        0.916,
        "Frozen Teacher Qwen3.5-35B-A3B (Layer 35)  →  Bare Student Qwen3-4B  |  Prefix-512 Paired Positive Prototypes  |  vMF Gate (κ=30) + SLERP (α=0.2, No Explicit Schedule)",
        fontsize=9.3,
        color=C_SUB,
    )

    gs = fig.add_gridspec(
        2,
        3,
        width_ratios=[1.10, 1.24, 0.94],
        height_ratios=[1.0, 1.0],
        left=0.018,
        right=0.985,
        top=0.872,
        bottom=0.075,
        wspace=0.13,
        hspace=0.40,
    )

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[:, 1])
    ax_c1 = fig.add_subplot(gs[0, 2])
    ax_c2 = fig.add_subplot(gs[1, 2])

    draw_panel_a(ax_a)
    draw_panel_b(ax_b)
    draw_panel_c(ax_c1, ax_c2)

    fig.text(
        0.365,
        0.864,
        "(b) Hyperspherical Geometry Inside Teacher L35 (True Angles)",
        fontsize=11.4,
        fontweight="bold",
        color=C_INK,
        va="top",
    )
    fig.text(
        0.365,
        0.832,
        "True Step-1 geometry: θ=17.2°, u_h at 92.3° (between u_t & u_s), φ = ∠(u_h, v) = 92.3°",
        fontsize=8.5,
        color=C_SUB,
        va="top",
    )

    png_path = OUT_DIR / "sphvmf_pipeline.png"
    pdf_path = OUT_DIR / "sphvmf_pipeline.pdf"
    fig.savefig(png_path, dpi=220, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot token clouds by response progress, full answers, and the original Fig. 3 triangles."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors, patheffects as effects
from matplotlib.patches import Arc, Polygon
import numpy as np
import torch

from analysis.motivation_token_projection import OUT, frame

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

GROUPS = (r'$\mathbf{S^+}$', r'$\mathbf{S^-}$', r'$\mathbf{T^+}$')
COLORS = ('#086b44', '#b03b0b', '#1248a5')
POINT_ALPHA = 0.23
STAGES = ('0–33%', '33–66%', '66–100%')
INK = '#182c42'
SECONDARY = '#4c6176'
EDGES = ('#25374a', COLORS[2], '#677689')
PAIRS = ((0, 1), (0, 2), (1, 2))
PANELS = {
    'base': ('Qwen3.5-35B → Qwen3-4B', '初始学生'),
    'v24': ('Qwen3.5-35B → Qwen3-4B', 'Vanilla OPD 第 24 步'),
    'sft': ('Qwen3.5-35B → Qwen3-4B', 'SFT 冷启动第 54 步'),
    'justrl': ('JustRL-1.5B → DS-1.5B', '同家族成功对'),
    'r1': ('R1-Distill-7B → DS-1.5B', '同家族失败对'),
}
# Only the original three angles survive for each DeepSeek pair (section 4).
ARCHIVED = {'justrl': (5.75, 7.54, 8.44), 'r1': (5.15, 6.81, 5.32)}


def geodesic_deg(u: torch.Tensor, v: torch.Tensor) -> float:
    nu = u / u.norm().clamp_min(1e-12)
    nv = v / v.norm().clamp_min(1e-12)
    return math.degrees(math.acos(float(torch.dot(nu, nv).clamp(-1.0, 1.0).item())))


def embed_triangle(a_deg: float, b_deg: float, c_deg: float):
    """Exact 2D isometric embedding from 3 unit-sphere geodesic angles via exact chord lengths 2*sin(theta/2)."""
    scale = 180.0 / math.pi
    da = 2.0 * math.sin(math.radians(a_deg) / 2.0) * scale
    db = 2.0 * math.sin(math.radians(b_deg) / 2.0) * scale
    dc = 2.0 * math.sin(math.radians(c_deg) / 2.0) * scale
    S_neg = np.array([0.0, -da / 2.0])
    S_pos = np.array([0.0, +da / 2.0])
    y_T = (dc * dc - db * db) / (2.0 * da)
    x_T = math.sqrt(max(0.0, db * db - (y_T - da / 2.0) ** 2))
    T_pos = np.array([x_T, y_T])

    def ang(v1: np.ndarray, v2: np.ndarray) -> float:
        c = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))

    ang_Sp = ang(S_neg - S_pos, T_pos - S_pos)
    ang_Sn = ang(S_pos - S_neg, T_pos - S_neg)
    ang_Tp = ang(S_pos - T_pos, S_neg - T_pos)
    return S_pos, S_neg, T_pos, (ang_Sp, ang_Sn, ang_Tp)


def draw_angle_arc(ax, vertex, p1, p2, radius, color, is_right=False):
    v1 = p1 - vertex
    v2 = p2 - vertex
    u1 = v1 / np.linalg.norm(v1)
    u2 = v2 / np.linalg.norm(v2)
    if is_right:
        q1 = vertex + u1 * radius
        q2 = vertex + u2 * radius
        qc = vertex + (u1 + u2) * radius
        ax.plot([q1[0], qc[0], q2[0]], [q1[1], qc[1], q2[1]], color=color, lw=1.25, zorder=4)
        return
    a1 = math.degrees(math.atan2(v1[1], v1[0])) % 360.0
    a2 = math.degrees(math.atan2(v2[1], v2[0])) % 360.0
    diff = (a2 - a1) % 360.0
    if diff > 180.0:
        a1, a2 = a2, a1
    arc = Arc(
        vertex, 2 * radius, 2 * radius, angle=0.0, theta1=a1, theta2=a2, color=color, lw=1.25, zorder=4
    )
    ax.add_patch(arc)


def response_stages(lengths):
    """Split each response individually after floor(0.33 N) and floor(0.66 N) tokens."""
    cuts = lengths[:, None] * np.array([0, 33, 66, 100]) // 100
    counts = np.diff(cuts, axis=1)
    return np.repeat(np.tile(np.arange(3, dtype=np.uint8), len(lengths)), counts.ravel())


def cloud(name):
    with np.load(OUT / f'{name}.npz') as data:
        means = torch.from_numpy(data['means'])
        lengths, labels, points = data['lengths'], data['labels'], data['points']
        questions = len(np.unique(data['ids']))
        assert len(points) == sum(lengths) and np.all(lengths > 0) and set(labels) == {0, 1, 2}
    # The affine plane has the student midpoint as its origin. This projection
    # preserves every distance between the three unit prototypes, not between tokens.
    origin, basis = frame(means)
    xy = (points[:, :2] / points[:, 2:] - (origin @ basis).numpy()) * (180 / math.pi)
    stars = ((torch.nn.functional.normalize(means.double(), dim=1) - origin) @ basis).numpy() * (
        180 / math.pi
    )
    angles = tuple(geodesic_deg(means[i], means[j]) for i, j in PAIRS)
    np.testing.assert_allclose(stars, np.array(embed_triangle(*angles)[:3]), atol=0.002)
    stages = response_stages(lengths)
    classes = np.repeat(labels, lengths)
    print(
        name,
        questions,
        len(xy),
        'tokens',
        np.bincount(classes),
        'angles',
        angles,
        'bounds',
        xy.min(0),
        xy.max(0),
    )
    return dict(xy=xy, stars=stars, stages=stages, classes=classes, angles=angles, questions=questions)


def draw_edges(ax, vertices, detailed):
    for (i, j), color in zip(PAIRS, EDGES):
        (line,) = ax.plot(*vertices[[i, j]].T, lw=1.85 if detailed else 1.1, color=color, zorder=3)
        line.set_path_effects([effects.withStroke(linewidth=3.2 if detailed else 2.5, foreground='white')])
    for p, color in zip(vertices, COLORS):
        ax.scatter(
            *p,
            marker='*',
            s=222 if detailed else 131,
            facecolor=color,
            edgecolor='white',
            linewidth=0.95,
            zorder=6,
        )


def draw_cloud(ax, sample, limits, group=None, stage=None):
    xy = sample['xy']
    ax.set_xlim(limits[0])
    ax.set_ylim(limits[1])
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color('#d6e0eb')
    if group is None:
        # Interleave all tokens so the last class drawn does not mask the others.
        order = np.random.default_rng(42).permutation(len(xy))
        colors = mcolors.to_rgba_array(COLORS)[:, :3][sample['classes'][order]]
        ax.scatter(*xy[order].T, s=0.47, c=colors, linewidth=0, alpha=POINT_ALPHA, zorder=1)
        draw_edges(ax, sample['stars'], False)
    else:
        mask = sample['classes'] == group
        if stage is not None:
            mask &= sample['stages'] == stage
        points = xy[mask]
        ax.scatter(
            *points.T,
            s=0.26 if stage is not None else 0.12,
            color=COLORS[group],
            linewidth=0,
            alpha=POINT_ALPHA,
            zorder=1,
        )
        # Every panel uses the same full-answer prototype as a fixed reference.
        ax.scatter(
            *sample['stars'][group],
            marker='*',
            s=126 if stage is not None else 90,
            facecolor=COLORS[group],
            edgecolor='white',
            linewidth=0.85,
            zorder=6,
        )
        ax.text(
            0.05,
            0.93,
            GROUPS[group],
            color=COLORS[group],
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontsize=12 if stage is not None else 10,
        )
        ax.text(
            0.95,
            0.07,
            f'{len(points):,}',
            color=COLORS[group],
            transform=ax.transAxes,
            ha='right',
            va='bottom',
            fontsize=10 if stage is not None else 9.5,
            weight='bold',
        )


def draw_detail(ax, angles):
    p, n, t, interior = embed_triangle(*angles)
    vertices = np.array([p, n, t])
    vertices -= (vertices.min(0) + vertices.max(0)) / 2
    p, n, t = vertices
    ax.set(xlim=(-14, 13), ylim=(-6, 6), aspect='equal')
    ax.axis('off')
    ax.add_patch(Polygon(vertices, closed=True, facecolor='#e8f1fa', edgecolor='none', zorder=1))
    draw_edges(ax, vertices, True)
    radii = [min(1.45, 0.42 * np.linalg.norm(p - n))] * 2 + [
        min(2.2, 0.29 * min(np.linalg.norm(t - q) for q in [p, n]))
    ]
    for i, (v, rad, col, angle) in enumerate(zip(vertices, radii, COLORS, interior)):
        draw_angle_arc(ax, v, vertices[(i + 1) % 3], vertices[(i + 2) % 3], rad, col, abs(angle - 90) <= 3)
    for v, label, color, offset, ha in zip(
        vertices, GROUPS, COLORS, [(-7, 9), (-7, -9), (9, 0)], ['right', 'right', 'left']
    ):
        ax.annotate(
            label,
            v,
            xytext=offset,
            textcoords='offset points',
            color=color,
            fontsize=12,
            weight='bold',
            ha=ha,
            va='center',
        )
    for (i, j), a, c, ha in zip(PAIRS, angles, EDGES, ['right', 'center', 'center']):
        dx, dy = vertices[j] - vertices[i]
        if j == 1:
            offset = (-10, 0)
        else:
            offset = np.array([-dy, dx]) * (15 if i == 0 else -15) / np.hypot(dx, dy)
        ax.annotate(
            f'{a:.2f}°',
            0.5 * (vertices[i] + vertices[j]),
            xytext=offset,
            textcoords='offset points',
            ha=ha,
            va='center',
            color=c,
            weight='bold',
            fontsize=11,
        )
    for x, g, angle, color in zip((0.17, 0.5, 0.83), GROUPS, interior, COLORS):
        ax.text(
            x,
            -0.035,
            f'∠{g} {angle:.1f}°',
            transform=ax.transAxes,
            color=color,
            fontsize=10.5,
            weight='bold',
            ha='center',
            va='top',
        )
    print('Original geometry:', np.round(angles, 2), np.round(interior, 1))


def legend(fig, total):
    y = 1 - 0.35 / total
    fig.text(0.012, y, '按回答进度分段', weight='bold', fontsize=15, color=INK, va='center')
    for i, (group, title, color) in enumerate(zip(GROUPS, ('学生正答', '学生错答', '教师正答'), COLORS)):
        fig.text(
            0.18 + i * 0.118, y, f'{group}  {title}', weight='bold', fontsize=13, color=color, va='center'
        )
    fig.text(0.55, y, '★  全文均值原型', color=INK, fontsize=13, weight='bold', va='center')
    fig.text(0.69, y, '同色越深，局部叠加的 token 越多', color=SECONDARY, fontsize=12.5, va='center')


def draw_stages(fig, sample, limits, left, bottom, block):
    """Draw three categories by three progress intervals on the full-answer plane."""
    gap = 0.08
    cell = (block - 2 * gap) / 3
    width, height = fig.get_size_inches()
    for stage, label in enumerate(STAGES):
        x = left + stage * (cell + gap)
        fig.text(
            (x + cell / 2) / width,
            (bottom + block + 0.13) / height,
            label,
            ha='center',
            va='bottom',
            color=INK,
            fontsize=12,
            weight='bold',
        )
        for group in range(3):
            y = bottom + (2 - group) * (cell + gap)
            ax = fig.add_axes([x / width, y / height, cell / width, cell / height])
            draw_cloud(ax, sample, limits, group, stage)


def main():
    data = {name: cloud(name) for name in PANELS if name not in ARCHIVED}
    # Keep all extreme points within the common limits. All panels are 1:1.
    lo = np.min([d['xy'].min(0) for d in data.values()], axis=0)
    hi = np.max([d['xy'].max(0) for d in data.values()], axis=0)
    span = (hi - lo).max() + 3
    mid = (lo + hi) / 2
    limits = np.stack((mid - span / 2, mid + span / 2), axis=1)
    width, gap = 22.5, 0.32
    margin = 0.255
    overview = (width - 2 * margin + gap) / len(data)
    block = overview - gap
    size = (3 * block - 0.09) / 4
    mini = (size - 2 * 0.09) / 3
    bottom = 4.36
    stages_bottom = bottom + size + 0.95
    total = stages_bottom + block + 1.76
    fig = plt.figure(figsize=(width, total), facecolor='white')
    legend(fig, total)
    fig.text(0.012, (bottom + size + 0.47) / total, '完整回答', weight='bold', fontsize=15, color=INK)
    fig.text(
        0.105,
        (bottom + size + 0.47) / total,
        '三段合并，右侧小图按类别展示。分段图与全文图使用相同的投影平面和坐标范围。',
        color=SECONDARY,
        fontsize=11.5,
    )
    for i, (name, sample) in enumerate(data.items()):
        model, title = PANELS[name]
        left = margin + i * overview
        center = (left + (overview - gap) / 2) / width
        text = f'{model}   ·   {sample["questions"]} 题   ·   {len(sample["xy"]):,} token'
        fig.text(center, 1 - 0.94 / total, title, color=INK, weight='bold', fontsize=13.6, ha='center')
        fig.text(center, 1 - 1.25 / total, text, color=SECONDARY, fontsize=11.7, ha='center')
        draw_stages(fig, sample, limits, left, stages_bottom, block)
        fig.text(
            center,
            (bottom + size + 0.13) / total,
            title,
            color=INK,
            weight='bold',
            fontsize=12.6,
            ha='center',
        )
        ax = fig.add_axes([left / width, bottom / total, size / width, size / total])
        draw_cloud(ax, sample, limits)
        for group in range(3):
            x = left + size + 0.09
            y = bottom + (2 - group) * (mini + 0.09)
            ax = fig.add_axes([x / width, y / total, mini / width, mini / total])
            draw_cloud(ax, sample, limits, group)
    fig.text(0.012, 3.79 / total, '原实验的全文三角形', weight='bold', fontsize=14, color=INK)
    fig.text(
        0.151,
        3.79 / total,
        '五组共用 1∶1 比例尺     ·     边上标注原型夹角     ·     下方标注三内角     ·     方角表示与 90° 相差不超过 3°',
        color=SECONDARY,
        fontsize=11.5,
    )
    col = 4.23
    for i, (name, (title, sub)) in enumerate(PANELS.items()):
        left = margin + i * (col + 0.21)
        center = (left + col / 2) / width
        label = f'{title}  ·  {sub}' if name in ARCHIVED else f'{sub}  ·  {data[name]["questions"]} 题'
        fig.text(center, 3.25 / total, label, color=INK, weight='bold', fontsize=12.3, ha='center')
        ax = fig.add_axes([left / width, 0.94 / total, col / width, 1.88 / total])
        draw_detail(ax, ARCHIVED[name] if name in ARCHIVED else data[name]['angles'])
    fig.text(
        0.5,
        0.185 / total,
        '小图右下角为该图的 token 数。DeepSeek 两组未保存原始教师回答，仅展示原实验三角形。',
        color=SECONDARY,
        fontsize=11.3,
        ha='center',
    )
    out = ROOT / 'docs/figures/motivation_exact_triangles.png'
    fig.savefig(out, dpi=240)
    plt.close(fig)
    print('Saved:', out)


if __name__ == '__main__':
    main()

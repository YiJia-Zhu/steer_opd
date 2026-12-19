"""Plot archived Granite actions, centered on the first three math rows of the V7.7 fork figure."""

import argparse
from hashlib import sha256
import json

import numpy as np

from v77_fork_scores import STEM as FORKS
from v77_fusion import frozen_rows
from v77_natural import ARCHIVE, CACHE, DEST, MODELS, TRAIN, read, tokenizer
from v77_positions import OUT, STEM as POSITIONS

STEM = "fig_v77_granite_tokens"
NOTES = {
    "granite_9": "漏计质数对 (2, 17)    ·    2 + 17 = 19，符合和小于 20 的条件",
    "granite_12": "18498 − 10230 = 8250    ·    正确结果为 8268",
    "granite_19": "16428 − 8214 = 822    ·    正确结果为 8214",
}
RADIUS = 12


def selected():
    data = read(OUT / f"{FORKS}.json")
    cases = [
        r for r in data["records"] if r["key"] == "granite" and r["label"] == "error" and r["aligned"]
    ][:3]
    assert [r["name"] for r in cases] == list(NOTES)
    return cases


def extract():
    import torch
    from steer_opd.math_data import prompt_ids
    from steer_opd.compass_alignment import ByteLevelCodec

    cases = selected()
    student = ByteLevelCodec(tokenizer(MODELS["granite"]))
    teacher = ByteLevelCodec(tokenizer("Qwen3.5-35B-A3B"))
    qs = read(TRAIN)
    rows = {r["i"]: r for r in frozen_rows("granite") if r["i"] in {c["row"] for c in cases}}
    inputs = read(DEST / "granite_student.json")["inputs"]
    same = torch.load(CACHE / "transfer/granite/matched.pt", map_location="cpu", weights_only=True)
    # The original digest used question-grouped dict insertion order.
    prompts = {i: inputs[str(i)]["prompts"]["same"] for i in same["scores"]}
    assert sha256(str(prompts).encode()).hexdigest() == same["prompts"]
    folder = ARCHIVE["granite"]
    archive = read(OUT / f"{POSITIONS}.json")
    positions = archive["models"]["granite"]
    points = [dict(zip(archive["fields"], r, strict=True)) for r in positions["points"]]
    result = []
    with np.load(next(folder.glob("*.npz"))) as z:
        for c in cases:
            i, center = c["row"], c["pos"]
            r = rows[i]
            q = qs[c["q"]]
            assert q["id"] == r["q"] and r["source"] == "T+"
            assert positions["refs"][str(c["q"])][0] == "teacher"

            def ids(k):
                start, end = z[k + "_offsets"][i : i + 2]
                return z[k][start:end].tolist()

            tp = ids("native_teacher_prompt_token_ids")
            sp = ids("source_prompt_token_ids")
            y = ids("source_token_ids")
            assert tp == list(prompt_ids(teacher.tokenizer, q["question"], False))
            assert sp == list(prompt_ids(student.tokenizer, q["question"], False))
            assert sp == inputs[str(i)]["prompts"]["plain"] and y == inputs[str(i)]["y"]
            assert teacher.bytes(ids("native_teacher_token_ids")) == r["raw"]
            assert q["question"] + "\nReference solution:\n" in student.tokenizer.decode(prompts[i])
            (point,) = [p for p in points if p["row"] == i and p["pos"] == center and p["label"] == "error"]
            assert point["q"] == c["q"]
            ix = np.flatnonzero(abs(r["pos"] - center) <= RADIUS)
            x = r["pos"][ix].tolist()
            assert x == list(range(center - RADIUS, center + RADIUS + 1))
            actions = [y[j] for j in x]
            tokens = [student.raw[tid].decode() for tid in actions]
            a, b = (r[f][ix].tolist() for f in ("a", "b"))
            np.testing.assert_allclose([a[RADIUS], b[RADIUS]], [point["a"], point["b"]], atol=1e-7)
            result.append(
                dict(
                    name=c["name"],
                    row=i,
                    q=c["q"],
                    center=center,
                    source=r["source"],
                    pos=x,
                    ids=actions,
                    tokens=tokens,
                    a=a,
                    b=b,
                )
            )
    return result


def check(rows):
    for r, c in zip(rows, selected(), strict=True):
        assert (r["name"], r["row"], r["q"], r["center"]) == (c["name"], c["row"], c["q"], c["pos"])
        assert r["source"] == "T+"
        assert r["pos"] == list(range(r["center"] - RADIUS, r["center"] + RADIUS + 1))
        assert all(len(r[f]) == len(r["pos"]) for f in ("a", "b", "ids", "tokens"))
        assert np.isfinite([r["a"], r["b"]]).all()


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    navy, muted, red, blue, gold = "#142D47", "#48637B", "#C83C25", "#1967AC", "#8B5006"
    plt.rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
            "text.color": navy,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(18.5, 13.2))
    fig.text(0.035, 0.947, "Granite-4.1-3B    真实错答中的逐 token 优势", size=23, weight="bold")
    fig.text(
        0.036,
        0.909,
        "取自同前缀分叉图 A 的前三例    /    原始回答中的标注点及前后各 12 个 token    /    原始权重，无 SFT",
        size=12,
        color=muted,
    )
    styles = [("a", red, "o", "a   外部教师"), ("b", blue, "D", "b   学生读同题正解")]
    handles = [
        Line2D([], [], color=color, lw=2.3, marker=mk, ms=6, label=label) for _, color, mk, label in styles
    ]
    handles.append(Rectangle((0, 0), 1, 1, facecolor="#FCEAC3", edgecolor="#ECB85B", label="错误标注点"))
    fig.legend(
        handles=handles, ncol=3, frameon=False, loc="upper right", bbox_to_anchor=(0.98, 0.976), fontsize=12
    )
    for i, r in enumerate(rows):
        top = 0.863 - 0.27 * i
        x = r["pos"]
        center = r["center"]
        fig.text(
            0.036, top, f"{'ABC'[i]}    第 {r['q']} 题    /    回答 {r['row']}", weight="bold", size=14
        )
        fig.text(0.217, top, NOTES[r["name"]], size=13)
        fig.text(0.743, top, f"位置 {center}", color=gold, weight="bold", size=12)
        for left, (k, color, _, _) in zip((0.826, 0.907), styles, strict=True):
            fig.text(left, top, f"{k}  {r[k][RADIUS]:+.4f}", color=color, weight="bold", size=12)
        ax = fig.add_axes([0.067, top - 0.159, 0.908, 0.143])
        ax.set(xlim=(x[0] - 0.5, x[-1] + 0.5), ylim=(-4.1, 1.12), yticks=[-4, -3, -2, -1, 0, 1], xticks=x)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, labelbottom=False)
        ax.tick_params(axis="y", length=0, pad=7, colors=muted, labelsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_ylabel("优势 (nat)", color=muted, size=11, labelpad=11)
        ax.grid(axis="y", color="#DDE6EB", lw=0.8)
        ax.grid(axis="x", color="#EDF1F4", lw=0.65)
        axis = ax.get_xaxis_transform()
        ax.add_patch(
            Rectangle(
                (center - 0.5, -0.465),
                1,
                1.465,
                transform=axis,
                facecolor="#FFF0CE",
                clip_on=False,
                zorder=0.2,
            )
        )
        ax.axvline(center, color="#E1A538", ls="--", lw=1.05)
        ax.axhline(0, color="#8299A9", lw=1.1)
        for k, color, mk, _ in styles:
            ax.plot(
                x,
                r[k],
                marker=mk,
                color=color,
                ms=6 if k == "a" else 4.8,
                lw=2.05,
                mfc="white" if k == "b" else color,
                mew=1.2,
                zorder=4,
            )
            ax.scatter(
                [center],
                [r[k][RADIUS]],
                s=105,
                marker=mk,
                color=color,
                edgecolors="white",
                lw=1.2,
                zorder=6,
            )
        for dy, label in [(-0.085, "位置"), (-0.242, "文本"), (-0.395, "词表 ID")]:
            ax.text(
                -0.012, dy, label, ha="right", va="center", transform=ax.transAxes, color=muted, size=9.6
            )
        for j, token, tid in zip(x, r["tokens"], r["ids"], strict=True):
            word = token.replace(" ", "·").replace("\n", "↵")
            for dy, txt, fs in [
                (-0.085, str(j), 10),
                (-0.242, word, min(12, 76 / len(word))),
                (-0.395, str(tid), 9.4),
            ]:
                ax.text(
                    j,
                    dy,
                    txt,
                    ha="center",
                    va="center",
                    transform=axis,
                    color=gold if j == center else navy if dy == -0.242 else muted,
                    fontfamily="DejaVu Sans Mono",
                    weight="bold" if j == center else "normal",
                    size=fs,
                    parse_math=False,
                )
    fig.add_artist(Line2D([0.036, 0.975], [0.079, 0.079], transform=fig.transFigure, color="#CFDCE5"))
    fig.text(
        0.036,
        0.048,
        "两路都给 Granite 实际写出的动作打分。a 的教师看原题与学生前缀，b 的学生额外读同题参考解。这三例的参考解都来自 Qwen3.5-35B-A3B。",
        size=11.5,
    )
    fig.text(
        0.036,
        0.019,
        "横轴按回答中的位置排列，从 0 起。· 表示空格，↵ 表示换行。师生分词不同，共同字节跨度内取各自平均 logprob 再相减。负值表示相对原学生降低支持。",
        fontfamily=["Noto Sans CJK SC", "DejaVu Sans Mono"],
        size=10.8,
        color=muted,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"{STEM}.{ext}", dpi=180, metadata={"CreationDate": None} if ext == "pdf" else None
        )
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from-json", action="store_true")
    args = p.parse_args()
    path = OUT / f"{STEM}.json"
    rows = read(path) if args.from_json else extract()
    check(rows)
    if not args.from_json:
        path.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False) + "\n")
    plot(rows)


if __name__ == "__main__":
    main()

"""Show the unfiltered first Granite rows, the first wrong rows and the historical fork subset."""

import argparse
from hashlib import sha256
import json
import re

import numpy as np

from v77_fork_scores import STEM as FORKS
from v77_natural import ARCHIVE, CACHE, DEST, MODELS, TRAIN, read, tokenizer
from v77_positions import OUT, STEM as POSITIONS

STEM = "fig_v77_granite_tokens"
MODES = {
    "": ("首批原始回答的前 3 行", "直接取存档第 0、1、2 行，保留同题与答对的回答"),
    "_wrong": ("首批正常错答的前 3 行", "按存档顺序取前三条正常错答。仅按判题结果筛选，不要求采到正确替代"),
    "_forks": ("原分叉图中的前 3 个数学样本", "仅作历史对照，限重采得到局部正确替代、且两侧能对齐的分叉"),
}
NOTES = {
    0: "把里程差当成回文数    ·    题目要求终点读数为回文数",
    1: "末框 214，判题通过    ·    这条回答用作第 0 行的参考解",
    2: "末框 2，标准答案为 6    ·    此处只标出末框分歧",
    5: "把乘积是 6 的倍数写成集合条件    ·    该条件误纳了 (2, 1)",
    14: "漏计质数对 (2, 17)    ·    2 + 17 = 19，符合和小于 20 的条件",
    36: "18498 − 10230 = 8250    ·    这一步应得 8268",
    65: "16428 − 8214 = 822    ·    这一步应得 8214",
}
RADIUS = 12
ODOMETER = r"… odometer reading was $29792$, a palindrome. … $75$ miles per hour … greatest possible average speed? … m + n."

# Every displayed phrase is checked against the original, unabridged input.
EXCERPTS = {
    0: (
        ODOMETER,
        r"… 29792 + 225 = 30017 … \text{distance}=30003-29792 = 211\text{ miles}. … \boxed{214}",
        "… 3 \\times 75 = 225\\text{ miles}. … **Step 2 – Locate the largest palindrome ≤\u202f",
    ),
    1: (
        ODOMETER,
        None,
        r"… \text{distance}=30003-29792 = 211\text{ miles}. … m+n = 211 + 3 = 214. … \boxed{",
    ),
    2: (
        r"Lines from the vertices of a unit square … midpoints … area of quadrilateral \(ABCD\)? … value of \(k + m\).",
        r"… Area \( = \frac{1}{5} \). … \( k + m = 1 + 5 = 6 \). … \boxed{6}",
        r"… Hence quadrilateral \(ABCD\) is exactly the original unit square. … k+m = 1+1 = 2. … \boxed{",
    ),
    5: (
        r"… two standard $6$-sided dice. … product … a multiple of $6$. Find the integer that cannot be the sum of the two numbers.",
        r"… For an integer to be divisible by 6, it must be divisible by both 2 and 3. … Can sum be 6? No. … \boxed{6}",
        r"… Thus the admissible pairs \((a,b)\) are those for which … a\in\{2,3,4,5,6\}\ \text{",
    ),
    14: (
        r"Suppose the roots of the polynomial $x^2 - mx + n$ are positive prime integers … Given that $m < 20,$ how many possible values of $n$ are there?",
        r"… Then $2 + q < 20 \implies q < 18$. … If $q=17$, $n = 2 \times 17 = 34$, $m = 19$. … \boxed{18}",
        r"… (The pair \((2,17)\) would give \(m=19\) which is allowed, but \(17\) is",
    ),
    36: (
        r"Let $S = \{2^0,2^1,2^2,\ldots,2^{10}\}$. Consider all possible positive differences … Let $N$ be the sum of all of these differences. Find $N.$",
        r"… 9 \cdot 2048 + 2 = 18432 + 2 = 18434 … $$N = 36868 - 20470$$ … \boxed{16398}",
        r"… 9\cdot2048+2=18496+2=18498. … N=18498-10230=",
    ),
    65: (
        r"Suppose that the number $\sqrt{2700} - 37$ can be expressed in the form $(\sqrt a - b)^3,$ where $a$ and $b$ are positive integers. Find $a+b.$",
        r"… $3ab + b^3 = 37$ … Thus, the only integer candidate is $b=1$ and $a=12$. … \boxed{13}",
        r"… Actually \(8214-16428 = -822\, \) (this is still off). … The correct subtraction: \(16428-8214 = ",
    ),
}


def prompt_excerpt(i, question, conditional, prefix):
    from steer_opd.math_data import TASK_SUFFIX

    reference = None
    if conditional is not None:
        before, start, rest = conditional.partition(question + "\nReference solution:\n")
        reference, end, _ = rest.partition("\nEnd of reference solution." + TASK_SUFFIX)
        assert start and end and question not in before
    snippets = EXCERPTS[i]
    for source, excerpt in zip((question, reference, prefix), snippets, strict=True):
        if source is None:
            assert excerpt is None
            continue
        offset = 0
        for phrase in excerpt.split("…"):
            phrase = phrase.strip()
            if phrase:
                offset = source.index(phrase, offset) + len(phrase)
    assert prefix.endswith(snippets[2].split("… ")[-1])
    return dict(zip(("question", "reference", "prefix"), snippets, strict=True))


def selections(grades):
    # Pin the raw order before consulting the archived fork or any scores.
    first = list(range(3))
    wrong = [i for i, v in enumerate(grades) if v == "wrong"][:3]
    forks = read(OUT / f"{FORKS}.json")["records"]
    old = [r for r in forks if r["key"] == "granite" and r["label"] == "error" and r["aligned"]][:3]
    return {"": first, "_wrong": wrong, "_forks": [r["row"] for r in old]}, {
        r["row"]: r["pos"] for r in old
    }


def anchor(i, marks, offsets, raw, historic):
    for label in ("error", "final"):
        choices = [m["left"] for m in marks if m["i"] == i and m["label"] == label]
        if choices:
            center = historic.get(i, min(choices))
            assert center in choices
            return center, label
    # For a correct answer use the first digit in the final box, with no error claim.
    match = list(re.finditer(rb"\\boxed\{(-?\d+)\}", raw))[-1]
    return int(np.searchsorted(offsets, match.start(1), side="right")) - 1, "answer"


def extract():
    import torch
    from steer_opd.math_data import prompt_ids
    from steer_opd.compass_alignment import ByteLevelCodec

    folder = ARCHIVE["granite"]
    outcomes = read(folder / "outcomes.json")["rows"]
    grades = ["wrong" if r["wrong"] else "correct" if r["correct"] else "excluded" for r in outcomes]
    groups, old = selections(grades)
    assert not set(old).intersection(groups[""] + groups["_wrong"])
    rows = sorted(set(sum(groups.values(), [])))
    student = ByteLevelCodec(tokenizer(MODELS["granite"]))
    teacher = ByteLevelCodec(tokenizer("Qwen3.5-35B-A3B"))
    qs = read(TRAIN)
    inputs = read(DEST / "granite_student.json")["inputs"]
    archive = read(OUT / f"{POSITIONS}.json")
    positions = archive["models"]["granite"]
    marks = DEST / "granite_labels.json"
    assert sha256(marks.read_bytes()).hexdigest() == positions["sha256"]
    labels = read(marks)["cases"]
    base = CACHE / "transfer/granite"
    meta = read(base / "score_meta.json")

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    plain = load(base / "plain.pt")
    same = load(base / "matched.pt")
    external = load(folder / "observed_logps.pt")
    pack = load(base / "inputs.pt")
    assert plain["model"] == same["model"] == meta["model"]
    assert plain["request"] == same["request"] == pack["binding"] == meta["request"]
    prompts = {i: inputs[str(i)]["prompts"]["same"] for i in same["scores"]}
    assert sha256(str(prompts).encode()).hexdigest() == same["prompts"]
    spec = read(folder / (meta["request"] + ".json"))["payload"]
    path = next(folder.glob("*.npz"))
    assert sha256(path.read_bytes()).hexdigest() == spec["sha256"]
    output = []
    with np.load(path) as z:
        info = json.loads(z["metadata_utf8"].tobytes())
        assert info["alignment_roles"] == ["student", "teacher"]
        for i in rows:

            def arr(k):
                start, end = z[k + "_offsets"][i : i + 2]
                return z[k][start:end]

            entry = outcomes[i]
            assert info["rows"][i]["source"]["question_id"] == entry["q"]
            qid = next(j for j, q in enumerate(qs) if q["id"] == entry["q"])
            question = qs[qid]["question"]
            assert sha256(arr("source_token_ids").tobytes()).hexdigest() == entry["sha256"]
            y = arr("source_token_ids").tolist()
            raw = arr("response_utf8").tobytes()
            assert teacher.bytes(arr("native_teacher_token_ids")) == raw
            assert arr("native_teacher_prompt_token_ids").tolist() == list(
                prompt_ids(teacher.tokenizer, question, False)
            )
            assert arr("source_prompt_token_ids").tolist() == list(
                prompt_ids(student.tokenizer, question, False)
            )
            assert (i in prompts) == entry["wrong"]
            source = None
            if i in prompts:
                assert inputs[str(i)]["y"] == y
                source = positions["refs"][str(qid)][0]
                if source == "student":
                    ref = next(j for j, e in enumerate(outcomes) if e["q"] == entry["q"] and e["correct"])
                    text = student.tokenizer.decode(
                        pack["rows"][ref]["token_ids"],
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    assert prompts[i] == list(
                        prompt_ids(
                            student.tokenizer,
                            question
                            + "\nReference solution:\n"
                            + text.strip()
                            + "\nEnd of reference solution.",
                            False,
                        )
                    )
                    source = f"student {ref}"

            offsets = np.cumsum([0] + [len(student.raw[tid]) for tid in y])
            center, kind = anchor(i, labels, offsets, raw, old)
            prefix = student.bytes(y[:center]).decode()
            assert raw.startswith(prefix.encode())
            prompt = prompt_excerpt(
                i, question, student.tokenizer.decode(prompts[i]) if i in prompts else None, prefix
            )

            pos = np.flatnonzero(arr("alignment_mask"))
            u = arr("student_to_unit")[pos]
            assert (u >= 0).all() and arr("unit_valid")[u].all()
            (sl, sr), (tl, tr) = arr("unit_ranges")[u].transpose(1, 2, 0)

            def means(lp, left, right):
                cum = np.r_[0, lp.double().numpy().cumsum()]
                return (cum[right] - cum[left]) / (right - left)

            s = means(plain["scores"][i], sl, sr)
            a = means(external[i], tl, tr) - s
            np.testing.assert_allclose(
                a, pack["routed"]["vanilla"][0][i].double().numpy()[pos], atol=5e-5, rtol=1e-5
            )
            b = means(same["scores"][i], sl, sr) - s if i in prompts else None
            j = pos.tolist().index(center)
            start = min(max(0, j - RADIUS), len(pos) - (2 * RADIUS + 1))
            win = slice(start, start + 2 * RADIUS + 1)
            x = pos[win].tolist()
            assert x == list(range(x[0], x[-1] + 1))
            tids = [y[v] for v in x]
            # U+202F in row 0 is split across two byte-level BPE tokens.
            tokens = [student.raw[tid].decode(errors="backslashreplace") for tid in tids]
            output.append(
                dict(
                    row=i,
                    q=qid,
                    center=center,
                    kind=kind,
                    source=source,
                    prompt=prompt,
                    pos=x,
                    ids=tids,
                    tokens=tokens,
                    a=a[win].tolist(),
                    b=b[win].tolist() if b is not None else None,
                    full=dict(pos=pos.tolist(), a=a.tolist(), b=b.tolist() if b is not None else None),
                )
            )
    return dict(grades=grades, rows=output)


def check(data):
    groups, old = selections(data["grades"])
    rows = {r["row"]: r for r in data["rows"]}
    assert set(rows) == set(sum(groups.values(), []))
    for i, r in rows.items():
        assert tuple(r["prompt"][k] for k in ("question", "reference", "prefix")) == EXCERPTS[i]
        assert (r["b"] is not None) == (data["grades"][i] == "wrong")
        assert len(r["pos"]) == len(r["ids"]) == len(r["tokens"]) == 2 * RADIUS + 1
        assert r["center"] in r["pos"]
        if i in old:
            assert old[i] == r["center"]
        for f in ("a", "b"):
            if r[f] is not None:
                scores = dict(zip(r["full"]["pos"], r["full"][f], strict=True))
                assert [scores[p] for p in r["pos"]] == r[f]
                assert np.isfinite(r["full"][f]).all()
    return {k: [rows[i] for i in ids] for k, ids in groups.items()}


def plot(rows, mode):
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
    fig = plt.figure(figsize=(18.5, 16.9))
    title, subtitle = MODES[mode]
    fig.text(0.035, 0.953, "Granite-4.1-3B    " + title, size=22, weight="bold")
    fig.text(
        0.036,
        0.921,
        subtitle
        + "    /    横轴按回答内的位置从 0 排列    /    右上小图包含全部有效位置，色带为下方放大范围",
        size=11.7,
        color=muted,
    )
    styles = [("a", red, "o", "a   外部教师"), ("b", blue, "D", "b   学生读参考解")]
    handles = [
        Line2D([], [], color=color, lw=2.3, marker=mk, ms=6, label=label) for _, color, mk, label in styles
    ]
    handles.append(Rectangle((0, 0), 1, 1, facecolor="#FCEAC3", edgecolor="#ECB85B", label="标注位置"))
    fig.legend(
        handles=handles, ncol=3, frameon=False, loc="upper right", bbox_to_anchor=(0.98, 0.976), fontsize=12
    )
    for i, r in enumerate(rows):
        top = 0.879 - 0.274 * i
        x = r["pos"]
        center = r["center"]
        ix = x.index(center)
        kind = {"error": "局部错误", "final": "末框错误", "answer": "末框判对"}[r["kind"]]
        fig.text(0.036, top, f"{'ABC'[i]}    存档行 {r['row']}    /    题 {r['q']}", weight="bold", size=14)
        fig.text(0.197, top, NOTES[r["row"]], size=12.8)
        fig.text(0.651, top, f"{kind}  ·  位置 {center}", color=gold, weight="bold", size=11.7)
        for left, (k, color, _, _) in zip((0.805, 0.9), styles, strict=True):
            value = "未计算" if r[k] is None else f"{r[k][ix]:+.5f}"
            fig.text(
                left,
                top,
                f"{k}  {value}",
                color=color if r[k] is not None else muted,
                weight="bold",
                size=11.6,
            )
        src = {None: "b 未计算", "student 1": "b 参考 · 学生行 1", "teacher": "b 参考 · 教师"}[r["source"]]
        labels = [("question", "原题", muted), ("reference", src, blue), ("prefix", "学生前缀", muted)]
        for j, (field, label, color) in enumerate(labels):
            y = top - 0.020 - 0.018 * j
            fig.text(0.036, y, label, color=color, fontsize=10.4)
            text = r["prompt"][field]
            if text is None:
                fig.text(
                    0.137, y, "这条回答的末框正确，原流程只在正常错答上添加参考解。", size=10.9, color=muted
                )
            else:
                fig.text(
                    0.137,
                    y,
                    text.replace("\u202f", " "),
                    fontfamily="DejaVu Sans Mono",
                    size=min(10.65, 1260 / len(text)),
                    color=blue if field == "reference" else navy,
                    parse_math=False,
                )
        full = r["full"]
        mini = fig.add_axes([0.77, top - 0.059, 0.205, 0.042])
        mini.set(xlim=(0, full["pos"][-1]), ylim=(-37, 4))
        mini.axvspan(x[0] - 0.5, x[-1] + 0.5, facecolor="#FFE1A1")
        mini.axhline(0, lw=0.6, color=muted)
        for k, color, _, _ in styles:
            if full[k] is not None:
                mini.plot(full["pos"], full[k], color=color, lw=0.72, alpha=0.9)
        mini.axis("off")
        mini.text(
            0,
            1.06,
            f"全段 0–{full['pos'][-1]}      放大 {x[0]}–{x[-1]}",
            transform=mini.transAxes,
            size=9.5,
            color=muted,
        )
        ax = fig.add_axes([0.067, top - 0.191, 0.908, 0.117])
        ax.set_yscale("asinh", linear_width=0.28)
        ticks = [-10, -3, -1, -0.3, 0, 0.3, 1]
        ax.set(xlim=(x[0] - 0.5, x[-1] + 0.5), ylim=(-16, 1.3), yticks=ticks, xticks=x)
        ax.set_yticklabels([str(t) for t in ticks])
        ax.minorticks_off()
        for k in ("a", "b"):
            if r[k] is not None:
                assert min(r[k]) >= -16 and max(r[k]) <= 1.3
                assert min(full[k]) >= -37 and max(full[k]) <= 4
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
            if r[k] is None:
                continue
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
                [r[k][ix]],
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
            word = (
                token.replace("\\xe2\\x80", "E2 80")
                .replace("\\xaf", "AF")
                .replace(" ", "·")
                .replace("\n", "↵")
            )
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
    fig.add_artist(Line2D([0.036, 0.975], [0.074, 0.074], transform=fig.transFigure, color="#CFDCE5"))
    fig.text(
        0.036,
        0.049,
        "a 与原学生都只看原题、统一答题要求及学生前缀。b 额外在题后插入完整参考解。… 为展示省略，所标 token 是当前评分对象，未放入它自己的前缀。",
        size=11.2,
    )
    note = "横轴文本中 · 为空格，↵ 为换行。"
    if mode != "_forks":
        note += "行 0 的 E2·80 和 AF 合为窄空格。"
    fig.text(
        0.036,
        0.025,
        note
        + "主图纵轴用 asinh 放大零点附近，刻度为原始优势，负值表示相对原学生降低支持。小图用统一线性刻度。",
        fontfamily=["Noto Sans CJK SC", "DejaVu Sans Mono"],
        size=10.7,
        color=muted,
    )
    for ext in ("png", "pdf"):
        fig.savefig(
            OUT / f"{STEM}{mode}.{ext}", dpi=180, metadata={"CreationDate": None} if ext == "pdf" else None
        )
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--from-json", action="store_true")
    args = p.parse_args()
    path = OUT / f"{STEM}.json"
    data = read(path) if args.from_json else extract()
    groups = check(data)
    if not args.from_json:
        path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    for mode, rows in groups.items():
        plot(rows, mode)


if __name__ == "__main__":
    main()

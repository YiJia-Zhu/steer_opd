"""Frozen local counterfactuals on the 28 mixed-outcome P1 questions.

Each tuple identifies the literal student span, a local repair, and a
checkable justification. Corrections are analyst-written, not samples.
"""

import json
import os
from pathlib import Path
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / os.getenv("SPHVMF_P1_OUTPUT", "outputs/step_6_summary/dapo_v1/sphvmf_p1")
OUT = ROOT / os.getenv("FORK_OUTPUT", "outputs/step_6_summary/dapo_v1/sphvmf_forks")
DIAG = ROOT / "data/opd/dapo_diag_n1024_v1/questions_source.json"

# Index in DAPO diagnostic set, category, actual, corrected, justification.
CASES = [
    (
        0,
        "model",
        r"$ C = (x, 0) $, since $ D $ is the midpoint of $ BC $",
        r"$ C = (20-x, 0) $, since $ D $ is not the midpoint of $ BC $",
        "BD+DC=20，AB 与 AC 不等。下段学生自己否定中点假设。",
    ),
    (
        5,
        "cases",
        "r_1 = 3 $. So, 1 outcome.",
        "r_1 = 3 $. So, 216 outcomes.",
        "样本空间是四次掷骰，首掷为 3 后还有 6³ 个后缀。",
    ),
    (
        10,
        "equation",
        r"n \times 10^{n-1} \times 4.5 $",
        r"n \times 10^{n-1} \times 45 $",
        "每一位每个数字出现 10^(n−1) 次，0 到 9 的和为 45。",
    ),
    (
        13,
        "compute",
        r"3713 = 553 \times 6 + 401",
        r"3713 = 553 \times 6 + 395",
        "3713−3318=395。",
    ),
    (
        15,
        "model",
        r"2r\sin(30^\circ)) = (-2\sqrt{3}, 2)$",
        r"-2r\sin(30^\circ)) = (-2\sqrt{3}, -2)$",
        "A 的纵坐标是 4，重心为原点，B 和 C 的纵坐标均为 −2。",
    ),
    (
        19,
        "cases",
        "However, this is not possible due to the adjacency and opposite constraints.",
        "However, this is possible under the adjacency and opposite constraints.",
        "L1、R2、L3、R4 是一个合法安排。",
    ),
    (
        22,
        "model",
        "- Vertical sides (between the two rows)",
        "- Parallel sides of equal slope (vertical or slanted) between rows",
        "若列举两条水平线上可能的平行边，斜边也能平行，斜平行四边形是反例。最终题目要把这些都排除。",
    ),
    (
        24,
        "model",
        r"Note that $P_0$ is not in any triangle that is labeled $\triangle_i$ for $i = 1, \ldots, 7$.",
        r"Note that $P_0$ is in four triangles labeled $\triangle_i$ for $i = 1, \ldots, 7$.",
        "前四个三角形均含 P0，未要求与 P0 配对不代表不含 P0。",
    ),
    (
        25,
        "model",
        "- B = 3\n- C = 4",
        "- B = 39\n- C = 44",
        "早先写 digits 有歧义。到此处明确把两个字段按首位读取。",
    ),
    (
        26,
        "cases",
        r"We have 4 digits in total: $ x + y + z = 4 $",
        r"We have 4 digits in total: $ x + y + z \leq 4 $",
        "1 未计入 x,y,z，反例 1488 的乘积为 256。",
    ),
    (
        35,
        "equation",
        r"The sum of absolute values is not directly related to $ Q(1) $ or $ Q(-1) $",
        r"The sum of absolute values is exactly equal to $ Q(-1) $",
        "各 k 为奇数，Q(−x) 各系数非负，故 Q(−1) 即绝对值之和。",
    ),
    (
        36,
        "model",
        r"N = 2 \cdot 9^{11} +",
        r"N = 2 \cdot 9^{10} +",
        "27006000052 共 11 位，最高次幂 10。仅截取等式的第一项。",
    ),
    (
        40,
        "cases",
        r"但由于 $a < 5$，所以 $a \in (-1, 5)$。",
        r"但由于还要满足 $f(4)<0$，所以 $a \in (3, 5)$。",
        "a<5 时递增，要保证所有 t 都小于零，须检验最大值 f(4)，a=0 即反例。",
    ),
    (
        45,
        "cases",
        r"- $ n \equiv 8 \pmod{337} $",
        r"- $ n \equiv 8^j\pmod{337}\text{ for some }0\leq j<7 $",
        "8 的阶是 7，它的七个幂都要检查，79 也符合且小于 1693。",
    ),
    (
        48,
        "model",
        r"Similarly, the angle $\angle CMD$ is the angle between $CM$ and the horizontal",
        r"Similarly, the angle $\angle CMD$ is the angle between $CM$ and $DM$",
        "角 CMD 的两条射线是 MC 和 MD，MD 不水平。",
    ),
    (
        52,
        "cases",
        r"\left\lfloor \frac{99 - (-q)}{11} \right\rfloor + 1 = \left\lfloor \frac{99 + q}{11} \right\rfloor + 1",
        r"\left\lfloor \frac{99 - (-q\bmod 11)}{11} \right\rfloor + 1",
        "必须从最小非负余数起计，q=100 时余数 10，仅 9 个。",
    ),
    (
        61,
        "compute",
        r"14^2 &\equiv 196 \equiv 11",
        r"14^2 &\equiv 196 \equiv 6",
        "196−19×10=6。",
    ),
    (
        63,
        "equation",
        r"- 3 \sin 114^\circ + \sin 18^\circ",
        r"- 3 \sin 114^\circ - \sin 18^\circ",
        "sin342°=−sin18°，外层减号使括号中的正项变负。",
    ),
    (
        79,
        "equation",
        r"\frac{1}{2^j} = \frac{1}{2^{k+1}} $",
        r"\frac{1}{2^j} = \frac{1}{2^{k}} $",
        "无穷几何级数的和是首项的两倍。",
    ),
    (
        80,
        "model",
        "the number of valid sets is the number of 6-element subsets of {0,1,...,9} that contain 7.",
        "the number of valid sets is the number of 6-element multisets of {0,1,...,9} that contain 7.",
        "题目未要求六位互异，777777 可取。按题集答案允许重复。",
    ),
    (
        81,
        "model",
        r"如果我们从左到右依次计算 $2 * 3 * 4 * \cdots * 21$，那么可以将每一步的运算转化为：",
        r"如果我们从左到右依次计算 $2 * 3 * 4 * \cdots * 21$，那么不能将每一步的运算转化为：",
        "此处按实数域理解，实反双曲正切在 2 到 21 均无定义。下文学生也发现问题。",
    ),
    (
        84,
        "model",
        "质数之间通常互质，但不是所有质数都互质（比如 2 和 3 互质，但 2 和 4 不互质）。",
        "不同质数之间一定互质（比如 2 和 3 互质，而 4 不是质数）。",
        "不同质数没有共同素因子。",
    ),
    (
        91,
        "model",
        "with adjacent cells differing by 1.",
        "with consecutive numbers occupying adjacent cells.",
        "前件与后件颠倒。网格内点有四个邻格，至多两个编号相差一。",
    ),
    (
        108,
        "cases",
        r"Then $x < y < 0$ (since $b > c > a$ and $b > 0$).",
        r"Then $x < y < 1$ if $b > 0$, and $x > y > 1$ if $b < 0$.",
        "b 可负，且 b=3,c=2,a=1 时 y>0。",
    ),
    (
        109,
        "compute",
        r"& -1 & 17 & -15 & 16",
        r"& -1 & 17 & -15 & 15",
        "综合除法最后的乘积为 (−15)(−1)=15，下段学生主动复查。",
    ),
    (
        110,
        "model",
        'this is "16:30".',
        'this is "04:30".',
        "要求 AM/PM 的十二小时制，下午四点钟的小时字段为 04。",
    ),
    (
        118,
        "cases",
        r"Note that $ \frac{n(n-1)}{2} \equiv 0 \mod n $, because $ n $ divides $ n(n-1) $.",
        r"Note that $ \frac{n(n-1)}{2} \equiv 0 \mod n $ only for odd $ n $. For even $ n $ the residue is $ n/2 $.",
        "n=4 时 6 模 4 为 2。",
    ),
    (
        126,
        "model",
        r"**Vertex 2:** Intersection of $ x = 0 $ and $ 3x + y = 300 $: (0, 300)",
        r"**Vertex 2:** Intersection of $ x = 0 $ and $ x + 2y = 300 $: (0, 150)",
        "(0,300) 违反 x+2y≤300，可行域纵轴顶点为 (0,150)。",
    ),
]

EXTRA = [
    (
        0,
        "model",
        "Let the directrix be the line $ y = k $.",
        "Let the directrix be the line $ y = mx+k $.",
        "B、C 到准线距离分别为 23、27，水平准线会使两距离相等。",
    ),
    (
        5,
        "cases",
        "The only valid sequence is (1,1,1,1). So, 1 outcome.",
        "There is no valid sequence. So, 0 outcomes.",
        "四掷和至少为 4。",
    ),
    (
        26,
        "model",
        "Digits: 4 twos and 0 fours and 0 eights.",
        "Digits: 0 twos and 4 fours and 0 eights.",
        "(x,y,z)=(0,4,0) 表示四个 4。",
    ),
    (
        81,
        "compute",
        r"= \frac{\frac{71}{10}}{1 + \frac{77}{10}}",
        r"= \frac{\frac{81}{10}}{1 + \frac{77}{10}}",
        "11/10+7=81/10。",
    ),
]
# Conditions whose isolated wording, partial expression or relevance is debatable.
SENSITIVE = {5, 19, 22, 24, 35, 36, 40, 45, 80, 81, 84, 91, 110}


def build():
    qs = json.loads(DIAG.read_text())[:128]
    pairs = json.loads((P1 / "pairs.json").read_text())["natural"]
    bad = {
        r["id"]: r["seed"]
        for r in pairs
        if r["kind"] == "natural" and r["observed"] != r["correct"]
    }
    answers = {
        (r["id"], r["seed"]): r["text"]
        for r in json.loads((P1 / "student.json").read_text())["rows"]
    }
    assert len(CASES) == len(bad) == len({i for i, *_ in CASES})
    rows = []
    for j, (i, category, wrong, good, reason) in enumerate(CASES + EXTRA):
        q = qs[i]
        key = q["id"]
        seed = bad[key]
        text = answers[key, seed]

        assert wrong != good, (i, text.count(wrong), wrong)
        start = text.index(wrong)
        rows.append(
            dict(
                index=i,
                id=key,
                batch=i // 32,
                seed=seed,
                category=category,
                primary=j < len(CASES),
                sensitive=i in SENSITIVE,
                question=q["question"],
                prefix=text[:start],
                wrong=wrong,
                good=good,
                reason=reason,
                after=text[start + len(wrong) :][:140],
            )
        )
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    content = json.dumps(build(), ensure_ascii=False, indent=2).encode()
    path = OUT / "cases.json"
    if path.exists():
        assert path.read_bytes() == content
    else:
        path.write_bytes(content)
    print(len(CASES), len(EXTRA), sha256(content).hexdigest())


def split_tokens(x, y):
    i = 0
    while i < min(len(x), len(y)) and x[i] == y[i]:
        i += 1
    assert i < min(len(x), len(y))
    return x[:i], x[i:], y[i:]


def inputs(r, enc):
    prefix = r["prefix"]
    original = enc(prefix + r["wrong"] + r["after"])
    for n in range(len(r["after"]) + 1):
        extra = r["after"][:n]
        good = enc(prefix + r["good"] + extra)
        bad = enc(prefix + r["wrong"] + extra)
        if original[: len(bad)] == bad:
            break
    assert n <= 6, (r["index"], n)
    pre, g, b = split_tokens(good, bad)
    assert pre + b == original[: len(bad)]
    yield "branch", pre, g, b

    def label(name, text, a, b):
        seq = enc(text)
        options = [enc(text + x) for x in (a, b)]
        assert all(x[:-1] == seq for x in options), (a, b, options[0][-3:])
        return name, seq, [options[0][-1]], [options[1][-1]]

    # For choice and checking only, truncate at the start of the annotated
    # span. An assistant-side probe is inserted without modifying the user.
    for order in ("AB", "BA"):
        a, b = (r["good"], r["wrong"]) if order == "AB" else (r["wrong"], r["good"])
        text = (
            prefix
            + "\n\nWhich continuation is mathematically valid here?\nA: "
            + a
            + "\nB: "
            + b
            + "\nAnswer:"
        )
        yield label(order, text, " " + order[0], " " + order[1])
    for kind in ("good", "wrong"):
        text = (
            prefix
            + r[kind]
            + "\n\nQuick check: Is the last step mathematically valid? Answer yes or no:"
        )
        yield label("check_" + kind, text, " Yes", " No")

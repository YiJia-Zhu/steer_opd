"""Text-only annotations on real wrong responses, with no access to model scores.

Each tuple selects the first action touching the text after the vertical bar.
The explanation concerns that local step, not the whole chain or causality.
"""

from fractions import Fraction
import re


MANUAL = {
    "olmo": [
        (4, "error", "E \\leq 29792 + 225 = |29917", "The upper bound is 30017."),
        (6, "error", "N \\leq 29792 + 225 = |29917", "The upper bound is 30017."),
        (
            72,
            "error",
            "Therefore:\n\n\\[\n2r = |7",
            "Horizontal separation differs from center distance at unequal heights.",
        ),
        (74, "error", "centers must be 2r apart, so 2r = |7", "Different holes imply different heights."),
        (75, "error", "So,\n\n\\[\n2r = |7", "The spheres sit at different heights."),
        (
            76,
            "error",
            "We have a |tetrahedron",
            "The base has four vertices and a fifth point is the apex.",
        ),
        (78, "error", "Given a |tetrahedron", "The object is a quadrangular pyramid."),
        (79, "error", "We have a |tetrahedron", "A tetrahedron omits one of the given vertices."),
        (111, "error", "E_5 = |52", "The alternating count of length five for this orientation is 16."),
        (
            119,
            "error",
            "Given an |arithmetic geometric sequence",
            "The stated sequence is geometric. The subsequent arithmetic progression fails this.",
        ),
        (4, "valid", "the form is **2 9 c |9 2", "Palindrome with first two digits 2,9."),
        (28, "valid", "We can factor out an |8", "8 divides both 16 and 8."),
        (31, "valid", r"2^4 \cdot 2^{0.5} = |16 \sqrt{2}", "Correct power of two."),
        (
            53,
            "valid",
            "floor(54/49)=1, so total |8",
            "Legendre's formula for the power of 7 in 54 factorial.",
        ),
        (
            83,
            "valid",
            "the union will be the |Minkowski sum of the lens",
            "Eligible centers form the intersection of two unit disks.",
        ),
        (
            19,
            "repair",
            "However, the condition is |not that *all*",
            "Recognizes that only one zero needs unit modulus.",
        ),
        (
            59,
            "repair",
            "Thus term is 2*(1/4) - 1/2 = 0.5 -0.5=|0",
            "Replaces the earlier n=8 contribution of 5.5 by zero.",
        ),
        (79, "attempt", "Wait, no, a tetrahedron has |four vertices", "The next step still discards D."),
    ],
    "deepseek": [
        (20, "error", "shared between the two bases, so |3 vertices", "The bases have disjoint vertices."),
        (20, "repair", "a triangular prism actually has |6 vertices", "Corrects the count of three."),
        (21, "error", "Vertices: |9 (from 6 +3)", "Only the apex is new."),
        (21, "valid", "Faces: |7 (from 5 -1 +3)", "Correct exterior count on the triangular case."),
        (
            22,
            "error",
            "total vertices after gluing: 6 + 4 - |2*3",
            "Common vertices are counted one extra time.",
        ),
        (
            22,
            "repair",
            "Wait, perhaps it's V1 + V2 - |V_common",
            "Replaces twice the shared vertices by one copy.",
        ),
        (
            23,
            "error",
            "three edges connecting the bases, so total |9 vertices",
            "Edges do not contribute new vertices.",
        ),
        (29, "valid", "the tangent is 45 degrees, the slope is |1", "Tangent of 45 degrees is 1."),
        (29, "attempt", "Wait, hold on. Let me |double-check my calculations", "Final total is still 39."),
        (
            73,
            "valid",
            "both spheres have radius r, the distance between their centers is |2r",
            "External tangency.",
        ),
        (
            75,
            "error",
            "Wait, but in reality, the vertical distance between the centers is |2r",
            "The nonzero horizontal separation prevents this.",
        ),
        (
            80,
            "error",
            "S would be the |Minkowski sum of AB and a unit disk",
            "Eligible centers lie in the intersection lens, not the whole segment.",
        ),
        (
            80,
            "repair",
            "Because in the problem, it's |not the Minkowski sum",
            "Withdraws the segment dilation claim.",
        ),
        (120, "valid", "their sums are: 5,|7,8,9,10,11,12", "The admissible sums skip 6."),
    ],
    "granite": [
        (
            0,
            "error",
            "Locate the largest palindrome ≤\u202f|225",
            "An odometer reading must be palindromic. Mileage need not be.",
        ),
        (6, "error", "The smallest |three", "A three-digit number cannot exceed 29792."),
        (125, "error", "Hence we need the |smallest", "The objective is maximum average speed."),
        (9, "error", r"d_3\in\{1,6,|11", "11 is not a base-ten digit."),
        (
            5,
            "error",
            r"a\in\{2,3,4,5,6\}\ \text{|or",
            "The set union admits (2,1), whose product fails the condition.",
        ),
        (14, "error", r"but \(17\) is |larger", "2 and 17 sum to 19, hence the pair is allowed."),
        (15, "error", "(pyramid faces) – |1", "Both copies of the common face become internal."),
        (39, "error", r"abc=-c \quad\Longrightarrow\quad c(ab|-", "Factoring gives c(ab+1)."),
        (65, "error", r"=a\sqrt a-3ab|^", "The second term in the cube is -3ab."),
        (39, "valid", "ab+bc+ca &= |b", "Vieta's second relation."),
        (31, "valid", r"\(a=1\) or \(a=|6", "Both thousands digits reduce to 1 modulo 5."),
        (5, "valid", r"There are \(|36", "Two ordered dice rolls give 36 outcomes."),
        (125, "valid", "D=P|-29792", "Distance is the difference of the odometer readings."),
        (65, "attempt", "Wait, |compute correctly", "The next calculation still says -822."),
    ],
    "qwen": [
        (
            16,
            "error",
            "5 (prism) + 3 (new lateral faces) = |8",
            "Remove the glued face to obtain 7 exterior faces.",
        ),
        (33, "error", r"N = \sum_{|1 \le i", "The given powers start at 0, not 1."),
        (34, "error", "满足条件的有 $1|0$ 个", "Enumeration gives 16 alternating permutations."),
        (
            39,
            "error",
            r"\frac{P(z)}{z^4} = |P(z)",
            "A polynomial need not equal its reciprocal polynomial.",
        ),
        (47, "error", "so for |any rational", "For c=0, substituting b=-2a gives a(a-1)=0."),
        (90, "error", "6934, 6939, 1|344", "The second digit must be 4 or 9."),
        (
            103,
            "error",
            "equidistribution** to say that the number of such $ k $ is:\n\n$$\n\\left\\|lfloor",
            "Equidistribution does not give this exact finite count.",
        ),
        (16, "valid", "6 (prism) + 1 (apex) = |7", "The apex is the only additional vertex."),
        (34, "valid", "总共有 $5! = 1|20$", "Five distinct digits give 120 permutations."),
        (90, "valid", r"d_3 \mod 5 = |3", "Third digit of the stated remainder."),
        (
            39,
            "repair",
            "Actually, $ P^*(z) $ is |not equal",
            "Withdraws the unsupported polynomial identity.",
        ),
        (
            78,
            "repair",
            "设 $ C = (|x, y, 0) $，使得",
            "Replaces the point violating BC with unknown coordinates and the required constraint.",
        ),
        (90, "attempt", "Wait — actually, I just made a |mistake", "The revised list still contains 1344."),
    ],
}


def manual_marks(key, r):
    for i, label, marked, reason in MANUAL.get(key, []):
        if r["i"] != i:
            continue
        prefix, suffix = marked.split("|")
        start = r["text"].find(prefix + suffix)
        if start < 0:
            raise ValueError((key, i, marked))
        yield (start + len(prefix), label, "review", reason)


NUMBER = r"(?:\d{1,3}(?:(?:,|\\,)\d{3}){1,3}|\d{1,10})"
OP = r"(?:[+*/-]|\\times|\\cdot|\\div)"
CALC = re.compile(
    r"(?:^|(?<=[=:;$\n])|(?<=\\\[)|(?<=\\\()|(?<=, )|(?<=\*\*))[ \t]*"
    rf"(?P<expr>-?{NUMBER}(?:[ \t]*{OP}[ \t]*{NUMBER}){{1,10}})"
    rf"[ \t]*=[ \t]*(?P<result>-?{NUMBER})"
    r"(?=[ \t]*(?:$|[\n$=;:]|\\[\]\)]|[.,](?![0-9])|\*\*|\\text\{|[ \t]+[a-zA-Z]{2}))"
)


def compute(expr):
    expr = (
        re.sub(r"(?:\\,|,|\s)", "", expr)
        .replace(r"\cdot", "*")
        .replace(r"\times", "*")
        .replace(r"\div", "/")
    )
    total = 0
    for term in re.findall(r"[+-]?\d+(?:[*/]\d+)*", expr):
        parts = re.split("([*/])", term)
        v = Fraction(int(parts[0]))
        for op, n in zip(parts[1::2], parts[2::2], strict=True):
            v = v * int(n) if op == "*" else v / int(n)
        total += v
    return total


def digit_offset(text, expected):
    indices = [i for i, c in enumerate(text) if c in "-0123456789"]
    return next((i for i, d in zip(indices, str(expected)) if text[i] != d), None)


def calculations(text):
    seen = set()
    for m in CALC.finditer(text):
        try:
            truth = compute(m["expr"])
        except ZeroDivisionError:
            continue
        if truth.denominator != 1:
            continue
        actual = re.sub(r"\\,|,", "", m["result"])
        signature = (re.sub(r"\s", "", m["expr"]), actual)
        if signature in seen or str(int(actual)) != actual:
            continue
        seen.add(signature)
        if actual == str(truth):
            yield m.end("result") - 1, "valid", "calculation", str(truth)
        elif truth != -int(actual):
            delta = digit_offset(m["result"], truth)
            if delta is not None:
                yield m.start("result") + delta, "error", "calculation", str(truth)


def layout(text):
    # Select delimiters in context. Each category is capped to avoid long answers dominating.
    patterns = {
        "heading": r"(?m)^#{2,5}(?= )|^\*\*(?=Step \d)|(?<=Step \d )–(?= )",
        "paragraph": r"\n(?=\n\S)",
        "formula": r"(?m)^(?:\$\$|\\\[)(?=\s)|(?<= )\$(?= [a-zA-Z0-9])",
        "emphasis": r"(?<!\*)\*\*(?=[A-Za-z][^*\n]{1,50}\*\*)",
        "transition": r"(?m)^(?:Now|Next|Finally|First)(?=, )",
    }
    for name, pattern in patterns.items():
        hits = list(re.finditer(pattern, text))
        if not hits:
            continue
        for j in sorted({round(i * (len(hits) - 1) / 7) for i in range(8)}):
            yield hits[j].start(), "style", name, ""


def sibling(r, others):
    """An actual alternative after identical bytes, with 16 matching content characters."""
    text = r["text"]
    for other in others:
        if other["q"] != r["q"] or other["i"] == r["i"] or not other["normal"]:
            continue
        alt = other["text"]
        d = next((i for i, (a, b) in enumerate(zip(text, alt)) if a != b), None)
        if d is None:
            continue
        # Only a whitespace or bold-marker edit. No changed symbols or numbers.
        a, b = text[d:], alt[d:]
        strip = r"^(?:\s|\*\*)+"
        x, y = re.sub(strip, "", a), re.sub(strip, "", b)
        if len(x) >= 16 and x[:16] == y[:16] and (a != x or b != y):
            yield d, "style", "sibling", other["i"]

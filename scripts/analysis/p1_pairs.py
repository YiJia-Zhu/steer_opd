"""Freeze question-matched probes without consulting any teacher likelihoods."""

from collections import defaultdict, Counter
from hashlib import sha256
import re

# A complete integer expression, delimited on both sides. Avoid taking e.g.
# the last two terms of 'x + 3 + 4', decimal parts, exponents or unit suffixes.
EQUATION = re.compile(
    r"(?:^|\$|=|\\\[|\\\(|:)\s*(?P<expr>[0-9]{1,6}"
    r"(?:[ \t]*(?:\+|-|\\times|\\cdot|×|\*)[ \t]*[0-9]{1,6}){1,6})"
    r"[ \t]*=[ \t]*(?P<out>-?[0-9]{1,10})(?=[ \t]*(?:\$|\\\]|\\\)|[.,;](?![0-9])|$))",
    re.M,
)
BOX = re.compile(r"\\boxed\s*\{\s*(-?(?:0|[1-9][0-9]{0,9}))\s*\}")


def arithmetic(expr):
    """Exact integer products before sums. No Python evaluation of model text."""
    terms = re.split(r"([+-])", re.sub(r"\s+", "", expr))
    total, sign = 0, 1
    for term in terms:
        if term in ("+", "-"):
            sign = 1 if term == "+" else -1
        else:
            product = 1
            for number in re.split(r"\\times|\\cdot|×|\*", term):
                product *= int(number)
            total += sign * product
    return total


def band(pos):
    # pos is the number of response tokens preceding the prediction.
    return "1-512" if pos < 512 else "513-2048" if pos < 2048 else "2049+"


def rank(*parts):
    return sha256(repr(parts).encode()).hexdigest()


def final_integer(text):
    boxes = list(BOX.finditer(text))
    if boxes and boxes[-1].start() == text.rfind(r"\boxed"):
        return boxes[-1]


def build(rows, qs, codec):
    """One sample per question/stratum. Keep all raw contexts in student.json."""
    digit_ids = [codec.encode(str(d))[0] for d in range(10)]
    assert all(codec.bytes([tid]) == str(d).encode() for d, tid in enumerate(digit_ids))
    groups = defaultdict(list)
    for r in rows:
        groups[r["id"]].append(r)
    probes, natural = [], []
    counts = Counter()
    for qi, q in enumerate(qs):
        qid, gold = q["id"], q["answer"]
        candidates = defaultdict(list)
        boxes = []
        for r in groups[qid]:
            text = r["text"]
            ids = codec.encode_verbatim(text)
            offsets = {0: 0}
            n = 0
            for idx, tid in enumerate(ids):
                n += len(codec.raw[tid])
                offsets[n] = idx + 1

            def event(kind, char, **kwargs):
                pos = offsets.get(len(text[:char].encode()))
                if pos is None:
                    counts["non_boundary"] += 1
                    return None
                return dict(
                    id=qid,
                    seed=r["seed"],
                    batch=qi // 32,
                    kind=kind,
                    pos=pos,
                    band=band(pos),
                    prefix_hash=sha256(text[:char].encode()).hexdigest(),
                    context=text[max(0, char - 110) : char],
                    **kwargs,
                )

            def number(kind, match, name, wanted):
                observed = match[name]
                if len(observed) != len(wanted) or observed.startswith(
                    "-"
                ) != wanted.startswith("-"):
                    counts[kind + "_width_or_sign"] += 1
                    return
                # Stop before the first actual mistake. For correct integers
                # all earlier digits are held fixed and the last digit is tested.
                j = next(
                    (i for i, (a, b) in enumerate(zip(observed, wanted)) if a != b),
                    len(wanted) - 1,
                )
                e = event(
                    kind,
                    match.start(name) + j,
                    correct=wanted,
                    observed=observed,
                    digit=int(wanted[j]),
                    actual_digit=int(observed[j]),
                    digit_index=j,
                )
                if e is None:
                    return
                assert ids[e["pos"]] == digit_ids[e["actual_digit"]]
                candidates[(kind, e["band"], observed == wanted)].append(e)

            for m in EQUATION.finditer(text):
                number("arithmetic", m, "out", str(arithmetic(m["expr"])))
            m = final_integer(text)
            if m and r["finish"] == "stop":
                number("boxed", m, 1, gold)
                boxes.append((r, m))
                # End of actual text as fed to teacher, before the student's EOS.
                if len(text[m.end() :].strip(" \n\t$.*!\\])")) == 0:
                    e = event("end", len(text), observed=m[1], correct=gold)
                    candidates[("end", m[1] == gold)].append(e)
            for m in BOX.finditer(text):
                if m[1] != gold:
                    continue
                # At a complete answer, before a student reopens deliberation.
                reopen = re.match(
                    r"[\s$.*!\\\])]*(?:But\b|Wait\b|However\b|Actually\b|Alternatively\b|Let me\b)",
                    text[m.end() :],
                    re.I,
                )
                if reopen:
                    start = m.end() + re.search("[a-z]", reopen[0], re.I).start()
                    byte = len(text[:start].encode())
                    # Keep the entire actual next token when it includes a space.
                    while byte not in offsets:
                        byte -= 1
                    pos = offsets[byte]
                    e = event(
                        "reopen",
                        len(text.encode()[:byte].decode()),
                        next_id=ids[pos],
                        observed=m[1],
                        correct=gold,
                    )
                    candidates[("reopen",)].append(e)
        for key, items in sorted(candidates.items()):
            counts[str(key)] += len(items)
            e = min(items, key=lambda a: rank(a["id"], a["seed"], a["pos"], a["kind"]))
            probes.append(e)
        # Two actual answers from different student seeds on the SAME question.
        # Score both answers (including closing brace) under BOTH contexts.
        good = [(r, m) for r, m in boxes if m[1] == gold]
        bad = [(r, m) for r, m in boxes if m[1] != gold]
        if bad:

            def choose(items):
                return min(items, key=lambda x: rank(qid, x[0]["seed"]))

            neg = choose(bad)
            proposed = []
            contexts = [choose(good), neg] if good else [neg]
            for r, m in contexts:
                prefix = r["text"][: m.start(1)]
                pre = codec.encode_verbatim(prefix)
                if codec.encode_verbatim(r["text"])[: len(pre)] != pre:
                    break
                if any(
                    codec.encode_verbatim(prefix + x + "}")
                    != pre + codec.encode_verbatim(x + "}")
                    for x in (gold, neg[1][1])
                ):
                    break
                proposed.append(
                    dict(
                        id=qid,
                        seed=r["seed"],
                        batch=qi // 32,
                        kind="natural" if good else "wrong_only",
                        pos=len(pre),
                        band=band(len(pre)),
                        correct=gold,
                        wrong=neg[1][1],
                        observed=m[1],
                        context=prefix[-110:],
                        prefix_hash=sha256(prefix.encode()).hexdigest(),
                    )
                )
            if len(proposed) == len(contexts):
                natural.extend(proposed)
            else:
                counts["unstable_integer_boundary"] += 1
    return dict(probes=probes, natural=natural, available=dict(counts))


if __name__ == "__main__":
    from p1_student import OUT, DIAG
    from steer_opd.resumable_core import read_json, atomic_json, digest
    from steer_opd.p0_reference import TOKENIZER
    from steer_opd.p0_screen import load_codec

    student = read_json(OUT / "student.json")
    result = build(student["rows"], read_json(DIAG)[:128], load_codec(TOKENIZER))
    print(
        Counter((e["kind"], e["band"]) for e in result["probes"]),
        len(result["natural"]),
    )
    atomic_json(OUT / "pairs.json", dict(binding=digest(student), **result))

"""Freeze all inputs to teacher scoring before inspecting any arm."""

import json
import re
import sys
from collections import Counter, defaultdict

import torch
from centroid_data import classify
from dynamic_sv import repetitive_suffix_keep_length
from p1_pairs import EQUATION, arithmetic, final_integer
from study import (
    BASE,
    DIAG,
    OUT,
    ROOT,
    A,
    batch,
    digest,
    lock_json,
    rank,
    read_json,
)

from steer_opd.math_data import prompt_ids
from steer_opd.p0_reference import CONTEXT, TOKENIZER
from steer_opd.p0_screen import load_codec
from steer_opd.resumable_core import atomic_torch
from steer_opd.training.losses import training_alignment
from steer_opd.training.verl_entry import activate_verl

REF = (
    ROOT
    / "outputs/step_1_rollout/dapo_teacher_16k_pp2_188_seed42/teacher_rollouts.jsonl"
)


def samples(name, qs, sc):
    d = read_json(OUT / (name + ".json"))
    binding = read_json(OUT / (name + "_input.json"))
    assert d["binding"] == digest(binding)
    assert [[r["id"], r["seed"]] for r in d["rows"]] == binding["items"]
    assert binding["items"] == [
        [q["id"], s] for q in qs.values() for s in range(42, 46)
    ] or (
        name.startswith("train")
        and binding["items"] == [[q["id"], s] for q, s in batch(int(name[5:7]))]
    )
    for r in d["rows"]:
        q = qs[r["id"]]
        r["normal"] = (
            r["finish"] == "stop"
            and r["last"] in sc.eos
            and r["stop_reason"] != "repetition_detected"
        )
        if "tokens" in r:
            assert len(r["tokens"]) == len(r["logps"]) == r["length"]
            r["text"] = sc.tokenizer.decode(
                r["tokens"],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        r["positive"] = r["normal"] and classify(r, q["answer"]) == "right"
    print(name, Counter((r["normal"], r["positive"]) for r in d["rows"]), flush=True)
    return d["rows"]


def plan(r, q, sc, tc, archive=False):
    tokens = sc.encode_verbatim(r["text"]) if archive else r["tokens"]
    eos = None if archive or not r["normal"] else r["last"]
    keep = repetitive_suffix_keep_length(tokens, sc.eos, sampled_stop_id=eos)
    a = training_alignment(tokens, sc, tc, sampled_stop_id=eos)
    p = prompt_ids(tc.tokenizer, q["question"], enable_thinking=False)
    tail = a["native_response_ids"]["teacher"]
    mask = torch.tensor(a["alignment_mask"], dtype=torch.bool) & (
        torch.arange(len(tokens)) < keep
    )
    assert len(p) + len(tail) < CONTEXT and mask.any()
    # Freeze span indices for broadcasting native teacher logps to student positions.
    units = [u["ranges"] for u in a["units"] if u["valid"]]
    ss, tt = [torch.tensor([u[key] for u in units]) for key in ("student", "teacher")]
    assert torch.equal(ss[:, 0], torch.cat([torch.tensor([0]), ss[:-1, 1]]))
    assert torch.equal(tt[:, 0], torch.cat([torch.tensor([0]), tt[:-1, 1]]))
    assert ss[-1, 1] >= mask.nonzero()[-1, 0] + 1
    return dict(
        id=q["id"],
        seed=r["seed"],
        p=p,
        tail=tail,
        mask=mask,
        keep=keep,
        sl=ss[:, 1] - ss[:, 0],
        tl=tt[:, 1] - tt[:, 0],
        alignment=a["alignment_id"],
    )


def train(name, sc, tc):
    qs = {q["id"]: q for q, _ in batch(int(name[5:7]))}
    rows = samples(name, qs, sc)
    refs = {}
    for line in REF.open():
        r = json.loads(line)
        k = r["id"]
        if k not in qs:
            continue
        assert (
            k not in refs
            and r["question"] == qs[k]["question"]
            and r["steering"] is False
        )
        ref = dict(
            text=r["text"], finish=r["finish_reason"], stop_reason=r["stop_reason"]
        )
        refs[k] = dict(
            text=r["text"], positive=classify(ref, qs[k]["answer"]) == "right"
        )
    assert refs.keys() == qs.keys()
    fallback = not any(r["positive"] and refs[r["id"]]["positive"] for r in rows)
    print(
        "teacher",
        sum(r["positive"] for r in refs.values()),
        "fallback",
        fallback,
        flush=True,
    )
    if fallback:
        for r in rows:
            r["positive"] = r["normal"]
    items = [plan(r, qs[r["id"]], sc, tc) for r in rows]
    print("train valid", sum(int(i["mask"].sum()) for i in items), flush=True)
    atomic_torch(
        OUT / (name + "_plan.pt"),
        dict(
            questions=list(qs.values()),
            items=items,
            refs=refs,
            rows=[{k: r[k] for k in ("id", "text", "positive")} for r in rows],
            fallback=fallback,
            source=digest(read_json(OUT / (name + ".json"))),
        ),
    )


def diagnostics(sc, tc):
    archived = ROOT / "outputs/step_6_summary/dapo_v1"
    old = archived / "sphvmf_centroids"
    arch = read_json(old / "s16.json")
    assert digest(arch) == read_json(old / "s16_labels.json")["binding"]
    blocked = {r["id"] for r in read_json(archived / "sphvmf_forks/cases.json")}
    pool = sorted(
        [q for q in DIAG[:128] if q["id"] not in blocked], key=lambda q: rank(q["id"])
    )
    groups = defaultdict(list)
    for r in arch["rows"]:
        groups[r["id"]].append(r)
    for key, qs in [("cal", pool[:12]), ("test", pool[12:44])]:
        items = [plan(groups[q["id"]][0], q, sc, tc, True) for q in qs]
        atomic_torch(OUT / (key + ".pt"), items)
        print(key, len(items), sum(len(i["tail"]) for i in items), flush=True)
    cases = []
    excluded = Counter()

    def add(q, kind, pre, good, bad, **kw):
        item = dict(id=q["id"], kind=kind, pre=pre, good=good, bad=bad, **kw)
        for key, c in [("s", sc), ("t", tc)]:
            p = prompt_ids(c.tokenizer, q["question"], enable_thinking=False)
            a = c.encode_verbatim(pre + good)
            b = c.encode_verbatim(pre + bad)
            t = 0
            while t < min(len(a), len(b)) and a[t] == b[t]:
                t += 1
            if (
                not t
                or t == min(len(a), len(b))
                or len(p) + max(len(a), len(b)) >= CONTEXT
            ):
                excluded[kind] += 1
                return False
            prefix = c.bytes(a[:t])
            if key == "s":
                common = prefix
            if prefix != common:
                excluded[kind] += 1
                return False
            item[key] = [p, a[:t], a[t:], b[t:]]
        cases.append(item)
        return True

    # One precommitted, equal-width full integer alternative per unseen question.
    for q in DIAG[128:]:
        gold = str(q["answer"])
        if not re.fullmatch("[0-9]+", gold):
            excluded["gold"] += 1
            continue
        pos = int(rank(q["id"])[:8], 16) % len(gold)
        options = [
            d
            for d in "0123456789"
            if d != gold[pos] and (pos or len(gold) == 1 or d != "0")
        ]
        digit = options[int(rank(q["id"])[8:16], 16) % len(options)]
        wrong = gold[:pos] + digit + gold[pos + 1 :]
        add(q, "direct", r"The final answer is \boxed{", gold + "}", wrong + "}")
    # Disjoint from calibration and from all previously hand-picked forks.
    for q in pool[12:]:
        rows = groups[q["id"]]
        gold = str(q["answer"])
        candidates = []
        for r in rows:
            m = final_integer(r["text"])
            if (
                m
                and m[1] != gold
                and m[1].lstrip("-").isdigit()
                and int(m[1]) != int(gold)
            ):
                candidates.append((m.start(1), r["text"][: m.start(1)], m[1]))
        for _, pre, wrong in sorted(candidates):
            if add(q, "natural", pre, gold + "}", wrong + "}", observed=wrong):
                break
        found = False
        for r in rows:
            for m in EQUATION.finditer(r["text"]):
                expr = m["expr"].strip()
                if len(expr) > 80 or "*" in expr or re.search(r"(?<!\d)0\d", expr):
                    continue
                ans = str(arithmetic(expr))
                if len(ans) > 9:
                    continue
                alt = ans[:-1] + str((int(ans[-1]) + 1) % 10)
                if ans == "-1":
                    alt = "-2"
                if int(ans) == int(alt):
                    continue
                pre = r["text"][: m.start("out")]
                if len(sc.encode_verbatim(pre)) > 2048:
                    continue
                if add(q, "arithmetic", pre, ans, alt, observed=m["out"]):
                    found = True
                    break
            if found:
                break
        # Keep the same numerical content on both sides and compare first divergence.
        pre = rows[0]["text"].split("\n")[0][:220].rstrip() + "\n\n"
        form = "2 + 3 = 5"
        for kind, mark, s, t in [
            ("inline", "$", " ", ""),
            ("display", "$$", "\n", " "),
        ]:
            add(q, kind, pre + mark, t + form + t + mark, s + form + s + mark)
    print("cases", Counter(r["kind"] for r in cases), "excluded", excluded, flush=True)
    lock_json(
        "cases.json",
        dict(cases=cases, excluded=dict(excluded), blocked=sorted(blocked)),
    )
    cases = []
    # Exploratory extension after seeing a complete absence of T+ on natural
    # boxed mistakes. This test set stays separate from the prespecified cases.
    for q in pool[12:]:
        selected = False
        for r in groups[q["id"]]:
            text = r["text"]
            for m in EQUATION.finditer(text):
                if "which is false" in text[m.end() : m.end() + 30]:
                    continue
                gold = str(arithmetic(m["expr"]))
                if int(gold) == int(m["out"]):
                    continue
                selected = add(
                    q,
                    "observed",
                    text[: m.start("out")],
                    gold,
                    m["out"],
                    seed=r["seed"],
                    expr=m["expr"],
                )
                if selected:
                    break
            if selected:
                break
    import random

    rng = random.Random(42)
    seen = set()
    while len(seen) < 768:
        a, b, c = (
            rng.randrange(100, 1000),
            rng.randrange(11, 200),
            rng.randrange(10, 999),
        )
        expr = f"{a} \\times {b} - {c}"
        if expr in seen:
            continue
        seen.add(expr)
        gold = str(a * b - c)
        assert arithmetic(expr) == int(gold)
        idx = rng.randrange(1, len(gold) - 1)
        bad = (
            gold[:idx]
            + str((int(gold[idx]) + rng.choice([-1, 1])) % 10)
            + gold[idx + 1 :]
        )
        q = dict(
            id="integer-" + rank(expr), question="Calculate $" + expr + "$ exactly."
        )
        add(q, "integer", "$ " + expr + " = ", gold, bad, expr=expr)
    print("exploratory", Counter(c["kind"] for c in cases))
    lock_json("extra.json", dict(cases=cases))


if __name__ == "__main__":
    torch.set_num_threads(2)
    activate_verl()
    sc, tc = load_codec(BASE), load_codec(TOKENIZER)
    for name in sys.argv[1:]:
        if name == "diag":
            diagnostics(sc, tc)
        elif name in ("base", "s16"):
            rows = samples(name, {q["id"]: q for q in A}, sc)
            lock_json(name + "_positive.json", [r for r in rows if r["positive"]])
        else:
            train(name, sc, tc)

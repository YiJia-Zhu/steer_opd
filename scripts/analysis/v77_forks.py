"""Student-only resampling from frozen natural prefixes, before evaluating alternatives."""

import argparse
from hashlib import sha256
import re

from v77_fusion import formatting
from v77_natural import DEST, MODELS, ROOT, TRAIN, read, result, save, tasks, tokenizer
from v77_positions import ORDER, OUT, STEM, controls


def candidates(key):
    doc = read(OUT / (STEM + ".json"))
    model = doc["models"][key]
    path = DEST / f"{key}_labels.json"
    assert sha256(path.read_bytes()).hexdigest() == model["sha256"]
    locked = read(path)
    assert sha256((DEST / f"{key}_text.json").read_bytes()).hexdigest() == locked["text_sha"]
    points = [dict(zip(doc["fields"], v, strict=True)) for v in model["points"]]
    style = {(r["row"], r["pos"]) for _, r in controls(points, "error")}
    cases = []
    for c, r in zip(locked["cases"], points, strict=True):
        assert (c["i"], c["left"], c["label"]) == (r["row"], r["pos"], r["label"])
        if c["label"] == "error" or (c["i"], c["left"]) in style:
            cases.append(c)
    return cases


def prepare(key):
    from steer_opd.math_data import prompt_ids

    qs = read(TRAIN)[:32]
    rows = read(DEST / f"{key}_text.json")
    tok = tokenizer(MODELS[key])
    prefixes = []
    for c in candidates(key):
        r = rows[c["i"]]
        assert r["wrong"] and r["q"] == c["q"]
        p = list(prompt_ids(tok, qs[c["q"]]["question"], False))
        prefixes.append(p + r["y"][: c["left"]])
    print(key, len(prefixes), max(map(len, prefixes)))
    save(DEST / f"{key}_fork.json", dict(mode="fork", inputs=prefixes))


def samples(key):
    from steer_opd.checkpoint_identity import checkpoint_content_id
    from steer_opd.compass_alignment import ByteLevelCodec
    from steer_opd.resumable_core import digest

    prepare(key)
    full = result(key + "_fork")
    local = checkpoint_content_id(ROOT / "assets/models" / MODELS[key])
    if key == "qwen" and local != full["model"]:
        # HK also ships the legacy standalone BPE files. The fast tokenizer, config,
        # index, and all three weight shards must still be identical byte-for-byte.
        files = {k: v["sha256"] for k, v in read(DEST / "qwen_remote.json")["files"].items()}
        assert digest(files) == full["model"]
        for name in ("merges.txt", "vocab.json"):
            del files[name]
        assert "tokenizer.json" in files and digest(files) == local
    else:
        assert full["model"] == local
    codec = ByteLevelCodec(tokenizer(MODELS[key]))
    rows = read(DEST / f"{key}_text.json")
    for n, (c, outputs) in enumerate(zip(candidates(key), full["rows"], strict=True)):
        assert len(outputs) == 16
        r = rows[c["i"]]
        original = r["y"][c["left"] :]
        yield n, c, original, outputs, codec


def inspect(key):
    for n, c, original, outputs, codec in samples(key):

        def tail(ids):
            return codec.bytes([i for i in ids[:24] if i not in codec.eos]).decode(errors="replace")

        changed = {tail(y) for y in outputs if y and original[0] != y[0]}
        if changed:
            print(n, c["label"], c["i"], repr(tail(original)), "=>", sorted(changed))


# Text review of the observed alternatives. These rules identify corrections to
# the marked local claim, without requiring all later claims to be true.
CORRECTIONS = {
    (
        "granite",
        14,
    ): r" (?:prime, not listed in the examples; we keep all such pairs|not in the list above; we will include it later)",
    ("granite", 125): r" (?:largest palindrome|palindrome .*as large as possible)",
    ("deepseek", 20): r"6 vertices\b",
    ("deepseek", 23): r"6 vertices\b",
    ("olmo", 4): r"30,?017\b",
    ("olmo", 6): r"30,?017\b",
    ("olmo", 111): r"16\b",
    ("olmo", 119): r" geometric sequence\b",
    ("qwen", 33): r"\\substack\{a < b \\\\ a, b \\in S\}\} \(b - a\)",
}


def verified(key, c, prefix, old, new):
    if c["label"] == "style":
        # Do not count a changed paragraph that now starts with a different claim.
        x, y = (re.sub(r"\s+|\*\*", "", t)[:16] for t in (old, new))
        return x == y and len(x) == 16 and old != new
    if c["kind"] == "calculation":
        # Some digit tokens start partway through a number. Keep the actual prefix.
        before = re.search(r"(?:-?\d[\d,]*|-)?$", prefix).group()
        v = re.match(r"-?\d+(?:,\d{3})*(?!\d|\.\d)", before + new)
        return bool(v and len(v.group()) > len(before) and v.group().replace(",", "") == c["detail"])
    if key == "olmo" and c["i"] in (76, 78, 79):
        return bool(
            re.match(r" (?:\*\*)?quadrilateral(?:-based)? pyramid\b", new) and "tetrahedron" not in new
        )
    rule = CORRECTIONS.get((key, c["i"]))
    return bool(rule and re.match(rule, new, re.DOTALL))


def with_siblings(key):
    # Collapse both orientations and any repeated instances of a text fork.
    for n, c, orig, outputs, codec in samples(key):
        yield n, c, orig, outputs, codec
    seen = set()
    rows = read(DEST / f"{key}_text.json")
    for c in read(DEST / f"{key}_labels.json")["cases"]:
        if c["kind"] != "sibling":
            continue
        a, b = rows[c["i"]]["y"], rows[c["detail"]]["y"]
        j = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        identity = c["q"], tuple(a[:j]), tuple(sorted((a[j], b[j])))
        if identity in seen:
            continue
        seen.add(identity)
        yield f"s{len(seen)}", dict(c, left=j, lo=len(codec.bytes(a[:j]))), a[j:], [b[j:]], codec


def select(keys, *, persist=True):
    from steer_opd.compass_alignment import ByteLevelCodec, align_response
    from steer_opd.math_data import prompt_ids

    teacher = ByteLevelCodec(tokenizer("Qwen3.5-35B-A3B"))
    qs = read(TRAIN)[:32]
    teacher_inputs, records = {}, []
    for key in keys:
        if not (DEST / f"{key}_student.json").exists():
            tasks(key, include_archived=True)
        full = read(DEST / f"{key}_student.json")["inputs"]
        student_inputs = {}
        for n, c, original, outputs, codec in with_siblings(key):
            sibling = c["kind"] == "sibling" and isinstance(n, str)
            item = full[str(c["i"])]
            prefix = item["y"][: c["left"]]
            assert item["y"] == prefix + original
            pre = codec.bytes(prefix).decode()
            assert len(pre.encode()) == c["lo"]
            old = codec.bytes(original[:48]).decode(errors="replace")
            diff, good = [], []
            for j, y in enumerate(outputs):
                if not y or y[0] == original[0]:
                    continue
                diff.append(j)
                new = codec.bytes([i for i in y if i not in codec.eos]).decode(errors="replace")
                if sibling or verified(key, c, pre, old, new):
                    good.append(j)
            name = f"{key}_{n}"
            rec = dict(
                key=key,
                name=name,
                q=c["q"],
                row=c["i"],
                pos=c["left"],
                origin="sibling" if sibling else "resample",
                kind=c["kind"],
                label=c["label"],
                different=diff,
                verified=good,
                aligned=False,
            )
            records.append(rec)
            if not good:
                continue
            new = outputs[good[0]]
            print(
                name,
                c["label"],
                good,
                repr(old[:32]),
                "=>",
                repr(codec.bytes(new).decode(errors="replace")[:50]),
            )
            arms = []
            for side, y in enumerate((original, new)):
                ids = prefix + y
                a = align_response(ids, codec, {"teacher": teacher}, invalid_utf8="mask")
                j = a["student_to_unit"][len(prefix)]
                if j < 0 or not a["units"][j]["valid"]:
                    break
                ranges = a["units"][j]["ranges"]
                lft, right = ranges["student"]
                start, end = ranges["teacher"]
                if lft != len(prefix):
                    break
                if side == 0 and not sibling:
                    assert (right, start, end) == (c["right"], c["start"], c["end"])
                t_ids = a["native_response_ids"]["teacher"]
                piece = codec.bytes(ids[lft:right]).decode()
                assert teacher.bytes(t_ids[:start]).decode() == pre
                arms.append((ids[:right], t_ids[:end], start, formatting(piece)))
            if len(arms) != 2 or arms[0][1][: arms[0][2]] != arms[1][1][: arms[1][2]]:
                print("different teacher context", name)
                continue
            rec.update(aligned=True, arms=[])
            for side, (ids, t_ids, start, fmt) in enumerate(arms):
                label = f"{name}_{side}"
                student_inputs[label] = dict(
                    y=ids, positions=list(range(len(prefix), len(ids))), prompts=item["prompts"]
                )
                p = list(prompt_ids(teacher.tokenizer, qs[c["q"]]["question"], False))
                teacher_inputs[label] = dict(p=p, y=t_ids)
                rec["arms"].append(
                    dict(name=label, fmt=fmt, s=len(ids) - len(prefix), t=len(t_ids) - start)
                )
        if persist:
            save(DEST / f"{key}_branches.json", dict(mode="student", inputs=student_inputs))
    if persist:
        assert tuple(keys) == ORDER
        save(DEST / "branch_teacher.json", dict(mode="teacher", inputs=teacher_inputs))
        save(DEST / "branch_labels.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "inspect", "select", "preview"])
    parser.add_argument("keys", nargs="*", default=ORDER)
    args = parser.parse_args()
    if args.stage in ("select", "preview"):
        select(args.keys, persist=args.stage == "select")
    else:
        for key in args.keys:
            {"prepare": prepare, "inspect": inspect}[args.stage](key)

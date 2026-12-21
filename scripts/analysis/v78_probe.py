"""Teacher-only candidate scoring on native student-prefix boundaries."""
from bisect import bisect_right
from collections import defaultdict
import math
import re


def candidates(gold, wrong_boxes):
    if not re.fullmatch(r"[+-]?[0-9]+", str(gold).strip()):
        raise ValueError("Expected an integer training answer")
    positive = int(gold)
    wrong = set()
    for box in wrong_boxes:
        match = re.fullmatch(r"\\boxed\{\s*([+-]?[0-9]+)\s*\}", box or "")
        if match and int(match.group(1)) != positive:
            wrong.add(int(match.group(1)))
    return [str(positive)] + list(map(str, sorted(wrong)))


def segments(pieces):
    """Return exclusive token ends, excluding EOS (already removed) and the first box."""
    raw = b"".join(pieces)
    boundary = raw.find(b"\\boxed")
    offsets = [0]
    for x in pieces:
        offsets.append(offsets[-1]+len(x))
    length = len(pieces) if boundary < 0 else bisect_right(offsets, boundary)-1
    # Malformed source bytes cannot be sent to the teacher as replacement glyphs.
    try:
        raw[:offsets[length]].decode()
    except UnicodeDecodeError as error:
        length = bisect_right(offsets, error.start)-1
    n = min(4, math.ceil(length/256))
    last = 0
    for j in range(1, n+1):
        end = (j*length + n-1)//n
        while end > last and offsets[end] < len(raw) and 128 <= raw[offsets[end]] < 192:
            end -= 1
        if end > last:
            yield end, raw[:offsets[end]].decode()
            last = end


def prompt(tok, question, work):
    body = (f"Problem\n{question}\n\nStudent work so far, which may contain mistakes\n{work}\n\n"
            "Given the problem and the work so far, predict the final integer answer.\n"
            "Write only the integer.")
    return tok.apply_chat_template([dict(role="user", content=body)], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def build(rows, flags, questions, codec, tok):
    from steer_opd.sft_baseline import final_boxed_answer

    groups = defaultdict(list)
    work = {}
    for i, (row, (q, good, bad)) in enumerate(zip(rows, flags, strict=True)):
        if not (good or bad):
            continue
        ids = row["token_ids"]
        if ids[-1] not in codec.eos:
            raise ValueError("Unexpected stop token")
        pieces = [codec.raw[x] for x in ids[:-1]]
        text = b"".join(pieces).decode("utf8", "replace")
        groups[q].append((i, final_boxed_answer(text) if bad else None))
        work[i] = list(segments(pieces))
    inputs, layout = {}, {}
    for q, members in groups.items():
        values = candidates(questions[q]["answer"], [box for _, box in members])
        if len(values) == 1:
            continue
        ys = [tok.encode(v, add_special_tokens=False) + [tok.eos_token_id] for v in values]
        key = str(len(layout))
        entries = [(key, "")]
        meta = dict(values=values, rows={}, negatives={})
        for i, box in members:
            index = str(i)
            meta["negatives"][index] = candidates(values[0], [box])[1:]
            meta["rows"][index] = []
            for end, prefix in work[i]:
                name = f"{key}.{i}.{end}"
                entries.append((name, prefix))
                meta["rows"][index].append([end, name])
        for name, prefix in entries:
            content = prompt(tok, questions[q]["question"], prefix)
            p = tok.encode(content, add_special_tokens=False)
            for v, y in zip(values, ys, strict=True):
                if tok.encode(content + v + tok.eos_token, add_special_tokens=False) != p+y:
                    raise ValueError("Retokenized candidate boundary")
            inputs[name] = dict(p=p, ys=ys)
        layout[key] = dict(meta, question=q)
    return dict(mode="probe", inputs=inputs, layout=layout)


def support(logps):
    if not logps or not all(map(math.isfinite, logps)):
        raise ValueError("Nonfinite or missing candidate likelihood")
    peak = max(logps)
    probs = [math.exp(x-peak) for x in logps]
    return probs[0] / math.fsum(probs)


def progress(task, scores, rows, flags, g):
    if set(task["inputs"]) != set(scores):
        raise ValueError("Missing probes")
    out = [w.clone() for w in g]
    values = {}
    for name, item in task["inputs"].items():
        if len(scores[name]) != len(item["ys"]) or len(scores[name]) < 2:
            raise ValueError("Wrong candidate count")
        values[name] = support(scores[name])
    report = []
    for base, meta in task["layout"].items():
        for idx, spans in meta["rows"].items():
            i = int(idx)
            q, good, bad = flags[i]
            if q != meta["question"] or not (good or bad):
                raise ValueError("Mismatched rollout")
            prev, start = values[base], 0
            for end, name in spans:
                if not start < end < len(rows[i]["token_ids"]) or name != f"{base}.{i}.{end}":
                    raise ValueError("Bad segment")
                delta = values[name]-prev
                out[i][start:end] += delta
                report.append(dict(i=i, start=start, end=end, before=prev, after=values[name], d=delta))
                start, prev = end, values[name]
    return out, report

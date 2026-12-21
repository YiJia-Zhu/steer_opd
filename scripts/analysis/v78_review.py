"""Blind prefix verification on frozen student actions. No answers in judge prompts."""
import argparse
from collections import defaultdict
from statistics import fmean

import torch
from v77_stage import BASE, DEST, MODELS, TEACHER, TRAIN, ByteLevelCodec, bound, read, save, sha, tokenizer
from v78_prefix_audit import inspect
from v78_probe import progress, segments, support
from v78_stage import first, teacher_id


def request(tok, question, prefix):
    message = (f"Problem\n{question}\n\nStudent work so far, which may contain mistakes\n{prefix}\n\n"
               "Given the problem and the work so far, is there a mathematical error that has not been corrected? "
               "Check only claims already made. Ignore formatting, missing later steps and an unfinished last "
               "expression. Reply Yes if there is such an error, otherwise reply No. Write exactly Yes or No.")
    text = tok.apply_chat_template([dict(role="user", content=message)], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    p = tok.encode(text, add_special_tokens=False)
    ys = [tok.encode(v, add_special_tokens=False) for v in ("No", "Yes")]
    if (len(p)+2 > 32768 or ys[0] == ys[1] or any(len(y) != 1 or
            tok.encode(text+v, add_special_tokens=False) != p+y
            for v, y in zip(("No", "Yes"), ys, strict=True))):
        raise ValueError("Unusable verdict tokens")
    return dict(p=p, ys=ys)


def prepare(rows, flags, codec, tok):
    questions = {item["id"]: item["question"] for item in read(TRAIN)[:32]}
    assert set(questions) == {q for q, _, _ in flags}
    layout, inputs, groups = {}, {}, {}
    for i, (r, (q, good, bad)) in enumerate(zip(rows, flags, strict=True)):
        if not (good or bad):
            continue
        ids = r["token_ids"]
        if ids[-1] not in codec.eos:
            raise ValueError("Unexpected stop")
        if q not in groups:
            base = groups[q] = str(len(groups))
            inputs[base] = request(tok, questions[q], "")
            layout[base] = dict(question=q, rows={})
        base = groups[q]
        row = layout[base]["rows"][str(i)] = []
        for end, prefix in segments([codec.raw[j] for j in ids[:-1]]):
            name = f"{base}.{i}.{end}"
            row.append([end, name])
            inputs[name] = request(tok, questions[q], prefix)
    return dict(mode="review", inputs=inputs, layout=layout)


def matched(task, old):
    """Restrict to the exact rows of the integer probe after all scores have been computed."""
    lookup = {v["question"]: v for v in task["layout"].values()}
    layout = {}
    for key, entry in old["layout"].items():
        new = lookup[entry["question"]]
        assert new["rows"].keys() == entry["rows"].keys()
        for idx, spans in new["rows"].items():
            assert [s[0] for s in spans] == [s[0] for s in entry["rows"][idx]]
        layout[key] = dict(new, values=entry["values"])
    return dict(inputs=task["inputs"], layout=layout)


def summarize(k, task, source, rows, flags, g, tok, *, joint=False):
    path = source.with_suffix(".joint.json" if joint else ".result.json")
    res = bound(source, path, teacher_id())
    if res["stats"]["same_forward_max_error"] > .001:
        raise ValueError("Score verification failed")
    scores = res["scores"]
    old = read(BASE/k/"u78_d/probe1.json")
    common = inspect(matched(task, old), flags, scores, tok)
    _, changes = progress(task, scores, rows, flags, g)
    mass = [sum(torch.tensor(x).double().exp()).item() for x in scores.values()]
    blank = [support(scores[key]) for key in task["layout"]]
    marks = read(DEST/f"{k}_labels.json")
    assert marks["text_sha"] == sha(DEST/f"{k}_text.json")
    for r, orig in zip(rows, read(DEST/f"{k}_text.json"), strict=True):
        assert orig["y"] == r["token_ids"]
    tagged = defaultdict(set)
    for mark in marks["cases"]:
        tagged[mark["i"], mark["label"]].add(mark["left"])
    def quality(has_error):
        selected = [v["d"] for v in changes if any(
            v["start"] <= j < v["end"] for j in tagged[v["i"], "error"]) == has_error]
        return dict(n=len(selected), mean=fmean(selected) if selected else None,
                    negative=sum(d < 0 for d in selected))
    summary = dict(source=sha(path), common=common, verdict_mass=fmean(mass), min_mass=min(mass),
                   blank=fmean(blank), marked=quality(True), rest=quality(False),
                   elapsed=res["stats"]["seconds"], hit=res["stats"]["cached"]/res["stats"]["total"])
    if joint:
        if res["stats"]["requests"] != len(task["inputs"]) or max(mass) > 1.001:
            raise ValueError("Invalid joint verdicts")
        summary.update(peak_mass=max(mass), reference_delta=res["stats"]["max_reference_delta"])
    save(source.parent/("joint_audit1.json" if joint else "review_audit1.json"), summary)
    print(k, summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("keys", choices=MODELS, nargs="+")
    opts = cli.parse_args()
    torch.set_num_threads(2)
    tok = tokenizer(TEACHER)
    for key in opts.keys:
        rows, flags, g, _, _ = first(key)
        src = BASE/key/"u78_review/probe1.json"
        task = prepare(rows, flags, ByteLevelCodec(tokenizer(MODELS[key])), tok)
        save(src, task)
        pairs = matched(task, read(BASE/key/"u78_d/probe1.json"))
        print(key, len(task["inputs"]), len(task["layout"]), len(pairs["layout"]), flush=True)
        if src.with_suffix(".result.json").exists():
            summarize(key, task, src, rows, flags, g, tok)
        if src.with_suffix(".joint.json").exists():
            summarize(key, task, src, rows, flags, g, tok, joint=True)

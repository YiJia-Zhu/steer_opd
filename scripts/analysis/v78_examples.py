"""Crossed teacher-only demonstrations. Keep all sampled actions and student scores fixed."""
import argparse
from collections import defaultdict
from statistics import fmean

import torch

from v77_context import diagnostics, native_scores
from v77_stage import BASE, DEST, MODELS, TEACHER, TRAIN, ByteLevelCodec, bound, prompt_ids, read, save, sha, tokenizer
from v78_stage import first, teacher_id


def example_prompt(target, question, examples):
    selected = [(q, text, answer) for q, text, answer in examples if q != target][:2]
    if len(selected) != 2 or len({q for q, _, _ in selected}) != 2:
        raise ValueError("Need two unrelated examples")
    if any(text.strip() == question.strip() for _, text, _ in selected):
        raise ValueError("Repeated question")
    body = "\n\n".join(f"Example problem\n{text}\n\nExample solution\n{answer}" for _, text, answer in selected)
    return "Follow the writing style of the following solutions.\n\n"+body+"\n\nNew problem\n"+question


def exemplar_rows(k):
    train = read(TRAIN)[:32]
    data = read(DEST/f"{k}_text.json")
    rows, flags, *_ = first(k)
    codec = ByteLevelCodec(tokenizer(MODELS[k]))
    examples = []
    for q in (1, 8, 25):
        item = train[q]
        i = next(i for i, (qid, good, _) in enumerate(flags) if qid == item["id"] and good)
        y, record = rows[i]["token_ids"], data[i]
        assert y == record["y"] and record["normal"] and record["q"] == q and record["ok"]
        assert y[-1] in codec.eos and b"".join(codec.raw[t] for t in y[:-1]) == record["text"].encode()
        assert rows[i]["prompt_token_ids"] == list(prompt_ids(codec.tokenizer, item["question"], False))
        examples.append((item["id"], item["question"], record["text"]))
    return examples


def run(k, examples, collect, train=False):
    from steer_opd.training.losses import training_alignment, distillation_loss
    root = BASE/k
    folder = root/"u77_examples"
    s, t = ByteLevelCodec(tokenizer(MODELS[k])), ByteLevelCodec(tokenizer(TEACHER))
    questions = {q["id"]: q["question"] for q in read(TRAIN)[:32]}
    rows, flags, g, _, a = first(k)
    plans, masks = {}, []
    for i, (row, (q, good, bad)) in enumerate(zip(rows, flags, strict=True)):
        y = row["token_ids"]
        assert row["prompt_token_ids"] == list(prompt_ids(s.tokenizer, questions[q], False))
        mask = torch.zeros(len(y), dtype=torch.bool)
        if good or bad:
            assert y[-1] in s.eos
            plan = plans[i] = training_alignment(y, s, t, sampled_stop_id=y[-1])
            stop = min(8192, len(y)-1)
            mask[:stop] = torch.as_tensor(plan["alignment_mask"][:stop])
        masks.append(mask)
    sources = {"rollout": sha(root/"vanilla/step1.pt")}
    variants = {"plain": a}
    if collect:
        native = native_scores(k, root, [len(x) for x in a])
        for i, plan in plans.items():
            raw = distillation_loss(plan, *native[i]).advantages
            torch.testing.assert_close(raw, a[i], atol=3.e-6, rtol=1.e-6)
    for author, records in examples.items():
        prompts = {q: list(prompt_ids(t.tokenizer, example_prompt(q, text, records), False))
                   for q, text in questions.items()}
        tasks = {str(i): dict(p=prompts[flags[i][0]], y=p["native_response_ids"]["teacher"])
                 for i, p in plans.items()}
        src, dest = folder/(author+".json"), folder/(author+".result.json")
        save(src, dict(mode="teacher", inputs=tasks))
        print(k, author, len(tasks), sum(len(z["p"]) for z in tasks.values()), flush=True)
        if not collect:
            continue
        ans = bound(src, dest, teacher_id())
        assert ans["scores"].keys() == tasks.keys() and max(ans["stats"]["errors"]) < .001
        sources[author] = dict(request=sha(src), response=sha(dest), stats=ans["stats"])
        values = [torch.zeros_like(v) for v in a]
        for i, plan in plans.items():
            values[i] = distillation_loss(plan, native[i][0], torch.tensor(ans["scores"][str(i)])).advantages
        variants[author] = values
    if not collect:
        return
    report = {}
    for key, values in variants.items():
        topic = defaultdict(lambda: ([], []))
        flips = 0
        for i in plans:
            q, good, bad = flags[i]
            h, r = 2*torch.tanh(values[i][masks[i]].double()/2), g[i][masks[i]]
            flips += int(((h+r)*r < 0).sum())
            topic[q][int(good)].append(float(h.mean()))
        gaps = [fmean(good)-fmean(bad) for bad, good in topic.values() if bad and good]
        report[key] = dict(mixed=len(gaps), higher=sum(x>0 for x in gaps),
                           gap=fmean(gaps), flips=flips, marks=diagnostics(k, values, masks))
        print(k, key, report[key], flush=True)
    save(folder/"comparison1.json", dict(sources=sources, report=report))
    if train:
        from v77_stage import packet
        from v78_stage import bounded, outcome
        weights = bounded(flags, g, variants[k], 8192)
        assert sum(int((w*r<0).sum()) for w, r in zip(weights, g, strict=True)) == report[k]["flips"]
        packet(k, rows, "u77_examples", weights, outcome(flags, rows)[1])
        save(folder/"sources1.json", dict(author=k, packet=sha(folder/"step1.pt"), **sources[k]))


def second(k):
    from v77_stage import activate_verl, packet, rows_for
    from v78_stage import bounded, online_scores, outcome
    activate_verl()
    folder = BASE/k/"u77_examples"
    source = read(folder/"sources1.json")
    assert source["author"] == k and source["packet"] == sha(folder/"step1.pt")
    assert source["request"] == sha(folder/(k+".json")) and source["response"] == sha(folder/(k+".result.json"))
    tok = tokenizer(MODELS[k])
    rows, _ = rows_for(k, tok, "u77_examples")
    flags = read(folder/"grades2.json")["flags"]
    g, denom = outcome(flags, rows)
    records = exemplar_rows(k)
    train = read(TRAIN)[32:64]
    prompts = {q["id"]: example_prompt(q["id"], q["question"], records) for q in train}
    scores = online_scores(folder, rows, flags, tok, reference=prompts, teacher_only=True)
    student = read(folder/"student.json")["inputs"]
    teacher = read(folder/"teacher.json")["inputs"]
    tt = tokenizer(TEACHER)
    for i, (row, (qid, good, bad)) in enumerate(zip(rows, flags, strict=True)):
        j = str(i)
        if good or bad:
            assert student[j]["p"] == list(prompt_ids(tok, row["question"], False))
            assert student[j]["y"] == row["token_ids"]
            assert teacher[j]["p"] == list(prompt_ids(tt, prompts[qid], False))
        else:
            assert j not in student and j not in teacher
    if scores is not None:
        w = bounded(flags, g, scores, 8192)
        assert all(torch.equal(x[min(8192, len(x)-1):], r[min(8192, len(x)-1):])
                   for x, r in zip(w, g, strict=True))
        packet(k, rows, "u77_examples", w, denom, step=2)
        save(folder/"sources2.json", dict(author=k, packet=sha(folder/"step2.pt"),
                                         files={name: sha(folder/(name+".json")) for name in
                                                ("teacher", "teacher.result", "student", "student.result", "second")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--packet", action="store_true")
    parser.add_argument("--second", action="store_true")
    parser.add_argument("students", choices=("granite", "qwen"), nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.second:
        for key in args.students:
            second(key)
    else:
        examples = {author: exemplar_rows(author) for author in ("granite", "qwen")}
        for key in args.students:
            run(key, examples, args.collect or args.packet, args.packet)

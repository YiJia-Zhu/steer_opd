"""Validate the privileged teacher input without exposing it to rollout or policy gradients."""
import argparse
from collections import defaultdict
from statistics import fmean

import torch

from v77_stage import BASE, MODELS, TEACHER, TRAIN, ByteLevelCodec, bound, prompt_ids, read, save, sha, tokenizer
from v78_reference import prompts
from v78_stage import first, outcome, teacher_id


def validate(k, teacher):
    base = BASE/k
    rows, flags, g, denom, _ = first(k)
    folder = base/"u77_hint"
    pkt = folder/"step1.pt"
    data = torch.load(pkt, map_location="cpu", weights_only=True)
    assert data["arm"] == "u77_hint" and data["rows"] == rows and data["denominator"] == denom
    assert data["grades"] == sha(base/"grades1.json")
    sources = read(folder/"sources1.json")
    assert sources["rollout"] == sha(base/"vanilla/step1.pt")
    orig = base/"u77_read"
    if not (orig/"teacher.result.json").exists():
        orig = folder
    assert sources["teacher"] == sha(orig/"teacher.result.json")
    assert sources["teacher_request"] == sha(orig/"teacher.json")
    bound(orig/"teacher.json", orig/"teacher.result.json")
    s = tokenizer(MODELS[k])
    questions = {r["id"]: r["question"] for r in read(TRAIN)[:32]}
    inp = read(orig/"teacher.json")["inputs"]
    refs = prompts(1)
    f = 0
    for i, ((qid, good, bad), row, w, r) in enumerate(zip(flags, rows, data["weights"], g, strict=True)):
        assert row["prompt_token_ids"] == list(prompt_ids(s, questions[qid], False))
        if good or bad:
            assert inp[str(i)]["p"] == list(prompt_ids(teacher, refs[qid], False))
            stop = min(len(w)-1, 8192)
            assert torch.equal(w[stop:], r[stop:]) and (w-r).abs().max() <= 2.000001
            f += int((r*w < 0).sum())
        else:
            assert not w.any() and str(i) not in inp
    audit = orig/"reference_audit1.json"
    if audit.exists():
        assert f == read(audit)["report"]["teacher_only"]["flips"]
    report = dict(student=k, packet=sha(pkt), valid=len(inp), flips=f, denominator=denom)
    save(folder/"audit1.json", report)
    print(report, flush=True)


def second(k, teacher):
    from steer_opd.training.losses import training_alignment, distillation_loss
    folder = BASE/k/"u77_hint"
    student = tokenizer(MODELS[k])
    sc, tc = ByteLevelCodec(student), ByteLevelCodec(teacher)
    items = read(folder/"teacher.json")["inputs"]
    ss = read(folder/"student.json")["inputs"]
    parent = bound(folder/"step1.pt", folder/"update1.json")
    rows = bound(folder.parent/"second.json", folder/"second.json", parent["updated_model"])["rows"]
    flags = read(folder/"grades2.json")["flags"]
    g, denom = outcome(flags, [dict(token_ids=r["y"]) for r in rows])
    questions = {r["id"]: r["question"] for r in read(TRAIN)[32:64]}
    refs = prompts(2)
    plain, plans = {}, {}
    assert ss.keys() == items.keys()
    for i, (row, (q, good, bad)) in enumerate(zip(rows, flags, strict=True)):
        j = str(i)
        if not (good or bad):
            assert j not in items
            continue
        y = row["y"]
        assert ss[j]["p"] == list(prompt_ids(student, questions[q], False)) and ss[j]["y"] == y
        assert items[j]["p"] == list(prompt_ids(teacher, refs[q], False))
        plan = training_alignment(y, sc, tc, sampled_stop_id=y[-1])
        assert items[j]["y"] == plan["native_response_ids"]["teacher"]
        plans[j] = plan
        plain[j] = dict(p=list(prompt_ids(teacher, questions[q], False)), y=items[j]["y"])
    save(folder/"plain.json", dict(mode="teacher", inputs=plain))
    print(k, len(items), "checked references and student prompts", flush=True)
    if not (folder/"step2.pt").exists():
        return
    sources = read(folder/"sources2.json")
    assert all(sha(folder/(name+".json")) == h for name, h in sources.items())
    packet = torch.load(folder/"step2.pt", weights_only=True, map_location="cpu")
    assert packet["arm"] == "u77_hint" and packet["denominator"] == denom
    assert packet["parent"] == parent["updated_model"] and packet["first_grad"] == parent["gradient_sha256"]
    st = bound(folder/"student.json", folder/"student.result.json", parent["updated_model"])["scores"]
    report = {}
    for source in ("plain", "teacher"):
        truth = bound(folder/(source+".json"), folder/(source+".result.json"), teacher_id())
        assert truth["scores"].keys() == plans.keys() == st.keys()
        assert max(truth["stats"]["errors"]) <= .001
        topic = defaultdict(lambda: ([], []))
        flips = total = 0
        for i, ((q, good, bad), row, r, w) in enumerate(zip(flags, packet["rows"], g, packet["weights"], strict=True)):
            j = str(i)
            if j not in plans:
                assert not w.any()
                continue
            assert row["token_ids"] == ss[j]["y"] and row["prompt_token_ids"] == ss[j]["p"]
            a = distillation_loss(plans[j], torch.tensor(st[j]["p"]),
                                  torch.tensor(truth["scores"][j])).advantages
            stop = min(len(a)-1, 8192)
            delta = 2*torch.tanh(a[:stop]/2)
            if source == "teacher":
                assert torch.equal(w[stop:], r[stop:]) and torch.equal(w[:stop], r[:stop]+delta)
            topic[q][int(good)].append(float(delta.double().mean()))
            total += len(delta)
            flips += int(((r[:stop]+delta)*r[:stop] < 0).sum())
        gaps = [fmean(yes)-fmean(no) for no, yes in topic.values() if no and yes]
        report[source] = dict(positions=total, flips=flips, mixed=len(gaps), higher=sum(x>0 for x in gaps),
                              gap=fmean(gaps) if gaps else None, stats=truth["stats"])
    save(folder/"audit2.json", dict(packet=sha(folder/"step2.pt"), report=report))
    print(k, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--second", action="store_true")
    parser.add_argument("students", choices=MODELS, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    teacher = tokenizer(TEACHER)
    for step in ((2,) if args.second else (1, 2)):
        lens = [len(prompt_ids(teacher, q, False)) for q in prompts(step).values()]
        print("verified", step, len(lens), sum(lens), max(lens), flush=True)
    for student in args.students:
        (second if args.second else validate)(student, teacher)

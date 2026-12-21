"""V7.7. Compare two independent log-probability gains on every valid response."""
import argparse
from collections import defaultdict
from statistics import fmean

import torch

from v77_context import diagnostics, native_scores
from v77_eval import accepted_ids
from v77_stage import (BASE, MODELS, TEACHER, TRAIN, ByteLevelCodec, activate_verl, bound, fuse,
                       packet, prompt_ids, read, rows_for, save, sha, tokenizer)
from v78_reference import prompts
from v78_stage import bounded, first, outcome, teacher_id


def score_directory(folder, step):
    if step == 2:
        return folder
    if step != 1:
        raise ValueError("Invalid Med step")
    # Pin a newly prepared first batch even if another arm finishes later.
    first_dir = folder/"first"
    archive = folder.parent/"u77_read"
    if (first_dir/"student.json").exists() or not (archive/"student.result.json").is_file():
        return first_dir
    return archive


def consensus(a, b, mask):
    if a.shape != b.shape or a.shape != mask.shape or mask.dtype != torch.bool:
        raise ValueError("Mismatched score arrays")
    if not torch.isfinite(a[mask]).all() or not torch.isfinite(b[mask]).all():
        raise ValueError("Non-finite gain")
    return fuse("med_sum", a, b).masked_fill(~mask, 0.)


def summary(values, masks, flags, g):
    topic = defaultdict(lambda: ([], []))
    flipped = kept = count = 0
    energy = 0.
    for score, mask, (q, good, _), reward in zip(values, masks, flags, g, strict=True):
        if not mask.any():
            continue
        h = 2*torch.tanh(score[mask].double()/2)
        r = reward[mask]
        topic[q][int(good)].append(float(h.mean()))
        flipped += int(((h+r)*r < 0).sum())
        kept += int((h != 0).sum())
        count += len(h)
        energy += float(h@h)
    gaps = [fmean(yes)-fmean(no) for no, yes in topic.values() if yes and no]
    return dict(count=count, kept=kept, energy=energy, flipped=flipped, mixed=len(gaps),
                higher=sum(x > 0 for x in gaps), gap=fmean(gaps) if gaps else None)


def run(key, step, write=False):
    from steer_opd.training.losses import _span_means, training_alignment
    root = BASE/key
    folder = root/"u77_med8"
    src = score_directory(folder, step)
    sources = {}
    if step == 1:
        rows, flags, g, denom, original = first(key)
        native = native_scores(key, root, [len(x) for x in original])
        sources["rollouts"] = sha(root/"vanilla/step1.pt")
    else:
        activate_verl()
        rows, _ = rows_for(key, tokenizer(MODELS[key]), "u77_med8")
        flags = read(folder/"grades2.json")["flags"]
        g, denom = outcome(flags, rows)
        sources["rollouts"] = sha(folder/"second.json")
    student, teacher = (ByteLevelCodec(tokenizer(m)) for m in (MODELS[key], TEACHER))
    train = {q["id"]: q["question"] for q in read(TRAIN)[32*(step-1):32*step]}
    refs = prompts(step)
    plans, s, t = {}, {}, {}
    for i, ((q, good, bad), row) in enumerate(zip(flags, rows, strict=True)):
        p, y = row["prompt_token_ids"], row["token_ids"]
        assert p == list(prompt_ids(student.tokenizer, train[q], False))
        if not (good or bad):
            continue
        assert y[-1] in student.eos
        plan = training_alignment(y, student, teacher, sampled_stop_id=y[-1])
        ref = list(prompt_ids(student.tokenizer, refs[q], False))
        j = str(i)
        plans[j] = plan
        s[j] = dict(p=ref if step == 1 else p, y=y, ref=None if step == 1 else ref)
        if step == 2:
            t[j] = dict(p=list(prompt_ids(teacher.tokenizer, train[q], False)),
                        y=plan["native_response_ids"]["teacher"])
    for name, mode, inputs in (("student", "score", s), ("teacher", "teacher", t)):
        if not inputs:
            continue
        request = src/(name+".json")
        content = dict(mode=mode, inputs=inputs)
        if request.exists():
            assert read(request) == content
        else:
            save(request, content)
        sources[name] = sha(request)
    if not (src/"student.result.json").exists() or (step == 2 and not (src/"teacher.result.json").exists()):
        print("Requests prepared", key, step, len(s), flush=True)
        return
    sc = bound(src/"student.json", src/"student.result.json")
    sources["student_result"] = sha(src/"student.result.json")
    assert sc["scores"].keys() == plans.keys()
    if step == 1:
        assert sc["model"] in accepted_ids(key)
    else:
        parent = bound(folder/"step1.pt", folder/"update1.json")
        assert sc["model"] == parent["updated_model"]
        tc = bound(src/"teacher.json", src/"teacher.result.json", teacher_id())
        assert tc["scores"].keys() == plans.keys() and max(tc["stats"]["errors"]) <= .001
        sources["teacher_result"] = sha(src/"teacher.result.json")
    masks, scores = [], dict(external=[], self_read=[], med=[])
    for i, reward in enumerate(g):
        j = str(i)
        zero = torch.zeros_like(reward)
        if j not in plans:
            masks.append(zero.bool())
            for part in scores.values():
                part.append(zero)
            continue
        plan = plans[j]
        if step == 1:
            lp, tp = native[i]
            rp = sc["scores"][j]["p"]
        else:
            lp, tp, rp = sc["scores"][j]["p"], tc["scores"][j], sc["scores"][j]["ref"]
        assert len(lp) == len(rp) == len(reward) and len(tp) == len(plan["native_response_ids"]["teacher"])

        def spans(x, role):
            return _span_means(plan, torch.as_tensor(x), role, zero.clone())

        raw = spans(lp, "student")
        a, b = spans(tp, "teacher")-raw, spans(rp, "student")-raw
        mask = torch.as_tensor(plan["alignment_mask"]).bool()
        mask[min(len(reward)-1, 8192):] = False
        if step == 1:
            torch.testing.assert_close(a[mask], original[i][mask], atol=3.e-6, rtol=1.e-6)
            a = original[i]
        masks.append(mask)
        for values, value in zip(scores.values(), (a, b, consensus(a, b, mask)), strict=True):
            values.append(value.masked_fill(~mask, 0.))
    report = {}
    for name, values in scores.items():
        result = summary(values, masks, flags, g)
        if step == 1:
            result["marks"] = diagnostics(key, values, masks, signed=True)
        report[name] = result
        print(key, name, result, flush=True)
    w = bounded(flags, g, scores["med"], 8192)
    for i, (reward, x) in enumerate(zip(g, w, strict=True)):
        direct = torch.stack((torch.zeros_like(x), scores["external"][i], scores["self_read"][i])).median(0).values
        assert torch.equal(x, reward+2*torch.tanh(direct/2)) and torch.equal(x[~masks[i]], reward[~masks[i]])
    save(folder/f"audit{step}.json", dict(sources=sources, report=report, denominator=denom))
    if write:
        packet(key, rows, "u77_med8", w, denom, step=step)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("students", nargs="+", choices=MODELS)
    parser.add_argument("--step", type=int, choices=(1, 2), default=1)
    parser.add_argument("--packet", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for key in args.students:
        run(key, args.step, args.packet)

"""One independent, verified teacher reference per training question."""
from functools import lru_cache

from v77_stage import TRAIN, read


def checked(question, record):
    from steer_opd.training.p0_protocol import graded_correct
    gold = str(question["answer"])
    if (record["question"] != question["question"] or str(record["answer"]) != gold
            or record["finish_reason"] != "stop" or record["stop_reason"] == "repetition_detected"
            or not record["text"] or not graded_correct(record["text"], gold)):
        raise ValueError("Unverified reference for " + question["id"])
    return (question["question"] + "\nReference solution:\n" + record["text"].strip()
            + "\nEnd of reference solution.")


@lru_cache(maxsize=2)
def prompts(step):
    from v7 import solution_manifest, load_solutions
    if step not in (1, 2):
        raise ValueError(step)
    meta = solution_manifest("data/opd/dapo_tpass_splits_manifest_v1.json")
    plan = dict(solution_cache=meta, input_data_dir=meta["output_dir"],
                assets=dict(model_content_ids=dict(teacher=meta["teacher_model_content_id"])),
                settings=dict(train_batch_size=32, total_steps=1))
    qs = read(TRAIN)[32*(step-1):32*step]
    gold = {item["id"]: str(item["answer"]) for item in qs}
    records = load_solutions(plan, gold)
    if len(gold) != 32 or records.keys() != gold.keys():
        raise ValueError("Incomplete independent reference set")
    return {item["id"]: checked(item, records[item["id"]]) for item in qs}


def initial_advantages(k, rows, flags, original):
    """Only the teacher reads a solution. Reverify the plain student on the exact rollout."""
    import torch
    from v77_context import native_scores
    from v77_stage import BASE, TEACHER, MODELS, ByteLevelCodec, bound, tokenizer, sha, save, prompt_ids
    from v78_stage import teacher_id
    from steer_opd.training.losses import training_alignment, distillation_loss

    root = BASE/k
    target = root/"u77_hint"
    folder = root/"u77_read" if (root/"u77_read/teacher.result.json").exists() else target
    src, result = folder/"teacher.json", folder/"teacher.result.json"
    student, teacher = [ByteLevelCodec(tokenizer(m)) for m in (MODELS[k], TEACHER)]
    qs = {q["id"]: q["question"] for q in read(TRAIN)[:32]}
    refs = prompts(1)
    tasks, plans = {}, {}
    for i, (r, (qid, good, bad)) in enumerate(zip(rows, flags, strict=True)):
        assert r["prompt_token_ids"] == list(prompt_ids(student.tokenizer, qs[qid], False))
        if not (good or bad):
            continue
        y = r["token_ids"]
        assert y[-1] in student.eos
        plan = training_alignment(y, student, teacher, sampled_stop_id=y[-1])
        tasks[str(i)] = dict(p=list(prompt_ids(teacher.tokenizer, refs[qid], False)),
                             y=plan["native_response_ids"]["teacher"])
        plans[i] = plan
    save(src, dict(mode="teacher", inputs=tasks))
    if not result.exists():
        return None
    t = bound(src, result, teacher_id())["scores"]
    assert tasks.keys() == t.keys()
    native = native_scores(k, root, [len(a) for a in original])
    scores = [torch.zeros_like(a) for a in original]
    for i, plan in plans.items():
        lp, tp = native[i]
        a = distillation_loss(plan, lp, tp).advantages
        torch.testing.assert_close(a, original[i], atol=3.e-6, rtol=1.e-6)
        scores[i] = distillation_loss(plan, lp, torch.tensor(t[str(i)])).advantages
    save(target/"sources1.json", dict(teacher=sha(result), teacher_request=sha(src),
                                     rollout=sha(root/"vanilla/step1.pt")))
    return scores


def audit(k, *, within=False):
    """Separate student and teacher context effects on exactly the same trajectories."""
    from collections import defaultdict
    from statistics import fmean
    import torch
    from v77_context import native_scores, diagnostics
    from v77_eval import accepted_ids
    from v77_stage import BASE, TEACHER, MODELS, ByteLevelCodec, bound, tokenizer, sha, save
    from v78_stage import first, teacher_id
    from steer_opd.training.losses import training_alignment, _span_means

    root = BASE/k
    folder = root/"u77_read"
    rows, flags, g, _, a = first(k)
    obs = native_scores(k, root, [len(t) for t in a])
    sc = bound(folder/"student.json", folder/"student.result.json")
    tc = bound(folder/"teacher.json", folder/"teacher.result.json", teacher_id())
    assert sc["model"] in accepted_ids(k)
    s, t = [ByteLevelCodec(tokenizer(m)) for m in (MODELS[k], TEACHER)]
    packet = folder/"step1.pt"
    obj = torch.load(packet, weights_only=True, map_location="cpu")
    assert rows == obj["rows"] and obj["grades"] == sha(root/"grades1.json")
    fields = (("teacher_gain", "student_gain") if within else
              ("plain", "student_only", "teacher_only", "both", "change"))
    masks, scores = [], {key: [] for key in fields}
    if within:
        from v77_stage import prompt_ids
        reference = prompts(1)
        requests = [read(folder/(name+".json"))["inputs"] for name in ("student", "teacher")]
    for i, (r, (qid, good, bad)) in enumerate(zip(rows, flags, strict=True)):
        if not (good or bad):
            masks.append(torch.zeros_like(a[i], dtype=torch.bool))
            for values in scores.values():
                values.append(torch.zeros_like(a[i]))
            assert not obj["weights"][i].any() and str(i) not in sc["scores"] and str(i) not in tc["scores"]
            continue
        y = r["token_ids"]
        plan = training_alignment(y, s, t, sampled_stop_id=y[-1])
        if within:
            for tag, codec, inputs in zip(("student", "teacher"), (s, t), requests, strict=True):
                item = inputs[str(i)]
                assert item["p"] == list(prompt_ids(codec.tokenizer, reference[qid], False))
                assert item["y"] == (y if tag == "student" else plan["native_response_ids"]["teacher"])
        mask = torch.as_tensor(plan["alignment_mask"]) & (torch.arange(len(y)) < min(len(y)-1, 8192))
        masks.append(mask)

        def span(lp, role):
            return _span_means(plan, torch.as_tensor(lp), role, torch.zeros_like(a[i]))

        plain_s, plain_t = span(obs[i][0], "student"), span(obs[i][1], "teacher")
        ref_s, ref_t = span(sc["scores"][str(i)]["p"], "student"), span(tc["scores"][str(i)], "teacher")
        plain, both = plain_t-plain_s, ref_t-ref_s
        torch.testing.assert_close(plain[mask], a[i][mask], atol=3.e-6, rtol=1.e-6)
        torch.testing.assert_close(g[i]+2*torch.tanh(both.masked_fill(~mask, 0.)/2), obj["weights"][i])
        effects = ((ref_t-plain_t, ref_s-plain_s) if within else
                   (plain, plain_t-ref_s, ref_t-plain_s, both, both-plain))
        for store, value in zip(scores.values(), effects, strict=True):
            store.append(value.masked_fill(~mask, 0.))
    report = {}
    for key, values in scores.items():
        topic = defaultdict(lambda: ([], []))
        flips = 0
        for (q, good, bad), m, v, reward in zip(flags, masks, values, g, strict=True):
            if good or bad:
                h = 2*torch.tanh(v[m].double()/2)
                flips += int(((h+reward[m])*reward[m] < 0).sum())
                topic[q][int(good)].append(float(h.mean()))
        gaps = [fmean(good)-fmean(bad) for bad, good in topic.values() if bad and good]
        report[key] = dict(mixed=len(gaps), correct_higher=sum(x>0 for x in gaps),
                           within=fmean(gaps), flips=flips, marks=diagnostics(k, values, masks))
        print(k, key, report[key])
    target = "within_audit1.json" if within else "reference_audit1.json"
    save(folder/target, dict(packet=sha(packet), report=report))


if __name__ == "__main__":
    import sys
    import torch
    torch.set_num_threads(2)
    for key in sys.argv[1:]:
        if key != "--within":
            audit(key, within="--within" in sys.argv)

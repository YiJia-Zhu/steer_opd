"""Score each observed span under different answers using a single teacher vocabulary."""
from collections import defaultdict

import torch

from v77_stage import TEACHER, MODELS, TRAIN, ByteLevelCodec, prompt_ids, tokenizer, read, save, bound
from v78_probe import candidates, segments


def prepare(k, rows, flags, step):
    from steer_opd.compass_alignment import align_response
    from steer_opd.sft_baseline import final_boxed_answer

    questions = {q["id"]: q for q in read(TRAIN)[32*(step-1):32*step]}
    if set(questions) != {q for q, _, _ in flags}:
        raise ValueError("Wrong batch")
    student, teacher = ByteLevelCodec(tokenizer(MODELS[k])), ByteLevelCodec(tokenizer(TEACHER))
    wrong = defaultdict(list)
    ends = {}
    for i, (r, (q, good, bad)) in enumerate(zip(rows, flags, strict=True)):
        if not (good or bad):
            continue
        y = r["token_ids"]
        if y[-1] not in student.eos:
            raise ValueError("Missing end of a graded answer")
        body = [student.raw[t] for t in y[:-1]]
        if bad:
            wrong[q].append(final_boxed_answer(b"".join(body).decode("utf8", "replace")))
        ends[i] = max((end for end, _ in segments(body)), default=0)
    answers = {q: candidates(item["answer"], wrong[q]) for q, item in questions.items()}
    inputs, plans = {}, {}
    for i, end in ends.items():
        q = flags[i][0]
        if not end or len(answers[q]) == 1:
            continue
        plan = align_response(rows[i]["token_ids"][:end], student, {"teacher": teacher}, invalid_utf8="mask")
        plans[i] = plan
        y = plan["native_response_ids"]["teacher"]
        for j, value in enumerate(answers[q]):
            text = questions[q]["question"] + "\nThe final answer is " + value + "."
            p = list(prompt_ids(teacher.tokenizer, text, False))
            if not y or len(p)+len(y) >= 49152:
                raise ValueError("Invalid teacher request size")
            inputs[f"{i}.{j}"] = dict(p=p, y=y)
    return dict(mode="teacher", inputs=inputs), answers, plans


def evidence(plan, logps, length):
    """Bound the log-likelihood contrast against the geometric mean over actual distractors."""
    from steer_opd.training.losses import _span_means

    lp = torch.tensor(logps, dtype=torch.float32)
    n = len(plan["source_token_ids"])
    if (lp.ndim != 2 or lp.shape[0] < 2 or lp.shape[1] != len(plan["native_response_ids"]["teacher"])
            or not torch.isfinite(lp).all() or (lp > 1.e-5).any() or n >= length):
        raise ValueError("Invalid span or candidate probabilities")
    ratio = (_span_means(plan, lp[0], "teacher", torch.zeros(n)) -
             _span_means(plan, lp[1:].mean(0), "teacher", torch.zeros(n)))
    values = torch.zeros(length)
    values[:n] = 2*torch.tanh(ratio/2)
    return values


def contrast(folder, k, step, rows, flags, g, teacher_id):
    task, answers, plans = prepare(k, rows, flags, step)
    src = folder / f"contrast{step}.json"
    save(src, task)
    result = src.with_suffix(".result.json")
    print(k, len(plans), "rows", len(task["inputs"]), "requests",
          sum(len(x["p"])+len(x["y"]) for x in task["inputs"].values()), "tokens", flush=True)
    if not result.exists():
        return None
    scores = bound(src, result, teacher_id())["scores"]
    if scores.keys() != task["inputs"].keys():
        raise ValueError("Incomplete answer-conditioned teacher scores")
    out = [w.clone() for w in g]
    for i, plan in plans.items():
        logps = [scores[f"{i}.{j}"] for j in range(len(answers[flags[i][0]]))]
        out[i] += evidence(plan, logps, len(out[i]))
    return out

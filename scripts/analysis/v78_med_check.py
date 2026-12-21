"""Independently reconstruct Med from native trajectories and the two frozen contexts."""
from collections import Counter
import math
import sys

import torch

from v77_context import native_scores
from v77_eval import accepted_ids
from v77_stage import BASE, DEST, MODELS, TRAIN, TEACHER, ByteLevelCodec, bound, prompt_ids, read, save, sha, tokenizer
from v78_reference import prompts
from v78_med import score_directory
from v78_stage import teacher_id


def reconstruct(units, student, reference, external, reward):
    # Python double arithmetic and an explicit median, independent of _span_means and fuse.
    n = len(student)
    if len(reference) != n or n < 1:
        raise ValueError("Different trajectories")
    values = [reward]*n
    end = 0
    for unit in units:
        if not unit["valid"]:
            continue
        i, j = unit["ranges"]["student"]
        lo, hi = unit["ranges"]["teacher"]
        if not (end <= i < j <= n and 0 <= lo < hi <= len(external)):
            raise ValueError("Inconsistent spans")
        end = j
        raw = math.fsum(student[i:j])/(j-i)
        a = math.fsum(external[lo:hi])/(hi-lo)-raw
        b = math.fsum(reference[i:j])/(j-i)-raw
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Non-finite score")
        gain = 2*math.tanh(sorted([0., a, b])[1]/2)
        for pos in range(i, min(j, n-1, 8192)):
            values[pos] += gain
    return torch.tensor(values, dtype=torch.float64)


def verify(folder, step, receipt=None):
    from steer_opd.training.losses import training_alignment
    key = folder.parent.name
    root = folder.parent
    grade_file = (root if step == 1 else folder)/f"grades{step}.json"
    flags = read(grade_file)["flags"]
    questions = read(TRAIN)[32*(step-1):32*step]
    assert Counter(q for q, _, _ in flags) == {item["id"]: 4 for item in questions}
    refs = prompts(step)
    path = folder/f"step{step}.pt"
    batch = torch.load(path, map_location="cpu", weights_only=True)
    if (batch["arm"] != "u77_med8" or batch["step"] != step or batch["grades"] != sha(grade_file)
            or batch["lr"] != 1.e-5 or len(flags) != 128 or {"merge", "support", "positive"} & batch.keys()):
        raise ValueError("Wrong Med packet")
    if receipt is not None:
        workers = BASE/"u77_med8/src"
        if (receipt["binding"] != sha(path) or receipt["denominator"] != batch["denominator"]
                or receipt["lr"] != batch["lr"] or "projection" in receipt
                or receipt["optimizer_source"] != sha(workers/"v77_train.py")
                or receipt["backward_source"] != sha(workers/"v7_gradient.py")):
            raise ValueError("Wrong Med update")
    src = score_directory(folder, step)
    student = ByteLevelCodec(tokenizer(MODELS[key]))
    teacher = ByteLevelCodec(tokenizer(TEACHER))
    scored = bound(src/"student.json", src/"student.result.json")
    requests = read(src/"student.json")["inputs"]
    if step == 1:
        # The archived first batch can interleave completions from different prompts.
        recorded = read(DEST/f"{key}_text.json")
        vanilla = torch.load(root/"vanilla/step1.pt", map_location="cpu", weights_only=True)
        assert vanilla["rows"] == batch["rows"] and scored["model"] in accepted_ids(key)
        old = native_scores(key, root, [len(w) for w in batch["weights"]])
    else:
        parent = bound(folder/"step1.pt", folder/"update1.json")
        assert batch["parent"] == parent["updated_model"] == scored["model"]
        assert batch["first_grad"] == parent["gradient_sha256"]
        generated = bound(root/"second.json", folder/"second.json", batch["parent"])["rows"]
        tc = bound(folder/"teacher.json", folder/"teacher.result.json", teacher_id())
        teacher_inputs = read(folder/"teacher.json")["inputs"]
        assert teacher_inputs.keys() == tc["scores"].keys() == requests.keys()
    assert requests.keys() == scored["scores"].keys() == {str(i) for i, (_, p, w) in enumerate(flags) if p or w}
    wins = Counter(q for q, good, _ in flags if good)
    valid = suffix = 0
    error = 0.
    for i, ((q, good, bad), row, w) in enumerate(zip(flags, batch["rows"], batch["weights"], strict=True)):
        question = questions[recorded[i]["q"] if step == 1 else i//4]
        assert question["id"] == q and not (good and bad)
        p = list(prompt_ids(student.tokenizer, question["question"], False))
        assert row["prompt_token_ids"] == p
        y = row["token_ids"]
        if step == 1:
            assert recorded[i]["i"] == i and recorded[i]["y"] == y
            assert (recorded[i]["ok"], recorded[i]["wrong"]) == (good, bad)
        else:
            assert y == generated[i]["y"]
        assert len(w) == len(y)
        if not (good or bad):
            assert not w.any()
            continue
        valid += len(y)
        suffix += max(0, len(y)-1-8192)
        assert y[-1] in student.eos
        plan = training_alignment(y, student, teacher, sampled_stop_id=y[-1])
        req, score = requests[str(i)], scored["scores"][str(i)]
        context = list(prompt_ids(student.tokenizer, refs[q], False))
        assert req["y"] == y and p != context
        if step == 1:
            assert req["p"] == context
            lp, tp = (v.tolist() for v in old[i])
            rp = score["p"]
        else:
            assert req["p"] == p and req["ref"] == context
            t = teacher_inputs[str(i)]
            assert t["p"] == list(prompt_ids(teacher.tokenizer, question["question"], False))
            assert t["y"] == plan["native_response_ids"]["teacher"]
            lp, rp, tp = score["p"], score["ref"], tc["scores"][str(i)]
        r = 2*int(good)-wins[q]/2
        expected = reconstruct(plan["units"], lp, rp, tp, r)
        assert (w[min(len(w)-1, 8192):] == r).all()
        torch.testing.assert_close(w.double(), expected, rtol=0., atol=5.e-6)
        error = max(error, float((w.double()-expected).abs().max()))
    assert batch["denominator"] == max(valid, 40000)
    report = dict(binding=sha(path), valid=valid, suffix=suffix, max_error=error)
    save(folder/f"independent{step}.json", report)
    print(key, step, report, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for arg in sys.argv[1:]:
        student_key, index = arg.split("/")
        verify(BASE/student_key/"u77_med8", int(index))

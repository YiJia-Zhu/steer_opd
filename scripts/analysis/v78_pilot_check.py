"""Recheck DAPO pilot scores. Literal matches are only a separate diagnostic."""
from collections import Counter
from statistics import median
import sys

from v76_items import reserve_questions
from v77_stage import BASE, MODELS, ByteLevelCodec, activate_verl, bound, prompt_ids, read, save, sha, tokenizer
from steer_opd.sft_baseline import final_boxed_answer
from steer_opd.training.p0_protocol import graded_correct


def literal_match(box, gold):
    return bool(box and box.startswith(r"\boxed{") and box.endswith("}") and
                box[len(r"\boxed{"):-1].strip() == str(gold).strip())


def check(k, arm):
    activate_verl()
    root = BASE/k
    tok = tokenizer(MODELS[k])
    eos = ByteLevelCodec(tok).eos
    gold = [q for q in reserve_questions()[:32] for _ in range(4)]
    inputs = root/"pilot.json"
    for i, ((p, seed), q) in enumerate(zip(read(inputs)["inputs"], gold, strict=True)):
        assert seed == 42+i%4 and p == list(prompt_ids(tok, q["question"], False))
    report = {}
    sampling = None
    for name in ("initial", "vanilla", "grpo", arm):
        d = root/name
        info = bound(inputs, d/"pilot.json")
        if sampling is None:
            sampling = info["sampling"]
        assert info["sampling"] == sampling
        grades = read(d/"pilot_grades.json")
        assert grades["source"] == sha(d/"pilot.json") and grades["inputs"] == sha(inputs)
        counts = Counter()
        lengths = []
        for row, g, q in zip(info["rows"], grades["rows"], gold, strict=True):
            ended = g["stop"] == "stop"
            assert g["q"] == q["id"] and ended == (row["y"][-1] in eos)
            box = final_boxed_answer(row["text"])
            if ended:
                ok = graded_correct(row["text"], str(q["answer"]))
                assert ok == g["correct"]
                counts.update(dict(normal=1, boxed=int(box is not None), correct=int(ok),
                                   literal=int(literal_match(box, q["answer"])),
                                   closed=int("</think>" in row["text"])))
                lengths.append(g["length"])
            else:
                assert not g["correct"]
                counts["abnormal_boxed"] += int(box is not None)
        report[name] = dict(counts, median=median(lengths) if lengths else None)
    print(k, report)
    save(root/arm/"pilot_check.json", report)


if __name__ == "__main__":
    check(*sys.argv[1:])

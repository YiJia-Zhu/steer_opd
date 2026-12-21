"""Diagnose answer changes across a literal closing marker. Keep official scores intact."""
from collections import Counter
import sys
from v76_items import reserve_questions
from v77_stage import BASE, activate_verl, read, save, sha
from steer_opd.sft_baseline import final_boxed_answer
from steer_opd.training.p0_protocol import graded_correct


def review(k, arm, kind):
    activate_verl()
    from eval_quick_suite import load_benchmark_rows
    if kind == "pilot":
        gold = [(q["id"], str(q["answer"])) for q in reserve_questions()[:32] for _ in range(4)]
    elif kind == "eval":
        gold = [(q["question_id"], str(q["ground_truth"])) for q in
                load_benchmark_rows(["MATH-500", "AIME2025"])]
    else:
        raise ValueError("Unknown split")
    report = {}
    for name in ("vanilla", "grpo", arm):
        folder = BASE/k/name
        data = folder/f"{kind}.json"
        grades = read(folder/f"{kind}_grades.json")
        assert grades["source"] == sha(data)
        counts = Counter()
        for r, grade, (qid, answer) in zip(read(data)["rows"], grades["rows"], gold, strict=True):
            assert grade["q"] == qid
            head, marker, tail = r["text"].rpartition("</think>")
            if not marker:
                continue
            counts["tag"] += 1
            a, b = final_boxed_answer(head), final_boxed_answer(tail)
            counts["before"] += a is not None
            counts["after"] += b is not None
            if grade["stop"] != "stop" or a is None or b is None:
                continue
            left, right = graded_correct(head, answer), graded_correct(tail, answer)
            assert right == grade["strict"]
            counts["paired"] += 1
            counts["distinct"] += a != b
            counts["first_correct"] += left
            counts["last_correct"] += right
            counts["gained"] += int(right and not left)
            counts["lost"] += int(left and not right)
        print(name, dict(counts), flush=True)
        report[name] = dict(source=sha(data), counts=dict(counts))
    save(BASE/k/arm/f"{kind}_revision.json", report)


if __name__ == "__main__":
    review(*sys.argv[1:])

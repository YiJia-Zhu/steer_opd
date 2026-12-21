"""Localize math_verify timeouts on existing texts. Never replace official scores."""
import argparse
import logging

from v77_stage import BASE, MODELS, activate_verl, bound, read, save, sha


class Warnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.timeouts = 0

    def emit(self, record):
        if "timeout" in record.getMessage().lower():
            self.timeouts += 1


def run(key, arm):
    from eval_quick_suite import load_benchmark_rows
    from math_verify.grader import verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig, parse
    from steer_opd.sft_baseline import final_boxed_answer
    from verl.utils.reward_score.math_verify import _verify_in_subprocess

    folder = BASE/key/arm
    source = folder/"eval.json"
    inputs = BASE/key/"eval.json"
    grades = read(folder/"eval_grades.json")
    assert grades["source"] == sha(source) and grades["inputs"] == sha(inputs)
    responses = bound(inputs, source)["rows"]
    questions = load_benchmark_rows(["MATH-500", "AIME2025"])
    warnings = Warnings()
    logging.getLogger().addHandler(warnings)
    retry, diff = [], []
    for i, (q, r, orig) in enumerate(zip(questions, responses, grades["rows"], strict=True)):
        assert orig["q"] == q["question_id"] and orig["seed"] == 42+q["sample_index"]
        texts = {"correct": r["text"]}
        box = final_boxed_answer(r["text"])
        if box and orig["stop"] == "stop":
            texts["strict"] = box
        gold = r"\boxed{" + str(q["ground_truth"]) + "}"
        for field, text in texts.items():
            warnings.timeouts = 0
            val = bool(_verify_in_subprocess(gold, text))
            if val != orig[field]:
                diff.append([i, field, val])
            if warnings.timeouts:
                print("timeout", i, field, orig["stop"], warnings.timeouts, flush=True)
                retry.append((i, field, val, gold, text, warnings.timeouts))
    audit = []
    for i, field, val, gold, text, n in retry:
        warnings.timeouts = 0
        gs = parse(gold, (LatexExtractionConfig(),))
        ps = parse(text, (ExprExtractionConfig(), LatexExtractionConfig()))
        new = any(verify(g, p, timeout_seconds=30) for p in ps for g in gs)
        audit.append(dict(row=i, field=field, original=val, extended=new,
                          warnings=n, extended_warnings=warnings.timeouts))
    print("changed on replay", diff, "rechecked", audit)
    save(folder/"comparison_recheck.json", dict(source=sha(source), differences=diff, retry=audit))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("student", choices=MODELS)
    p.add_argument("arm")
    opts = p.parse_args()
    activate_verl()
    run(opts.student, opts.arm)

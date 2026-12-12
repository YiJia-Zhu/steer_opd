"""Apply the training reference and student filters to the new held-out batches."""

import json
from dynamic_sv import DEFAULT_DAPO_REFERENCE_ROLLOUTS
from p1_student import OUT, DIAG
from steer_opd.resumable_core import ROOT, read_json, atomic_json, digest
from steer_opd.training.verl_entry import activate_verl
from steer_opd.training.p0_protocol import graded_correct


def main():
    activate_verl()
    questions = read_json(DIAG)[:128]
    gold = {q["id"]: q["answer"] for q in questions}
    for pool in ("dapo_n14336_all_train_v1", "dapo_probe_n1024_v1"):
        assert not set(gold).intersection(
            q["id"]
            for q in read_json(ROOT / "data/opd" / pool / "questions_source.json")
        )
    teacher = {}
    for line in (ROOT / DEFAULT_DAPO_REFERENCE_ROLLOUTS).open():
        if not line.startswith("{"):
            continue
        r = json.loads(line.rstrip(",\n"))
        if r["id"] in gold:
            assert r["steering"] is False and r["answer"] == gold[r["id"]]
            teacher[r["id"]] = r
    assert teacher.keys() == gold.keys()
    refs = {}
    for q in questions:
        r = teacher[q["id"]]
        assert q["question"] == r["question"]
        ok = (
            r["finish_reason"] == "stop"
            and r["stop_reason"] != "repetition_detected"
            and graded_correct(r["text"], q["answer"])
        )
        refs[q["id"]] = dict(text=r["text"], positive=ok)
    print("teacher positives", sum(v["positive"] for v in refs.values()), flush=True)
    atomic_json(OUT / "refs.json", refs)
    data = read_json(OUT / "student.json")
    rows = data["rows"]
    assert [(r["id"], r["seed"]) for r in rows] == [
        (q["id"], s) for q in questions for s in range(42, 46)
    ]
    flags = [
        r["finish"] == "stop" and graded_correct(r["text"], gold[r["id"]]) for r in rows
    ]
    print("student positives", sum(flags), flush=True)
    atomic_json(OUT / "positive.json", dict(flags=flags, binding=digest(data)))


if __name__ == "__main__":
    main()

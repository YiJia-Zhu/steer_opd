"""Recover early proxy inputs using the cached first-batch rollouts and training grader."""

import json
import torch
from dynamic_sv import DEFAULT_DAPO_REFERENCE_ROLLOUTS
from theta_probe import OUT
from p1_student import ROOT, atomic_json, read_json
from steer_opd.training.verl_entry import activate_verl
from steer_opd.training.p0_protocol import graded_correct


def main():
    activate_verl()
    cache = OUT.parent / "step1_inbatch_cache"
    qs = read_json(cache / "step1_questions.json")
    rows = torch.load(cache / "trajectories.pt", map_location="cpu", weights_only=True)
    lookup = {q["id"]: q for q in qs}
    refs = {}
    for line in (ROOT / DEFAULT_DAPO_REFERENCE_ROLLOUTS).open():
        if not line.startswith("{"):
            continue
        r = json.loads(line.rstrip(",\n"))
        if r["id"] in lookup:
            assert r["question"] == lookup[r["id"]]["question"]
            refs[r["id"]] = dict(
                text=r["text"],
                positive=r["finish_reason"] == "stop"
                and graded_correct(r["text"], r["answer"]),
            )
    assert refs.keys() == lookup.keys()
    data = [
        dict(
            id=r["question_id"],
            seed=r["seed"],
            text=r["text"],
            positive=bool(r["correct"] and r["normal_eos"]),
        )
        for r in rows
    ]
    print(
        len(data),
        len({r["id"] for r in data if r["positive"] and refs[r["id"]]["positive"]}),
    )
    atomic_json(OUT / "early.json", dict(qs=qs, refs=refs, rows=data))


if __name__ == "__main__":
    main()

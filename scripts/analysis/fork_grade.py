"""Apply P1 normal-stop and boxed math answer checks to paired completions."""

from hashlib import sha256
from fork_cases import OUT, DIAG
from steer_opd.resumable_core import read_json, atomic_json
from steer_opd.training.verl_entry import activate_verl
from steer_opd.training.p0_protocol import graded_correct
from steer_opd.sft_baseline import final_boxed_answer


def main():
    activate_verl()
    rows = read_json(OUT / "cases.json")
    gold = {q["id"]: q["answer"] for q in read_json(DIAG)}
    trial = read_json(OUT / "rollout.json")
    assert trial["binding"] == sha256((OUT / "cases.json").read_bytes()).hexdigest()
    extra = read_json(OUT / "aime_cases.json")
    assert (
        trial["aime_binding"]
        == sha256((OUT / "aime_cases.json").read_bytes()).hexdigest()
    )
    gold.update({r["id"]: r["gold"] for r in extra})
    rows.extend(extra)
    grades = []
    for record in trial["rows"]:
        j = record["j"]
        answer = record["prefix"] + record["text"]
        label = gold[rows[j]["id"]]
        correct = record["finish"] == "stop" and graded_correct(answer, label)
        grades.append(
            dict(
                j=j,
                seed=record["seed"],
                arm=record["arm"],
                gold=label,
                answer=final_boxed_answer(answer),
                correct=correct,
                finish=record["finish"],
                length=record["length"],
            )
        )
    split = len(rows) - len(extra)
    atomic_json(
        OUT / "grades.json",
        dict(binding=trial["binding"], rows=[r for r in grades if r["j"] < split]),
    )
    atomic_json(
        OUT / "aime_grades.json",
        dict(
            binding=trial["aime_binding"],
            rows=[dict(r, j=r["j"] - split) for r in grades if r["j"] >= split],
        ),
    )
    print("Graded", len(grades))


if __name__ == "__main__":
    main()

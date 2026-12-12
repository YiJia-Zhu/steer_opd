"""Verify all masks and use the repository's sampled, span-mean OPD loss."""

import sys

import torch
from study import ARMS, BASE, OUT, digest, read_json

from steer_opd.p0_reference import TOKENIZER
from steer_opd.p0_screen import load_codec
from steer_opd.resumable_core import atomic_torch
from steer_opd.training.losses import distillation_loss, training_alignment


def load(file):
    return torch.load(OUT / file, weights_only=True, map_location="cpu")


def main(name):
    torch.set_num_threads(2)
    sc, tc = load_codec(BASE), load_codec(TOKENIZER)
    plan = load(name + "_plan.pt")
    src = read_json(OUT / (name + ".json"))
    assert digest(src) == plan["source"]
    arms = ARMS if name == "train17" else [name.split("_")[1]]
    scores = {a: load(name + "_" + a + ".pt") for a in arms}
    for data in scores.values():
        assert data["source"] == plan["source"]
        assert data["alignments"] == [i["alignment"] for i in plan["items"]]
    inputs = []
    count = 0
    for j, (r, i) in enumerate(zip(src["rows"], plan["items"], strict=True)):
        assert (r["id"], r["seed"]) == (i["id"], i["seed"])
        eos = (
            r["last"]
            if r["finish"] == "stop"
            and r["last"] in sc.eos
            and r["stop_reason"] != "repetition_detected"
            else None
        )
        a = training_alignment(r["tokens"], sc, tc, sampled_stop_id=eos)
        assert (
            a["alignment_id"] == i["alignment"]
            and a["native_response_ids"]["teacher"] == i["tail"]
        )
        old = torch.tensor(r["logps"])
        advantages = {}
        for arm, data in scores.items():
            out = distillation_loss(
                a,
                old,
                data["scores"][j],
                response_mask=torch.arange(len(old)) < i["keep"],
            )
            assert torch.equal(out.alignment_mask, i["mask"])
            advantages[arm] = out.advantages
        inputs.append(
            dict(
                id=r["id"],
                tokens=torch.tensor(r["prompt"] + r["tokens"]),
                old=old,
                mask=i["mask"],
                adv=advantages,
            )
        )
        count += int(i["mask"].sum())
    avg = {}
    if "raw" in arms:
        for key in arms:
            avg[key] = (
                sum(
                    float((r["adv"][key] - r["adv"]["raw"]).abs().sum()) for r in inputs
                )
                / count
            )
        assert avg["orig"] > 0
    atomic_torch(
        OUT / (name + "_inputs.pt"),
        dict(rows=inputs, source=plan["source"], valid=count, avg=avg),
    )
    print(name, count, "teacher absolute shift", avg, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

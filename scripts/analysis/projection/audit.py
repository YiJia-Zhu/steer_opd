"""Rebuild the projected direction from the persisted unsteered question means."""

from pathlib import Path

import numpy as np
import torch
from axes import directions, unit
from study import OUT, SOURCE, A, digest, lock_json, read_json


def load(key):
    return torch.load(OUT / key, map_location="cpu", weights_only=True)


def main():
    torch.set_num_threads(4)
    history = load("history.pt")
    ids = history["ids"]
    before, now = history["hist"]
    assert ids == sorted(before.keys() & now.keys())
    assert history["spec"]["questions"] == digest(A)
    v = load("train17_axes.pt")
    g = v["d"]["orig"]
    a, b = [torch.stack([h[k] for k in ids]) for h in (before, now)]
    p = unit(b.mean(0)) - unit(a.mean(0))
    torch.testing.assert_close(p, history["p"])
    r, z, status = directions(g, p)
    assert status == "history"
    torch.testing.assert_close(r, v["d"]["project"])
    torch.testing.assert_close(z, v["d"]["random"])
    assert not set(ids) & set(v["info"]["stats"]["fit_ids"])

    def measure(index):
        p = unit(b[index].mean(1)) - unit(a[index].mean(1))
        e = unit(p)
        chord = g[None, :] - (e @ g)[:, None] * e
        return unit(chord)

    generator = torch.Generator().manual_seed(42)
    split = torch.rand(2000, len(ids), generator=generator).argsort(1)
    left = measure(split[:, : len(ids) // 2])
    right = measure(split[:, len(ids) // 2 :])
    cos = (left * right).sum(-1)
    # Verify generation requests, the archived model used for inference, and the protocol.
    cfg = read_json(SOURCE / "metadata/verl_config.json")["steer_opd"]
    s16 = read_json(OUT / "s16_input.json")
    teacher = cfg["assets"]["model_content_ids"]["teacher"]
    assert cfg["sampling_policy"]["temperature"] == s16["sampling"]["temperature"]
    assert s16["path"] == read_json(OUT / "train17_input.json")["path"]
    receipt = read_json(Path(s16["path"]).parent / "complete.json")
    assert (
        Path(receipt["source"]["checkpoint"]) == SOURCE / "checkpoints/global_step_16"
    )
    assert read_json(OUT / "cal.json")["err"] < 1e-6
    assert read_json(OUT / "train17.json")["binding"] == digest(
        read_json(OUT / "train17_input.json")
    )
    log = dict(
        step=16,
        history=history["spec"],
        common=len(ids),
        base=cfg["assets"]["model_content_ids"]["student"],
        s16=receipt,
        teacher=teacher,
        history_split_axis_cos_10_50_90=np.quantile(
            cos.numpy(), [0.1, 0.5, 0.9]
        ).tolist(),
        teacher_reference=cfg["sv_reference_rollouts"],
        training_alignment_digest=digest(
            [i["alignment"] for i in load("train17_plan.pt")["items"]]
        ),
    )
    print("History half-split residual cosine", log["history_split_axis_cos_10_50_90"])
    lock_json("audit.json", log)


if __name__ == "__main__":
    main()

"""Shared input identities for the Step 16 projection experiment."""

import os
from hashlib import sha256
from pathlib import Path

from steer_opd.resumable_core import ROOT, atomic_json, digest, read_json

OUT = Path(os.environ["PROJECTION_OUTPUT"])
BASE = ROOT / "assets/models/Qwen3-4B"
SUITE = (
    ROOT
    / "outputs/step_5_eval/math500_suite/dapo_formal_spherical_vmf_axis_a020_lr1e6_step24"
)
SOURCE = Path(read_json(SUITE / "summary.json")["run_dir"])
ARMS = ("raw", "orig", "project", "weak", "random")


def rank(key):
    return sha256(("sphvmf-history-42/" + key).encode()).hexdigest()


def questions(name):
    return read_json(ROOT / "data/opd" / name / "questions_source.json")


TRAIN = {q["id"]: q for q in questions("dapo_n14336_all_train_v1")[:1024]}
A = sorted(questions("dapo_probe_n1024_v1"), key=lambda q: rank(q["id"]))[:64]
DIAG = questions("dapo_diag_n1024_v1")
assert len({q["question_hash"] for q in [*TRAIN.values(), *A, *DIAG]}) == len(
    TRAIN
) + len(A) + len(DIAG)
assert len(set(TRAIN) | {q["id"] for q in A + DIAG}) == len(TRAIN) + len(A) + len(DIAG)


def batch(step):
    info = read_json(SOURCE / f"metadata/rollout_seeds/train_step_{step:06d}.json")
    rows = [
        (TRAIN[k], seed)
        for k, seed in zip(info["question_ids"], info["seeds"], strict=True)
    ]
    assert (
        len(rows) == 128
        and len({q["id"] for q, _ in rows}) == 32
        and info["status"] == "completed"
    )
    return rows


def lock_json(name, data):
    path = OUT / name
    if path.exists():
        assert digest(read_json(path)) == digest(data), f"Inputs changed at {path}"
    else:
        atomic_json(path, data)

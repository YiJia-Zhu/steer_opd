"""Build the teacher-passing DAPO training pool strictly inside the [2048, 16384) train partition."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "runtime/training"))

from dynamic_sv import DEFAULT_DAPO_REFERENCE_ROLLOUTS, filter_passing_teacher_references, load_reference_rollouts
from steer_opd.resumable_core import atomic_json, read_json
from steer_opd.training.verl_entry import activate_verl


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    activate_verl()
    data_root = ROOT / "data/opd"
    src_dir = data_root / "dapo_n14336_all_train_v1"
    probe_dir = data_root / "dapo_probe_n1024_v1"
    diag_dir = data_root / "dapo_diag_n1024_v1"

    train_questions = read_json(src_dir / "questions_source.json")
    probe_ids = {q["id"] for q in read_json(probe_dir / "questions_source.json")}
    diag_ids = {q["id"] for q in read_json(diag_dir / "questions_source.json")}

    ref_rows, ref_sha, model_id, ref_health = load_reference_rollouts(
        DEFAULT_DAPO_REFERENCE_ROLLOUTS, return_health=True
    )
    passing_ids = set(
        filter_passing_teacher_references(ref_rows, train_questions, reference_health=ref_health) or []
    )
    passing_rows = [q for q in train_questions if q["id"] in passing_ids]
    if not passing_rows:
        raise RuntimeError("No teacher-passing questions found in dapo_n14336_all_train_v1")

    # Truncate tail to largest multiple of 32 (batch_size=32), then split tail 2048 for SFT cold-start.
    batch_size = 32
    sft_n = 2048
    kept_n = (len(passing_rows) // batch_size) * batch_size
    opd_n = kept_n - sft_n
    if opd_n <= 0 or opd_n % batch_size != 0:
        raise RuntimeError(f"Invalid OPD/SFT split sizes: opd_n={opd_n}, sft_n={sft_n}")
    kept_rows = passing_rows[:kept_n]
    overflow_ids = [q["id"] for q in passing_rows[kept_n:]]
    opd_rows = kept_rows[:opd_n]
    sft_rows = kept_rows[opd_n:]
    opd_ids = [q["id"] for q in opd_rows]
    sft_ids = [q["id"] for q in sft_rows]

    assert len(opd_ids) == len(set(opd_ids)) == opd_n
    assert len(sft_ids) == len(set(sft_ids)) == sft_n
    assert not (set(opd_ids) & set(sft_ids)), "Overlap between OPD and SFT splits"
    assert not ((set(opd_ids) | set(sft_ids)) & probe_ids), "Overlap with probe_1024"
    assert not ((set(opd_ids) | set(sft_ids)) & diag_ids), "Overlap with diag_1024"

    opd_dir = data_root / f"dapo_tpass_n{opd_n}_opd_train_v1"
    opd_dir.mkdir(parents=True, exist_ok=True)
    opd_q_path = opd_dir / "questions_source.json"
    atomic_json(opd_q_path, opd_rows)
    opd_q_sha = file_sha256(opd_q_path)
    opd_t_path = opd_dir / "train_ids.json"
    atomic_json(
        opd_t_path,
        {
            "schema": "all_training_questions_v1",
            "train_ids": opd_ids,
            "seed": 42,
            "source_sha256": opd_q_sha,
            "uses_test": False,
            "scope": f"dapo_opd_teacher_pass_train_{opd_n}",
        },
    )
    opd_t_sha = file_sha256(opd_t_path)

    sft_dir = data_root / f"dapo_tpass_n{sft_n}_sft_train_v1"
    sft_dir.mkdir(parents=True, exist_ok=True)
    sft_q_path = sft_dir / "questions_source.json"
    atomic_json(sft_q_path, sft_rows)
    sft_q_sha = file_sha256(sft_q_path)
    sft_t_path = sft_dir / "train_ids.json"
    atomic_json(
        sft_t_path,
        {
            "schema": "all_training_questions_v1",
            "train_ids": sft_ids,
            "seed": 42,
            "source_sha256": sft_q_sha,
            "uses_test": False,
            "scope": f"dapo_sft_teacher_pass_train_{sft_n}",
        },
    )
    sft_t_sha = file_sha256(sft_t_path)

    manifest = {
        "schema": "dapo_teacher_pass_opd_sft_split_v1",
        "source_train_pool": "data/opd/dapo_n14336_all_train_v1",
        "source_train_questions": len(train_questions),
        "teacher_reference_rollouts": DEFAULT_DAPO_REFERENCE_ROLLOUTS,
        "teacher_reference_sha256": ref_sha,
        "teacher_model_content_id": model_id,
        "filter_rule": "finish_reason in (None, 'stop') and stop_reason != 'repetition_detected' and graded_correct == True",
        "total_teacher_passing_in_train_14336": len(passing_rows),
        "batch_alignment_multiple": batch_size,
        "kept_questions": kept_n,
        "overflow_passing_count": len(overflow_ids),
        "overflow_passing_ids": overflow_ids,
        "opd_train_dir": str(opd_dir.relative_to(ROOT)),
        "opd_train_questions": opd_n,
        "opd_questions_sha256": opd_q_sha,
        "opd_train_ids_sha256": opd_t_sha,
        "sft_train_dir": str(sft_dir.relative_to(ROOT)),
        "sft_train_questions": sft_n,
        "sft_questions_sha256": sft_q_sha,
        "sft_train_ids_sha256": sft_t_sha,
        "output_dir": str(opd_dir.relative_to(ROOT)),
        "questions_sha256": opd_q_sha,
        "train_ids_sha256": opd_t_sha,
        "zero_overlap_verified_against": [
            str(sft_dir.relative_to(ROOT)),
            "data/opd/dapo_probe_n1024_v1",
            "data/opd/dapo_diag_n1024_v1",
        ],
    }
    atomic_json(data_root / "dapo_tpass_splits_manifest_v1.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

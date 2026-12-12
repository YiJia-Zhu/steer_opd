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

    # Truncate tail to largest multiple of 32 (batch_size=32) so no tail questions are ever dropped.
    batch_size = 32
    kept_n = (len(passing_rows) // batch_size) * batch_size
    kept_rows = passing_rows[:kept_n]
    overflow_ids = [q["id"] for q in passing_rows[kept_n:]]
    kept_ids = [q["id"] for q in kept_rows]

    assert len(kept_ids) == len(set(kept_ids)) == kept_n
    assert kept_n % batch_size == 0
    assert not (set(kept_ids) & probe_ids), "Overlap with probe_1024"
    assert not (set(kept_ids) & diag_ids), "Overlap with diag_1024"

    out_dir = data_root / f"dapo_tpass_n{kept_n}_all_train_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    q_path = out_dir / "questions_source.json"
    atomic_json(q_path, kept_rows)
    q_sha = file_sha256(q_path)
    t_path = out_dir / "train_ids.json"
    atomic_json(
        t_path,
        {
            "schema": "all_training_questions_v1",
            "train_ids": kept_ids,
            "seed": 42,
            "source_sha256": q_sha,
            "uses_test": False,
            "scope": f"dapo_opd_teacher_pass_train_{kept_n}",
        },
    )
    t_sha = file_sha256(t_path)

    manifest = {
        "schema": "dapo_teacher_pass_train_pool_v1",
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
        "output_dir": str(out_dir.relative_to(ROOT)),
        "questions_sha256": q_sha,
        "train_ids_sha256": t_sha,
        "zero_overlap_verified_against": [
            "data/opd/dapo_probe_n1024_v1",
            "data/opd/dapo_diag_n1024_v1",
        ],
    }
    atomic_json(data_root / "dapo_tpass_splits_manifest_v1.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

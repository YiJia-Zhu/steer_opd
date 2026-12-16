"""Tests for minimal privacy-sanitized runner export and bidirectional translation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/privacy"))

from export_runner import export_runner, scan_for_leaks, translate_config_dict_to_runner
from mapping import FORBIDDEN_RESEARCH_TERMS, MINIMAL_FILE_MAP, validate_bijections
from translate_runner import (
    lookup_term,
    mirror_runner_dir,
    render_mapping_markdown,
    reverse_translate_text,
    translate_config_dict_from_runner,
)

SPHERICAL_CONFIGS = (
    ROOT / "configs/opd/dapo_tpass_quick_sphvmf_lda_axis_l35_a035_full.json",
    ROOT / "configs/opd/dapo_quick_spherical_contraction_l35_full.json",
)


def test_all_mapping_tables_are_bijective():
    validate_bijections()


def test_mapping_doc_is_in_sync():
    doc = ROOT / "docs/runner_privacy_mapping.md"
    assert doc.is_file()
    assert doc.read_text() == render_mapping_markdown()


def test_config_roundtrip_on_real_configs():
    sample_configs = [
        ROOT / "configs/opd/dapo_vanilla_quick_step2_lr1e5_maskrep.json",
        ROOT / "configs/opd/dapo_quick_sphvmf_axis_l35_a020_full.json",
        *SPHERICAL_CONFIGS,
        ROOT / "configs/opd/dapo_tpass_vanilla_step2.json",
        ROOT / "configs/opd/dapo_tpass_v7_step2.json",
        ROOT / "configs/opd/dapo_tpass_v71_step2.json",
        ROOT / "configs/opd/dapo_tpass_v72_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76b_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76c_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76d_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76f_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76null_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76g_step2.json",
        ROOT / "configs/opd/dapo_tpass_v7_step24.json",
        ROOT / "configs/opd/dapo_tusteer_quick_step2_lr1e5_slerp008_ht05_maskrep.json",
        ROOT / "configs/opd/dapo_v4_1b_formal_step24_lr1e6_q80_slerp005_maskrep.json",
        ROOT / "configs/opd/dapo_gf_dualsv_quick_step2_lr1e5_def010_term008_maskrep.json",
    ]
    for path in sample_configs:
        if not path.is_file():
            continue
        orig = json.loads(path.read_text())
        runner_cfg = translate_config_dict_to_runner(orig)
        runner_text = json.dumps(runner_cfg)
        for forbidden in ("steer_opd", "deficit_slerp", "spherical_vmf", "spherical_contraction", "zeroleak", "eqdepth_disc", "compass_opd"):
            assert forbidden not in runner_text, f"{forbidden} leaked in translated {path.name}"
        reg = {runner_cfg["run_name"]: {"main_run_name": orig["run_name"]}}
        restored = translate_config_dict_from_runner(runner_cfg, registry=reg)
        assert restored == orig, f"Roundtrip mismatch for {path.name}"


def test_reverse_translation_logs_tracebacks_and_output_dir(tmp_path: Path):
    reg = {"fast_abc1234567": {"main_run_name": "dapo_quick_sphvmf_axis_l35_a020_full"}}
    sample_log = (
        'Traceback (most recent call last):\n'
        '  File "/node/baselines_v2/src/rt_core/engine/batch_cal.py", line 1206, in adjust_token_scores\n'
        '  File "/node/baselines_v2/src/rt_core/plugin_hooks.py", line 224, in _reg_gate_op\n'
        'ValueError: rt_op_08 failed for fast_abc1234567 with --cal-g1 and op_j\n'
    )
    translated = reverse_translate_text(sample_log, registry=reg)
    assert "runtime/training/dynamic_sv.py" in translated
    assert "apply_zeroleak_sv_offload" in translated
    assert "src/steer_opd/easysteer_plugin.py" in translated
    assert "steer_opd_spherical_vmf_axis" in translated
    assert "--sv-zeroleak-gamma" in translated
    assert "spherical_vmf_axis" in translated
    assert "dapo_quick_sphvmf_axis_l35_a020_full" in translated

    # Build a synthetic runner output tree and verify dir-from-runner mirroring
    run_dir = tmp_path / "runner_out" / "fast_abc1234567"
    (run_dir / "meta").mkdir(parents=True)
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "eval" / "stat").mkdir(parents=True)
    (run_dir / "diag").mkdir(parents=True)
    (run_dir / "checkpoints" / "global_step_2").mkdir(parents=True)
    (run_dir / "checkpoints" / "global_step_2" / "model.safetensors").write_bytes(b"bin")
    (run_dir / "meta" / "spec.json").write_text(json.dumps({
        "output": "outputs/runs/fast_abc1234567",
        "training_loss": {"loss_type": "loss_a"},
        "settings": {"run_name": "fast_abc1234567", "operator": "op_j", "alpha": 0.2, "layer_id": 35, "total_steps": 2, "train_batch_size": 32, "learning_rate": 1e-5},
    }))
    (run_dir / "logs" / "events.jsonl").write_text(
        json.dumps({"event": "ev_cal_vec", "step": 1}) + "\n"
        + json.dumps({"event": "phase_end", "phase": "ph_cal_score", "status": "completed"}) + "\n"
    )
    (run_dir / "eval" / "stat" / "s_2.json").write_text(json.dumps({"eval/MATH-500/acc": 0.65}))
    (run_dir / "diag" / "latest.json").write_text(json.dumps({"ref_mode": "ref_mode_b"}))

    mirror_dir = tmp_path / "readable" / "fast_abc1234567"
    summary = mirror_runner_dir(run_dir, mirror_dir, registry=reg)
    assert summary.is_file()
    assert (mirror_dir / "metadata" / "plan.json").is_file()
    assert (mirror_dir / "logs" / "training_events.jsonl").is_file()
    assert (mirror_dir / "evaluation" / "metrics" / "step_2.json").is_file()
    assert (mirror_dir / "overlap" / "latest.json").is_file()
    assert (mirror_dir / "checkpoints" / "global_step_2" / "model.safetensors").is_symlink()

    ev_text = (mirror_dir / "logs" / "training_events.jsonl").read_text()
    assert "dynamic_sv_direction" in ev_text
    assert "dynamic_sv_teacher_scoring" in ev_text
    plan_text = (mirror_dir / "metadata" / "plan.json").read_text()
    assert "traditional_opd" in plan_text
    assert "spherical_vmf_axis" in plan_text

    assert any(v == "rt_op_08" for _, _, v in lookup_term("steer_opd_spherical_vmf_axis"))
    assert any(k == "dynamic_sv_direction" for _, k, _ in lookup_term("ev_cal_vec"))


def test_export_runner_and_cpu_check(tmp_path: Path):
    exported = tmp_path / "runner"
    stats = export_runner(None, exported, verify=True)
    assert stats["files"] >= len(MINIMAL_FILE_MAP)
    assert scan_for_leaks(exported) == []

    # Verify core exported modules import cleanly and run_paths uses neutral outputs/runs/
    python_bin = ROOT / ".venv-opd/bin/python"
    py = str(python_bin) if python_bin.is_file() else sys.executable
    env = {**os.environ, "PYTHONPATH": str(exported / "src"), "CUDA_VISIBLE_DEVICES": ""}
    check_code = (
        "import rt_core.plugin_hooks as ph\n"
        "import rt_core.score_backend as sb\n"
        "import rt_core.vec_ops as vo\n"
        "import rt_core.engine.run_paths as rp\n"
        "import rt_core.engine.base_defaults as bd\n"
        "assert ph.ALGORITHM == 'rt_op_01'\n"
        "assert ph.ALGO_OP_08 == 'rt_op_08'\n"
        "assert sb._CONCEPT_PAIR_ALGOS['op_l'] == ph.ALGO_OP_10 == 'rt_op_10'\n"
        "assert sb._CONCEPT_PAIR_ALGOS['op_m'] == ph.ALGO_OP_11 == 'rt_op_11'\n"
        "assert ph.op_l is vo.op_l and ph.op_m is vo.op_m\n"
        "vo.validate_operator('op_j', 0.2)\n"
        "out = rp.training_output_dir({'out_root': 'outputs'}, 'fast_demo01', 'default')\n"
        "assert out.as_posix().endswith('/outputs/runs/fast_demo01'), out\n"
        "assert bd.defaults()['actor_rollout_ref.actor.ppo_epochs'] == 1\n"
        "assert bd.provenance()['adaptations'] == {}\n"
    )
    subprocess.run([py, "-c", check_code], cwd=exported, env=env, check=True)

    subprocess.run([py, "scripts/run_eval_suite.py", "--help"], cwd=exported, env=env, check=True,
                   capture_output=True)
    # End-to-end CPU `--check` dry-run on translated dynamic and vanilla configs
    # using synthetic 1024-question pool & benchmark fixtures inside the exported runner.
    train_dir = exported / "local/train"
    train_dir.mkdir(parents=True)
    questions = [{"id": f"q{i:04d}", "question": f"Compute {i} + 1.", "answer": str(i+1)} for i in range(1024)]
    (train_dir / "questions_source.json").write_text(json.dumps(questions))
    math_dir = exported / "assets/datasets/MATH-500"
    math_dir.mkdir(parents=True)
    (math_dir / "test.jsonl").write_text(
        "\n".join(json.dumps({"problem": f"Bench M {i}", "answer": str(i)}) for i in range(500)) + "\n"
    )
    aime_dir = exported / "assets/datasets/AIME2025"
    aime_dir.mkdir(parents=True)
    for part in ("I", "II"):
        (aime_dir / f"aime2025-{part}.jsonl").write_text(
            "\n".join(json.dumps({"question": f"Bench A {part} {i}", "answer": str(i)}) for i in range(15)) + "\n"
        )

    ref_path = exported / "local/gen_records.json"
    ref_path.write_text(json.dumps([
        {"id": q["id"], "question": q["question"], "text": "1", "model_content_id": "m_ref_01", "cal": False}
        for q in questions
    ]))

    for src_cfg_path in (
        ROOT / "configs/opd/dapo_vanilla_quick_step2_lr1e5_maskrep.json",
        ROOT / "configs/opd/dapo_quick_sphvmf_axis_l35_a020_full.json",
        ROOT / "configs/opd/dapo_spherical_vmf_axis_step24_lr1e6_l35_a020_pref512_full_maskrep.json",
        *SPHERICAL_CONFIGS,
        ROOT / "configs/opd/dapo_tpass_vanilla_step2.json",
        ROOT / "configs/opd/dapo_tpass_v7_step2.json",
        ROOT / "configs/opd/dapo_tpass_v71_step2.json",
        ROOT / "configs/opd/dapo_tpass_v72_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76b_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76c_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76d_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76f_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76null_step2.json",
        ROOT / "configs/opd/dapo_tpass_v76g_step2.json",
        ROOT / "configs/opd/dapo_tpass_v7_step24.json",
    ):
        if not src_cfg_path.is_file():
            continue
        raw_cfg = json.loads(src_cfg_path.read_text())
        runner_cfg = translate_config_dict_to_runner(raw_cfg)
        runner_cfg["data_dir"] = "local/train"
        if "aux_index" in runner_cfg["training"]:
            import hashlib
            runner_cfg["training"]["aux_index"] = "local/index.json"
            (exported / "local/index.json").write_text(json.dumps({
                "ref_records": "local/gen_records.json",
                "teacher_reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
                "teacher_model_content_id": "m_ref_01", "output_dir": "local/train",
            }))
        if "ref_records" in runner_cfg:
            runner_cfg["ref_records"] = "local/gen_records.json"
        cfg_file = exported / f"local/{runner_cfg['run_name']}.json"
        cfg_file.write_text(json.dumps(runner_cfg, indent=2))
        proc = subprocess.run(
            [py, "scripts/run_job.py", str(cfg_file), "--check"],
            cwd=exported,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"run_job.py --check failed for {src_cfg_path.name}:\n{proc.stderr}"
        plan_out = json.loads(proc.stdout)
        assert plan_out["plan"]["output"].endswith(f"/outputs/runs/{runner_cfg['run_name']}")
        for term in FORBIDDEN_RESEARCH_TERMS:
            assert term not in proc.stdout, f"Forbidden term {term!r} leaked in --check plan JSON"

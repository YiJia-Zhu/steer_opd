"""Single source of truth for main <-> runner privacy mappings.

Every table in this module is strictly bijective (1-to-1) so that:
1. ``export_runner.py`` deterministically builds a minimal, sanitized runner tree.
2. ``translate_runner.py`` converts main configs/commands -> runner form AND
   reverse-translates runner logs, outputs, filenames, events, and tracebacks
   back to main-repo readable names.
3. ``docs/runner_privacy_mapping.md`` is generated directly from these tables.
"""

from __future__ import annotations

import hashlib
import re

# ---------------------------------------------------------------------------
# 1. Minimal allowlisted file map: main_rel_path -> runner_rel_path
# ---------------------------------------------------------------------------
# Only files strictly required for remote GPU execution (OPD training,
# evaluation, teacher rollout generation, and runtime bootstrap/check).
MINIMAL_FILE_MAP: dict[str, str] = {
    "scripts/dapo_benchmarks.py": "scripts/eval_tasks.py",
    "runtime/training/v7.py": "runtime/engine/batch_rule.py",
    "runtime/training/v7.patch": "runtime/engine/batch_rule.patch",
    "runtime/training/extend.patch": "runtime/engine/continue_run.patch",
    "runtime/training/external_evaluation.patch": "runtime/engine/eval_sep.patch",
    ".gitignore": ".gitignore",
    # Config templates (sanitized at export time)
    "configs/ablation.json": "configs/templates/base_env.json",
    "configs/opd/vanilla_quick.json": "configs/templates/mode_a_fast.json",
    "configs/opd/vanilla_formal.json": "configs/templates/mode_a_full.json",
    "configs/opd/dynamic_quick.json": "configs/templates/mode_b_fast.json",
    "configs/opd/dynamic_formal.json": "configs/templates/mode_b_full.json",
    "configs/opd/static_quick.json": "configs/templates/mode_c_fast.json",
    "configs/opd/static_formal.json": "configs/templates/mode_c_full.json",
    # Reference manifests
    "ref/easysteer_runtime/manifest.json": "ref/backend_manifest.json",
    "ref/implementation_sources/rethinking_comparison.json": "ref/runtime_defaults.json",
    # Runtime plugin & patches
    "runtime/easysteer_plugin/.gitignore": "runtime/plugin/.gitignore",
    "runtime/easysteer_plugin/pyproject.toml": "runtime/plugin/pyproject.toml",
    "runtime/baselines/native_training.patch": "runtime/base/base_train.patch",
    "runtime/training/actor_linear_backward.py": "runtime/engine/linear_bwd.py",
    "runtime/training/actor_linear_backward.patch": "runtime/engine/linear_bwd.patch",
    "runtime/training/dynamic_sv.py": "runtime/engine/batch_cal.py",
    "runtime/training/dynamic_sv.patch": "runtime/engine/batch_cal.patch",
    "runtime/training/evaluation_text.patch": "runtime/engine/eval_io.patch",
    "runtime/training/quick_opd.patch": "runtime/engine/fast_mode.patch",
    # Entry scripts (minimal remote execution surface)
    "scripts/runtime_env.sh": "scripts/env.sh",
    "scripts/prepare_training_runtime.py": "scripts/prep_runtime.py",
    "scripts/run_on_idle_gpus.py": "scripts/gpu_dispatch.py",
    "scripts/run_opd.py": "scripts/run_job.py",
    "scripts/run_opd.sh": "scripts/run_job.sh",
    "scripts/run_quick_opd.sh": "scripts/run_fast.sh",
    "scripts/run_dynamic_sv.sh": "scripts/run_mode_b.sh",
    "scripts/evaluate_opd.py": "scripts/run_eval.py",
    "scripts/eval_quick_suite.py": "scripts/run_eval_suite.py",
    "scripts/prepare_dapo_teacher_data.py": "scripts/prep_gen_data.py",
    "scripts/run_dapo_teacher.py": "scripts/run_gen.py",
    "scripts/run_dapo_teacher.slurm": "scripts/run_gen.slurm",
    "scripts/bootstrap_easysteer.py": "scripts/init_backend.py",
    "scripts/check_easysteer_runtime.py": "scripts/check_backend.py",
    # Core library: src/steer_opd/* -> src/rt_core/*
    "src/steer_opd/__init__.py": "src/rt_core/__init__.py",
    "src/steer_opd/artifact_paths.py": "src/rt_core/path_index.py",
    "src/steer_opd/artifact_reuse.py": "src/rt_core/cache_reuse.py",
    "src/steer_opd/batched_controlled.py": "src/rt_core/batch_exec.py",
    "src/steer_opd/checkpoint_identity.py": "src/rt_core/ckpt_hash.py",
    "src/steer_opd/compass_alignment.py": "src/rt_core/span_align.py",
    "src/steer_opd/compass_job.py": "src/rt_core/ref_job.py",
    "src/steer_opd/compass_scoring.py": "src/rt_core/ref_score.py",
    "src/steer_opd/direction_bank.py": "src/rt_core/vec_store.py",
    "src/steer_opd/easysteer_extraction.py": "src/rt_core/act_capture.py",
    "src/steer_opd/easysteer_plugin.py": "src/rt_core/plugin_hooks.py",
    "src/steer_opd/easysteer_static.py": "src/rt_core/score_backend.py",
    "src/steer_opd/easysteer_worker.py": "src/rt_core/backend_worker.py",
    "src/steer_opd/evaluation_text.py": "src/rt_core/eval_records.py",
    "src/steer_opd/execution_policy.py": "src/rt_core/exec_policy.py",
    "src/steer_opd/experiment_runtime.py": "src/rt_core/runtime_util.py",
    "src/steer_opd/extraction.py": "src/rt_core/seq_encode.py",
    "src/steer_opd/generation_policy.py": "src/rt_core/gen_policy.py",
    "src/steer_opd/math_data.py": "src/rt_core/task_data.py",
    "src/steer_opd/method_config.py": "src/rt_core/cfg_schema.py",
    "src/steer_opd/opd_evaluation.py": "src/rt_core/eval_runner.py",
    "src/steer_opd/operators.py": "src/rt_core/vec_ops.py",
    "src/steer_opd/overlap_tuning.py": "src/rt_core/stat_tune.py",
    "src/steer_opd/prefix_matching.py": "src/rt_core/prefix_map.py",
    "src/steer_opd/raw_additive.py": "src/rt_core/lin_ops.py",
    "src/steer_opd/resumable_core.py": "src/rt_core/core_io.py",
    "src/steer_opd/retention.py": "src/rt_core/retain_policy.py",
    "src/steer_opd/rollout_topk.py": "src/rt_core/topk_io.py",
    "src/steer_opd/sft_baseline.py": "src/rt_core/aux_base.py",
    "src/steer_opd/sft_opd_baseline.py": "src/rt_core/model_export.py",
    "src/steer_opd/stage_contracts.py": "src/rt_core/stage_spec.py",
    "src/steer_opd/stage_io.py": "src/rt_core/stage_fs.py",
    "src/steer_opd/static_masks.py": "src/rt_core/pos_masks.py",
    "src/steer_opd/static_screen.py": "src/rt_core/score_batch.py",
    "src/steer_opd/steering.py": "src/rt_core/vec_math.py",
    "src/steer_opd/strength_schedule.py": "src/rt_core/scale_sched.py",
    "src/steer_opd/sv_retention.py": "src/rt_core/vec_retain.py",
    # Training engine: src/steer_opd/training/* -> src/rt_core/engine/*
    "src/steer_opd/training/__init__.py": "src/rt_core/engine/__init__.py",
    "src/steer_opd/training/__main__.py": "src/rt_core/engine/__main__.py",
    "src/steer_opd/training/benchmarks.py": "src/rt_core/engine/eval_sets.py",
    "src/steer_opd/training/checkpoint_policy.py": "src/rt_core/engine/ckpt_policy.py",
    "src/steer_opd/training/config.py": "src/rt_core/engine/loss_cfg.py",
    "src/steer_opd/training/failure_report.py": "src/rt_core/engine/diag_report.py",
    "src/steer_opd/training/idle_launch.py": "src/rt_core/engine/gpu_launch.py",
    "src/steer_opd/training/losses.py": "src/rt_core/engine/loss_fn.py",
    "src/steer_opd/training/overlap_agent.py": "src/rt_core/engine/diag_agent.py",
    "src/steer_opd/training/overlap_agent.yaml": "src/rt_core/engine/diag_agent.yaml",
    "src/steer_opd/training/overlap_monitor.py": "src/rt_core/engine/diag_monitor.py",
    "src/steer_opd/training/p0_protocol.py": "src/rt_core/engine/eval_proto.py",
    "src/steer_opd/training/paths.py": "src/rt_core/engine/run_paths.py",
    "src/steer_opd/training/placement_probe.py": "src/rt_core/engine/slot_probe.py",
    "src/steer_opd/training/process_cleanup.py": "src/rt_core/engine/proc_clean.py",
    "src/steer_opd/training/resume_handover.py": "src/rt_core/engine/resume_io.py",
    "src/steer_opd/training/retention.py": "src/rt_core/engine/ckpt_retain.py",
    "src/steer_opd/training/rethinking_defaults.py": "src/rt_core/engine/base_defaults.py",
    "src/steer_opd/training/rollout_logprobs.py": "src/rt_core/engine/sample_lp.py",
    "src/steer_opd/training/rollout_routes.py": "src/rt_core/engine/sample_routes.py",
    "src/steer_opd/training/rollout_seeds.py": "src/rt_core/engine/sample_seeds.py",
    "src/steer_opd/training/rollout_token_trace.py": "src/rt_core/engine/tok_trace.py",
    "src/steer_opd/training/rollout_weight_transfer.py": "src/rt_core/engine/weight_sync.py",
    "src/steer_opd/training/run_verl.sh": "src/rt_core/engine/run_engine.sh",
    "src/steer_opd/training/scorer_client.py": "src/rt_core/engine/score_client.py",
    "src/steer_opd/training/scorer_service.py": "src/rt_core/engine/score_srv.py",
    "src/steer_opd/training/scoring.py": "src/rt_core/engine/score_prep.py",
    "src/steer_opd/training/scoring_request.py": "src/rt_core/engine/score_req.py",
    "src/steer_opd/training/self_contrastive.py": "src/rt_core/engine/aux_contrast.py",
    "src/steer_opd/training/shared_pool.py": "src/rt_core/engine/pool_sync.py",
    "src/steer_opd/training/sleep_engine.py": "src/rt_core/engine/idle_engine.py",
    "src/steer_opd/training/split_rollout.py": "src/rt_core/engine/split_gen.py",
    "src/steer_opd/training/storage.py": "src/rt_core/engine/disk_quota.py",
    "src/steer_opd/training/telemetry.py": "src/rt_core/engine/event_log.py",
    "src/steer_opd/training/verl_adapter.py": "src/rt_core/engine/train_adapt.py",
    "src/steer_opd/training/verl_agent.py": "src/rt_core/engine/gen_agent.py",
    "src/steer_opd/training/verl_agent.yaml": "src/rt_core/engine/gen_agent.yaml",
    "src/steer_opd/training/verl_entry.py": "src/rt_core/engine/train_entry.py",
    "src/steer_opd/training/verl_plan.py": "src/rt_core/engine/plan_builder.py",
    "src/steer_opd/training/verl_reward.py": "src/rt_core/engine/eval_grade.py",
    "src/steer_opd/training/verl_trainer.py": "src/rt_core/engine/train_loop.py",
}

# Tokenizer metadata directory copied verbatim under a neutral path if present
EXTRA_DIR_MAP: dict[str, str] = {
    "assets/metadata/Qwen3.5-35B-A3B": "assets/tok_ref",
}

# ---------------------------------------------------------------------------
# 2. Package & dotted-module map (derived + runtime injected modules)
# ---------------------------------------------------------------------------
def build_module_map() -> dict[str, str]:
    """Build exact dotted Python module mappings from MINIMAL_FILE_MAP."""
    mapping: dict[str, str] = {
        "steer_opd": "rt_core",
        "steer_opd.training": "rt_core.engine",
        "steer_opd.training.dynamic_sv": "rt_core.engine.batch_cal",
        "steer_opd.training.actor_linear_backward": "rt_core.engine.linear_bwd",
        "prepare_training_runtime": "prep_runtime",
        "steer_opd.training.v7": "rt_core.engine.batch_rule",
        "dapo_benchmarks": "eval_tasks",
        "run_full_pipeline": "full_pipeline_stub",
    }
    for src_rel, dst_rel in MINIMAL_FILE_MAP.items():
        if src_rel.startswith("src/") and src_rel.endswith(".py") and not src_rel.endswith("/__init__.py"):
            src_mod = src_rel[4:-3].replace("/", ".")
            dst_mod = dst_rel[4:-3].replace("/", ".")
            mapping[src_mod] = dst_mod
    return mapping


MODULE_MAP: dict[str, str] = build_module_map()

# ---------------------------------------------------------------------------
# 3. Plugin, algorithm IDs, operators, methods, schedules, losses, variants
# ---------------------------------------------------------------------------
PLUGIN_MAP: dict[str, str] = {
    "steer_opd_spherical_vmf_lda_proj_axis": "rt_op_12",
    "_steer_opd_spherical_vmf_lda_proj_axis": "_rt_op_12_flag",
    "steer_opd_spherical_vmf_lda_proto": "rt_op_13",
    "_steer_opd_spherical_vmf_lda_proto": "_rt_op_13_flag",
    "steer-opd-easysteer-plugin": "rt-core-plugin",
    "steer_opd_easysteer_plugin": "rt_core_plugin",
    "steer_opd_static": "rt_core_hooks",
    "steer_opd_slerp": "rt_op_01",
    "steer_opd_norm_add": "rt_op_02",
    "steer_opd_deficit_slerp": "rt_op_03",
    "steer_opd_unit_deficit_slerp": "rt_op_04",
    "steer_opd_bridge_deficit_slerp": "rt_op_05",
    "steer_opd_bridge2_deficit_slerp": "rt_op_06",
    "steer_opd_spherical_vmf_proto": "rt_op_07",
    "steer_opd_spherical_vmf_axis": "rt_op_08",
    "steer_opd_spherical_vmf_soft_axis": "rt_op_09",
    "steer_opd_spherical_vmf_lda_axis": "rt_op_10",
    "steer_opd_spherical_contraction": "rt_op_11",
    "_steer_opd_slerp": "_rt_op_01_flag",
    "_steer_opd_norm_add": "_rt_op_02_flag",
    "_steer_opd_deficit_slerp": "_rt_op_03_flag",
    "_steer_opd_unit_deficit_slerp": "_rt_op_04_flag",
    "_steer_opd_bridge_deficit_slerp": "_rt_op_05_flag",
    "_steer_opd_bridge2_deficit_slerp": "_rt_op_06_flag",
    "_steer_opd_spherical_vmf_proto": "_rt_op_07_flag",
    "_steer_opd_spherical_vmf_axis": "_rt_op_08_flag",
    "_steer_opd_spherical_vmf_soft_axis": "_rt_op_09_flag",
    "_steer_opd_spherical_vmf_lda_axis": "_rt_op_10_flag",
    "_steer_opd_spherical_contraction": "_rt_op_11_flag",
}

OPERATOR_MAP: dict[str, str] = {
    "spherical_vmf_lda_proj_axis": "op_n",
    "spherical_vmf_lda_proto": "op_o",
    "slerp": "op_a",
    "additive": "op_b",
    "norm_add": "op_c",
    "direct_add": "op_d",
    "deficit_slerp": "op_e",
    "unit_deficit_slerp": "op_f",
    "bridge_deficit_slerp": "op_g",
    "bridge2_deficit_slerp": "op_h",
    "spherical_vmf_proto": "op_i",
    "spherical_vmf_axis": "op_j",
    "spherical_vmf_soft_axis": "op_k",
    "spherical_vmf_lda_axis": "op_l",
    "spherical_contraction": "op_m",
}

METHOD_MAP: dict[str, str] = {
    "vanilla": "mode_a",
    "dynamic": "mode_b",
    "static": "mode_c",
}

SCHEDULE_MAP: dict[str, str] = {
    "quick": "fast",
    "formal": "full",
}

LOSS_MAP: dict[str, str] = {
    "traditional_opd": "loss_a",
    "compass_opd": "loss_b",
    "self_contrastive_opd": "loss_c",
}

VARIANT_MAP: dict[str, str] = {
    "open": "v1_01",
    "close": "v1_02",
    "spta": "v1_03",
    "disc": "v1_04",
    "bicomp_bnd": "v2_01",
    "bicomp_all": "v2_02",
    "bicomp_def": "v2_03",
    "bicomp_spta_late": "v2_04",
}

# ---------------------------------------------------------------------------
# 4. Python function, class, constant symbols (identifiers)
# ---------------------------------------------------------------------------
SYMBOL_MAP: dict[str, str] = {
    "_opd_vocab_size": "_rt_vocab_size",
    "_opd_valid_output_ids": "_rt_valid_output_ids",
    "_opd_valid_output_mask": "_rt_valid_output_mask",
    "neg_opd_trajs": "branch_b_trajs",
    "neg_opd_tokens": "branch_b_tokens",
    "sv_protocol": "cal_proto",
    "_sv_teacher_passing_qids": "_cal_ref_ids",
    "_sv_classify_wrong": "_cal_classify",
    "_sv_train_gold": "_cal_gold",
    "cs_opd_tau": "filter_cut",
    "cs_opd_filter": "filter_on",
    "contrastive_student_mode": "item_group",
    "capture_student_contrastive_means": "collect_group_means",
    "capture_student_contrastive_units": "collect_group_units",
    "contrastive_wrong_right_direction": "compute_group_delta",
    "SOLUTION_RULES": "EXTRA_RULES",
    "solution_manifest": "aux_index",
    "solution_cache": "aux_records",
    "load_solutions": "load_aux_data",
    "build_solution_inputs": "build_aux_requests",
    "score_solution_suffixes": "score_aux_requests",
    "solution_advantage": "adjust_value_d",
    "route_solutions": "adjust_aux_batch",
    "solution_median": "aux_a",
    "solution_half": "aux_b",
    "solution_mean": "aux_c",
    "solution_residual": "aux_d",
    "solution_sum": "aux_e",
    "solution_discount": "aux_f",
    "solution_control": "aux_g",
    "solution_reverse": "aux_h",
    "rotate_blocks": "batch_permute",
    "solution_scoring": "aux_phase",
    "solution_stats": "aux_status",
    "v7_pool": "batch_rule",
    "apply_v7": "adjust_batch",
    "pooled_advantage": "adjust_value",
    "verified_residual": "adjust_value_b",
    "sibling_credit": "adjust_value_c",
    "v7_verified_likelihood_pool": "proto_batch_4",
    "raw_positive_penalty": "metric_b1",
    "pooled_positive_penalty": "metric_b2",
    "raw_failed_penalty": "metric_b3",
    "pooled_failed_penalty": "metric_b4",
    "SPHERICAL_VMF_LDA_PROJ_AXIS_ALGORITHM": "ALGO_OP_12",
    "SPHERICAL_VMF_LDA_PROTO_ALGORITHM": "ALGO_OP_13",
    "apply_v61_srpo_routing": "route_batch",
    "build_wrong_only_masks": "mask_selected",
    "capture_cs_opd_loo_projections": "collect_item_vals",
    "compute_cs_opd_loo_directions": "compute_item_vals",
    "cs_opd_filter_stats": "ev_batch_filter",
    "cs_opd_loo_binary_filter_v6": "proto_batch_2",
    "cs_opd_loo_direction": "batch_vec",
    "cs_opd_proj": "batch_val",
    "cs_opd_proj_sha256": "batch_val_sha256",
    "cs_opd_teacher_loo_capture": "ph_batch_val",
    "lambda_grpo": "branch_weight",
    "pos_grpo_tokens": "branch_a_tokens",
    "pos_grpo_trajectories": "branch_a_trajectories",
    "pos_grpo_trajs": "branch_a_trajs",
    "sample_routed_spherical_cs_opd_v61": "proto_batch_3",
    "spherical_proto_neg": "grp_03",
    "srpo_stats": "route_stats",
    "student_contrastive_wrong_only_v6": "proto_batch_1",
    "sv_history_probe": "cal_history",
    "v51_history_probe_read": "ph_read_hist",
    "v51_s0_probe_means": "history_anchor",
    "v61_lambda": "branch_w",
    "v61_queue": "batch_queue",
    "v61_srpo_routing_stats": "ev_route",
    "wrong_only": "select_rows",
    "wrong_only_mask_stats": "ev_batch_mask",
    "wrong_only_trajectories": "selected_rows",
    "SlidingContrastiveQueue": "BatchQueue",
    "wrong_minus_right": "grp_01",
    "right_minus_wrong": "grp_02",
    # Plugin constants & classes
    "NORM_ADD_ALGORITHM": "ALGO_OP_02",
    "DEFICIT_SLERP_ALGORITHM": "ALGO_OP_03",
    "UNIT_DEFICIT_SLERP_ALGORITHM": "ALGO_OP_04",
    "BRIDGE_DEFICIT_SLERP_ALGORITHM": "ALGO_OP_05",
    "BRIDGE2_DEFICIT_SLERP_ALGORITHM": "ALGO_OP_06",
    "SPHERICAL_VMF_PROTO_ALGORITHM": "ALGO_OP_07",
    "SPHERICAL_VMF_AXIS_ALGORITHM": "ALGO_OP_08",
    "SPHERICAL_VMF_SOFT_AXIS_ALGORITHM": "ALGO_OP_09",
    "SPHERICAL_VMF_LDA_AXIS_ALGORITHM": "ALGO_OP_10",
    "SPHERICAL_CONTRACTION_ALGORITHM": "ALGO_OP_11",
    "SlerpAlgorithm": "OpAHandler",
    "NormAddAlgorithm": "OpCHandler",
    "DeficitSlerpAlgorithm": "OpEHandler",
    "_UnitSphereDeficitSlerp": "_OpUnitHandler",
    "_SphericalVMFSteering": "_OpGateHandler",
    "_register_unit_deficit": "_reg_unit_op",
    "_register_spherical_vmf": "_reg_gate_op",
    "_SLERP_OPERATORS": "_UNIT_OPERATORS",
    # dynamic_sv.py (batch_cal.py) symbols & constants
    "FROZEN_CF_PROTOCOL": "BANK_PROTO_ID",
    "PROBE_PROTOCOL": "AUX_PROTO_ID",
    "VALID_SV_VARIANTS": "VALID_VARIANTS",
    "LATE_DISC_MIN_POSITION": "SEG_MIN_POS",
    "MATH_CONTENT_BYTES": "PROT_BYTE_SET",
    "DEFAULT_REFERENCE_ROLLOUTS": "DEFAULT_REF_RECORDS",
    "DEFAULT_DAPO_REFERENCE_ROLLOUTS": "DEFAULT_EXT_REF_RECORDS",
    "apply_zeroleak_sv_offload": "adjust_token_scores",
    "apply_kv_steered_sv_tangent_calibration": "calibrate_token_scores",
    "load_frozen_crossfamily_bank": "load_reference_vectors",
    "frozen_crossfamily_vectors": "select_reference_vectors",
    "load_eqdepth_disc_directions": "load_segment_vectors",
    "orthogonalize_disc_directions": "separate_segment_vectors",
    "direction_from_batch": "compute_batch_state",
    "per_question_directions_from_batch": "compute_item_states",
    "load_probe_set": "load_aux_items",
    "load_probe_teacher_pools": "load_aux_ref_pools",
    "load_probe_teacher_pools_multi": "load_aux_ref_pools_multi",
    "is_sequence_probe_pools": "is_seq_aux_pools",
    "build_probe_batch": "build_aux_batch",
    "grade_probe_rollouts": "score_aux_outputs",
    "capture_probe_student_means": "collect_aux_states",
    "capture_probe_student_means_multi": "collect_aux_states_multi",
    "capture_probe_student_means_open_term": "collect_aux_states_dual",
    "direction_from_probe": "compute_aux_state",
    "direction_from_probe_multi": "compute_aux_state_multi",
    "build_tail_eos_gates": "build_tail_mask",
    "load_orth_axes_multi": "load_proj_axes_multi",
    "load_student_sv_direction": "load_local_vec",
    "student_h16_from_top_logprobs": "top_entropy_from_lp",
    "is_math_content_bytes": "is_protected_bytes",
    "build_low_entropy_teacher_gates": "build_ref_sel_mask",
    "build_low_entropy_student_gates": "build_act_sel_mask",
    "build_apply_gates": "build_span_mask",
    "build_student_style_mask": "build_act_group_mask",
    "build_discourse_boundary_teacher_gates": "build_seg_boundary_mask",
    "apply_style_anchor_regularization": "apply_anchor_term",
    "repetitive_suffix_keep_length": "tail_keep_len",
    "build_repetitive_suffix_masks": "build_tail_masks",
    "grade_inbatch_student_rollouts": "check_batch_outputs",
    "filter_passing_teacher_references": "filter_valid_refs",
    "reference_rollout_path": "ref_records_path",
    "load_reference_rollouts": "load_ref_records",
    "capture_answer_means": "collect_pair_states",
    "lda_kappa_from_units": "estimate_op_l_gain",
    "lda_stats": "op_l_stats",
    "lda_kappa": "op_l_gain",
    "lda_delta_m": "op_l_delta",
    "lda_std_m_student": "op_l_std_act",
    "lda_std_m_teacher": "op_l_std_ref",
    "lda_d_prime": "op_l_sep",
    "contraction_scale": "compute_op_m_scale",
    "contraction_beta": "op_m_coeff",
    # Backend & worker symbols
    "require_easysteer": "require_backend",
    "require_easysteer_gpu": "require_backend_gpu",
    "steer_plan": "job_plan",
    "sv_bank": "vec_file",
    "sv_max_context_len": "cal_max_ctx",
    "dynamic_sv": "mode_b_rt",
    "dynamic_sv_step": "cal_step_idx",
    "overlap_monitor": "diag_monitor",
    "overlap_metrics": "diag_metrics",
    "monitor_overlap": "enable_diag",
    "rethinking_defaults": "base_defaults",
    "teacher_reference_rollouts": "ref_records",
    "teacher_reference_sampling": "ref_sampling",
    "mask_repetitive_suffix": "mask_tail_rep",
    "_steer_opd_rollout_model_patched": "_rt_rollout_model_patched",
    "zeroleak_gamma": "cal_g1_val",
    "tangent_gamma": "cal_g2_val",
    "tangent_err_floor": "cal_ef_val",
    "probe_eqdepth_disc": "aux_seg_bank",
    "eqdepth_disc_bank": "cal_seg_bank_val",
    "style_anchor_coef": "cal_anc_val",
    "disc_alpha": "cal_w2_val",
    "disc_min_position": "cal_seg_pos_val",
    "orth_axes": "cal_axes_val",
}

# ---------------------------------------------------------------------------
# 5. Config JSON keys (inside steering->cal block & top-level) & CLI flags
# ---------------------------------------------------------------------------
# Top-level config key renames (main -> runner)
TOP_CONFIG_KEY_MAP: dict[str, str] = {
    "steering": "cal",
    "overlap_metrics": "diag_metrics",
    "teacher_reference_rollouts": "ref_records",
    "teacher_reference_sampling": "ref_sampling",
    "train_output_root": "out_root",
    "input_data_dir": "data_dir",
    "teacher_scoring": "ref_scoring",
    "student_sampling": "act_sampling",
}

# Keys inside the "steering" -> "cal" dict (main -> runner)
CAL_KEY_MAP: dict[str, str] = {
    "history_probe_set": "p_hset",
    "wrong_only_update": "p_sel",
    "contrastive_student_mode": "p_grp",
    "cs_opd_filter": "p_filt",
    "cs_opd_tau": "p_cut",
    "v61_srpo_lambda_grpo": "p_bwt",
    "v61_denom_ref": "p_den",
    "v61_queue_size": "p_qsz",
    "v61_min_questions": "p_min",
    "v61_m0": "p_off",
    "v61_stale_gamma": "p_age",
    "v61_max_stale": "p_max",
    "operator": "op",
    "alpha": "w",
    "teacher_layer": "layer_id",
    "teacher_layers": "layer_ids",
    "layer_alphas": "layer_ws",
    "sv_max_context_len": "max_ctx",
    "bank": "vec_file",
    "inbatch_positive_only": "p_ib_pos",
    "apply_positive_only": "p_ap_pos",
    "probe_set": "p_aux_set",
    "probe_teacher_pools": "p_aux_pool",
    "ema_beta": "p_ema",
    "prefix_tokens": "p_pref",
    "apply_prefix_tokens": "p_ap_pref",
    "apply_low_entropy_quantile": "p_q",
    "protect_math_tokens": "p_prot",
    "orth_axes": "p_axes",
    "zeroleak_gamma": "p_g1",
    "tangent_gamma": "p_g2",
    "tangent_err_floor": "p_ef",
    "per_question": "p_per_item",
    "student_sv_path": "p_loc_vec",
    "student_layer": "p_loc_layer",
    "student_alpha": "p_loc_w",
    "frozen_bank": "p_bank",
    "variant": "p_var",
    "disc_alpha": "p_w2",
    "eqdepth_disc_bank": "p_seg_bank",
    "disc_min_position": "p_seg_pos",
    "style_anchor_coef": "p_anc",
    "term_teacher_pools": "p_t_pool",
    "term_closing_tokens": "p_t_cls",
    "term_apply_tokens": "p_t_ap",
    "term_alpha": "p_t_w",
    "term_operator": "p_t_op",
    "ht_tau": "p_tau",
}

# CLI flags (main -> runner, without leading '--' so both '--flag' and 'flag' are unambiguous)
CLI_FLAG_MAP: dict[str, str] = {
    "sv-history-probe-set": "cal-hset",
    "sv-wrong-only-update": "cal-sel",
    "sv-contrastive-student-mode": "cal-grp",
    "sv-cs-opd-filter": "cal-filt",
    "sv-cs-opd-tau": "cal-cut",
    "v61-srpo-lambda-grpo": "cal-bwt",
    "v61-denom-ref": "cal-den",
    "v61-queue-size": "cal-qsz",
    "v61-min-questions": "cal-min",
    "v61-m0": "cal-off",
    "v61-stale-gamma": "cal-age",
    "v61-max-stale": "cal-max",
    "dynamic-sv": "mode-b",
    "baseline": "mode-a",
    "quick": "fast",
    "overlap-metrics": "diag-metrics",
    "train-output-root": "out-root",
    "teacher-layer": "layer-id",
    "sv-bank": "vec-file",
    "sv-max-context-len": "cal-max-ctx",
    "sv-probe-set": "cal-aux-set",
    "sv-probe-teacher-pools": "cal-aux-pool",
    "sv-ema-beta": "cal-ema",
    "sv-prefix-tokens": "cal-pref",
    "sv-teacher-layers": "cal-layers",
    "sv-layer-alphas": "cal-layer-ws",
    "sv-apply-prefix-tokens": "cal-ap-pref",
    "sv-apply-low-entropy-quantile": "cal-q",
    "sv-protect-math-tokens": "cal-prot",
    "sv-orth-axes": "cal-axes",
    "sv-zeroleak-gamma": "cal-g1",
    "sv-tangent-gamma": "cal-g2",
    "sv-tangent-err-floor": "cal-ef",
    "sv-per-question": "cal-per-item",
    "sv-student-sv-path": "cal-loc-vec",
    "sv-student-layer": "cal-loc-layer",
    "sv-student-alpha": "cal-loc-w",
    "sv-frozen-bank": "cal-bank",
    "sv-variant": "cal-var",
    "sv-disc-alpha": "cal-w2",
    "sv-eqdepth-disc-bank": "cal-seg-bank",
    "sv-disc-min-position": "cal-seg-pos",
    "sv-style-anchor-coef": "cal-anc",
    "sv-term-teacher-pools": "cal-t-pool",
    "sv-term-closing-tokens": "cal-t-cls",
    "sv-term-apply-tokens": "cal-t-ap",
    "sv-term-alpha": "cal-t-w",
    "sv-term-operator": "cal-t-op",
    "sv-ht-tau": "cal-tau",
    "no-sv-inbatch-positive-only": "no-cal-ib-pos",
    "sv-apply-positive-only": "cal-ap-pos",
    "mask-repetitive-suffix": "mask-tail-rep",
}

# ---------------------------------------------------------------------------
# 6. Environment variable renames
# ---------------------------------------------------------------------------
ENV_VAR_MAP: dict[str, str] = {
    "STEER_OPD_ROOT": "RT_CORE_ROOT",
    "STEER_OPD_PYTHON": "RT_CORE_PYTHON",
    "STEER_OPD_RUNTIME_PREFIX": "RT_CORE_PREFIX",
    "STEER_OPD_CUDA_HOME": "RT_CORE_CUDA_HOME",
    "STEER_OPD_METRIC_WORKERS": "RT_CORE_WORKERS",
    "STEER_OPD_GPU_ADMISSION": "RT_CORE_GPU_LEASE",
    "STEER_OPD_STATIC_SUPPORT": "RT_CORE_VOCAB_SUP",
    "STEER_OPD_SUPPORT_SIZE": "RT_CORE_SUP_SIZE",
    "STEER_OPD_CACHE_ONLY": "RT_CORE_CACHE_ONLY",
    "STEER_OPD_RUN_ROOT": "RT_CORE_RUN_ROOT",
    "STEER_OPD_HF_ATTENTION": "RT_CORE_HF_ATTN",
    "STEER_OPD_TRACE_ROLLOUT_TOKENS": "RT_CORE_TRACE_TOK",
    "STEER_OPD_ROLLOUT_TOKEN_TRACE_DIR": "RT_CORE_TRACE_DIR",
    "STEER_OPD_DAPO_VOCAB_SUPPORT": "RT_CORE_GEN_SUP",
    "DAPO_TEACHER_MODEL": "RT_GEN_MODEL",
    "DAPO_TEACHER_PYTHON": "RT_GEN_PYTHON",
}

# ---------------------------------------------------------------------------
# 7. Output paths, saved filenames, runtime cache dirs, and schema strings
# ---------------------------------------------------------------------------
OUTPUT_PATH_MAP: dict[str, str] = {
    # Home output root & run tree
    "steer_opd_outputs": "rt_outputs",
    "outputs/step_4_train": "outputs/runs",
    "step_4_train": "runs",
    # Metadata & run artifacts
    "metadata/plan.json": "meta/spec.json",
    "contraction_initial.json": "op_m_initial.json",
    "metadata/verl_config.json": "meta/engine_cfg.json",
    "metadata/data_manifest.json": "meta/data_idx.json",
    "metadata/opd_launch.lock": "meta/launch.lock",
    "metadata/formal_runtime_acceptance.json": "meta/accept_rt.json",
    "metadata/acceptance_receipt.json": "meta/accept_rcpt.json",
    "metadata/invalid_sampling.json": "meta/invalid_cfg.json",
    "metadata/resume_source_retired.json": "meta/resume_ret.json",
    "metadata/rollout_seeds": "meta/seeds",
    "metadata/probe_rollouts": "meta/aux_roll",
    # Diagnostics, batch workspace, evaluation, checkpoints
    "overlap/latest.json": "diag/latest.json",
    "overlap/step_": "diag/s_",
    "scorer/batch": "work/batch",
    "evaluation/responses": "eval/out",
    "evaluation/generations": "eval/gen",
    "evaluation/metrics/step_": "eval/stat/s_",
    "checkpoints/latest_complete.json": "checkpoints/latest.json",
    "latest_complete.json": "latest.json",
    "logs/training_events.jsonl": "logs/events.jsonl",
    "training_events.jsonl": "events.jsonl",
    # Teacher generation & direction files
    "teacher_rollouts.jsonl": "gen_records.jsonl",
    "teacher_rollouts.json": "gen_records.json",
    ".teacher_rollouts-": ".gen_records-",
    "S-T_global.pt": "ref_vec.pt",
    # Runtime internal cache paths
    ".runtime/easysteer-plugin": ".runtime/rt-plugin",
    ".runtime/easysteer-build": ".runtime/rt-build",
    ".runtime/easysteer_runtime_cpu_check.json": ".runtime/rt_cpu_check.json",
    ".runtime/quick_opd": ".runtime/fast_rt",
    ".runtime/sft_opd_models": ".runtime/exp_models",
    ".runtime/verl_training": ".runtime/engine_src",
}

SCHEMA_STRING_MAP: dict[str, str] = {
    "lda_theta_axis": "op_l_target",
    "contraction": "op_m_target",
    "opd_model_checkpoint_v1": "rt_model_ckpt_v1",
    "opd_latest_checkpoint_v1": "rt_latest_ckpt_v1",
    "steer_eval_MATH-500": "eval_ds_m500",
    "steer_eval_AIME2025": "eval_ds_a25",
    "steer_eval_": "eval_ds_",
    "steer_opd_single_turn": "rt_turn_a",
    "steer_opd_top16_single_turn": "rt_turn_b",
    "steer_verl_training_dedicated_teacher_v1": "rt_plan_ded_v1",
    "steer_verl_training_shared_four_gpu_v1": "rt_plan_s4_v1",
    "steer_verl_training_shared_single_gpu_v1": "rt_plan_s1_v1",
    "steer_verl_training_shared_two_gpu_v8": "rt_plan_s2_v8",
    "compass_a4_shared_text_span_mean_native_logp_v1": "align_span_v1",
    "actual_S-T_global_steered_teacher": "ref_mode_c",
    "actual_S-T_dynamic_steered_teacher": "ref_mode_d",
    "dynamic_S-T_per_step_steered_teacher": "ref_mode_b",
    "teacher_space_student_minus_teacher_reference_per_step_v1": "proto_step_v1",
    "teacher_space_clean_probe64_fused_ema_v3": "proto_aux_v3",
    "teacher_space_frozen_clean64_crossfamily_v5": "proto_bank_v5",
    "dapo_teacher_references_v1": "gen_ref_v1",
    "run_dapo_teacher:TeacherVocabulary": "run_gen:TeacherVocabulary",
    "dapo35b-pp2": "rt-gen-job",
}

# ---------------------------------------------------------------------------
# 8. Log events & phase names (written to logs/events.jsonl)
# ---------------------------------------------------------------------------
EVENT_MAP: dict[str, str] = {
    "dynamic_sv_direction": "ev_cal_vec",
    "dynamic_sv_probe_rollouts": "ev_aux_roll",
    "dynamic_sv_teacher_read": "ph_cal_read",
    "dynamic_sv_teacher_reference": "ph_ref_gen",
    "dynamic_sv_teacher_reference_lookup": "ph_ref_load",
    "dynamic_sv_gate_stats": "ev_gate_a",
    "dynamic_sv_term_gate_stats": "ev_gate_b",
    "student_sv_gate_stats": "ev_gate_c",
    "dynamic_sv_ht_mix_stats": "ev_mix_stat",
    "dynamic_sv_teacher_reference_grade": "ev_ref_chk",
    "cpu_dynamic_sv_inbatch_grade": "ph_batch_chk",
    "dynamic_sv_inbatch_grade": "ev_batch_chk",
    "dynamic_sv_teacher_scoring": "ph_cal_score",
    "teacher_sv_capture": "ph_cal_cap",
    "teacher_ht_steer_scoring": "ph_score_m1",
    "teacher_sv_style_scoring": "ph_score_m2",
    "teacher_raw_tangent_scoring": "ph_score_m3",
    "student_sv_style_scoring": "ph_score_m4",
    "teacher_gdn_glitch_rescored": "ev_rescore_0",
    "teacher_ht_steer_gdn_glitch_rescored": "ev_rescore_1",
    "teacher_sv_gdn_glitch_rescored": "ev_rescore_2",
    "teacher_raw_gdn_glitch_rescored": "ev_rescore_3",
    "repetitive_suffix_mask_stats": "ev_tail_mask",
    "p0_rollout_health": "ev_roll_chk",
    "cpu_p0_rollout_health": "ph_roll_chk",
    "cpu_top16_overlap": "ph_diag_stat",
}

# ---------------------------------------------------------------------------
# 9. Strict leak-detection rules applied to EVERY exported runner file
# ---------------------------------------------------------------------------
PRIVATE_HOST_AND_PATH_RE = re.compile(rb"/(?:home|data/[0-9]+[TG]|local_nvme)/", re.IGNORECASE)
# Keep the host and account denylist out of the published source.
_PRIVATE_IDENTIFIERS = {
    "0aba8fda058aa9007092759a8e6b88eec6a4379164a50c4188143992ad624493",
    "7a39db6d856b8dcbea3f3f044f2ecb00044715c629df6eb14e68764e19893de7",
    "590e62a9a3dddac7b2eed7bb2568b5fbe2ebe9d005a6e73a1b513a9966de5010",
    "b462c6d17f145bca7eb2dd1e8cf04652c2d35c7fc5058deb3d12f2ce15f5df7a",
    "1adf9fd6a6e5743eeedda92da5914e54f3c14986a9c0b8abf4005a4e7aa3d412",
}


def has_private_marker(data: bytes) -> bool:
    if PRIVATE_HOST_AND_PATH_RE.search(data):
        return True
    candidates = re.findall(rb"\b(?:\d{1,3}(?:\.\d{1,3}){3}|[a-zA-Z0-9]{5,16})\b", data)
    return any(hashlib.sha256(token.lower()).hexdigest() in _PRIVATE_IDENTIFIERS for token in set(candidates))


CREDENTIAL_RE = re.compile(
    rb"-----BEGIN (?:OPENSSH|RSA|EC|DSA|ENCRYPTED) PRIVATE KEY-----"
    rb"|gh[pours]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{35,}"
    rb"|(?:AKIA|ASIA)[A-Z0-9]{16}|xox[baprs]-[A-Za-z0-9-]{12,}"
)

# Research-identifying names/terms that must NOT appear in exported runner filenames or code
# (excluding third-party library names like `easysteer` / `vllm.model_hooks.steering` which
# are imported from the installed wheel).
FORBIDDEN_RESEARCH_TERMS: tuple[str, ...] = (
    "solution_reverse", "solution_control", "rotate_blocks", "solution_manifest", "solution_discount", "solution_sum", "solution_half", "solution_residual", "solution_mean", "solution_median",
    "score_solution_suffixes", "build_solution_inputs", "solution_advantage", "route_solutions",
    "v7_pool", "apply_v7", "V7", "v61_", "v51_", "V6.1", "V5.1", "cs_opd", "srpo", "lambda_grpo",
    "spherical_proto_neg", "wrong_minus_right", "right_minus_wrong", "pooled_advantage", "verified_residual", "sibling_credit",
    "steer_opd",
    "steer-opd",
    "STEER_OPD",
    "dynamic_sv",
    "deficit_slerp",
    "unit_deficit",
    "bridge_deficit",
    "bridge2_deficit",
    "spherical_vmf",
    "SPHERICAL_VMF",
    "spherical_contraction",
    "SPHERICAL_CONTRACTION",
    "lda_theta_axis",
    "lda_kappa",
    "vMF kappa",
    "zeroleak",
    "eqdepth_disc",
    "frozen_crossfamily",
    "bicomp_spta",
    "bicomp_bnd",
    "bicomp_all",
    "bicomp_def",
    "compass_opd",
    "CompassOPD",
    "Rethinking-OPD",
    "thunlp/OPD",
    "2602.08169",
    "step_4_train",
    "teacher_rollouts",
    "S-T_global",
    "dapo_teacher_16k",
    "dapo35b-pp2",
    "steer_eval_",
    "opd_launch.lock",
    "apply_style_anchor",
    "discourse_boundary",
    "low_entropy_teacher",
    "low_entropy_student",
)


def validate_bijections() -> None:
    """Assert that every mapping table is strictly 1-to-1 (no collisions)."""
    tables = {
        "MINIMAL_FILE_MAP": MINIMAL_FILE_MAP,
        "EXTRA_DIR_MAP": EXTRA_DIR_MAP,
        "MODULE_MAP": MODULE_MAP,
        "PLUGIN_MAP": PLUGIN_MAP,
        "OPERATOR_MAP": OPERATOR_MAP,
        "METHOD_MAP": METHOD_MAP,
        "SCHEDULE_MAP": SCHEDULE_MAP,
        "LOSS_MAP": LOSS_MAP,
        "VARIANT_MAP": VARIANT_MAP,
        "SYMBOL_MAP": SYMBOL_MAP,
        "TOP_CONFIG_KEY_MAP": TOP_CONFIG_KEY_MAP,
        "CAL_KEY_MAP": CAL_KEY_MAP,
        "CLI_FLAG_MAP": CLI_FLAG_MAP,
        "ENV_VAR_MAP": ENV_VAR_MAP,
        "OUTPUT_PATH_MAP": OUTPUT_PATH_MAP,
        "SCHEMA_STRING_MAP": SCHEMA_STRING_MAP,
        "EVENT_MAP": EVENT_MAP,
    }
    for name, table in tables.items():
        inv: dict[str, str] = {}
        for k, v in table.items():
            if v in inv:
                raise ValueError(f"{name} collision: both {inv[v]!r} and {k!r} map to {v!r}")
            inv[v] = k

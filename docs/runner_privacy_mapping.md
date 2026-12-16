# Runner 仓库隐私保护与双向转化手册

> 本文档由 [`scripts/privacy/translate_runner.py`](../scripts/privacy/translate_runner.py) 直接根据单一真源 [`scripts/privacy/mapping.py`](../scripts/privacy/mapping.py) 自动生成，确保与导出器 100% 同步。

## 1. 双仓库架构与保护范围

- **主仓库（`steer_opd`，可见性以 GitHub 实际设置为准）**：保留完整可读代码、文档、论文调研、实验分析脚本与原始配置，**不直接推到不受信任的远端服务器**。
- **Runner 仓库（`steer-opd-runner`，最小脱敏运行包）**：仅包含远端 GPU 执行所需的最小代码闭包（训练、评测、教师生成、后端初始化与检查），不包含任何研究文档、历史实验配置、分析脚本或旧消融模块。
- **保护维度**：
  1. **最小文件集**：仅白名单内的必需脚本与模块（总计 116 个核心文件 + tokenizer 元数据）。
  2. **包名 / 目录 / 文件名 / 插件名**：`src/steer_opd/` → `src/rt_core/`，`training/` → `engine/`，插件 `steer-opd-easysteer-plugin` → `rt-core-plugin`，所有脚本、模块、patch 与模板 JSON 均改为中性名称。
  3. **函数 / 算法 / 算子 / 配置键 / CLI 参数 / 环境变量 / 注释与 Docstring**：全部一一映射为无研究语义代号，并自动剥离注释、docstring 与 `argparse help` 说明（同时**保持 Python 文件逐行行号完全一致**，方便报错行号直接定位主仓源码）。
  4. **输出保存目录、文件名与日志事件**：远端运行输出统一落盘到 `outputs/runs/<job_id>/`（不再出现 `step_4_train/ablation/T_Qwen.../OpenThoughts3...`），元数据/诊断/评测/日志事件均改为中性文件名与事件码。

## 2. 常用工作流与转化命令

### 2.1 主仓实验配置 → Runner 脱敏配置

```bash
# 将主仓某个实验 JSON 转为 runner 可直接运行的脱敏配置，并自动记录 job_id 映射
python3 scripts/privacy/translate_runner.py config-to-runner \
    configs/opd/dapo_spherical_vmf_axis_step24_lr1e6_l35_a020_pref512_full_maskrep.json \
    -o .runtime/tmp/job_exp01.json --job-id job_exp01
```

将生成的 JSON 上传到远端 `baselines_v2/local/job_exp01.json` 后，在远端执行：

```bash
bash scripts/run_job.sh local/job_exp01.json --check
bash scripts/run_job.sh local/job_exp01.json --run
```

### 2.2 双端校验与推送

```bash
# 仅预览脱敏导出、全量编译/patch/泄露扫描与 runner diff（不推送）
bash push_both.sh --check

# 推送主仓 main + 脱敏后的 runner main
bash push_both.sh --push
```

### 2.3 远端日志 / 报错栈 / 输出目录 → 主仓可读视图

```bash
# 1) 一键还原 runner 日志、events.jsonl 或报错栈（支持文件或 stdin 管道）
python3 scripts/privacy/translate_runner.py text-from-runner remote_run.log
cat slurm.out | python3 scripts/privacy/translate_runner.py text-from-runner

# 2) 一键还原从 188 拉回的整目录输出，并生成 READABLE_SUMMARY.md（大文件自动软链不复制）
python3 scripts/privacy/translate_runner.py dir-from-runner \
    output_remote/runs/job_exp01 -o output_remote/readable/job_exp01

# 3) 反向还原 runner 配置 JSON
python3 scripts/privacy/translate_runner.py config-from-runner local_job.json

# 4) 任意代号/文件名/函数/事件双向速查
python3 scripts/privacy/translate_runner.py lookup rt_op_08
python3 scripts/privacy/translate_runner.py lookup ev_cal_vec
```

### 2.4 远端 188 首次切换脱敏 Runner 注意事项

1. 拉取新版 `steer-opd-runner` 到 `~/data/running/baselines_v2`。
2. 刷新轻量插件入口元数据 `.runtime/rt-plugin/rt_core_plugin-0.1.dist-info/`（无需重装 `.venv-easysteer` 或 `.venv-opd` 内的任何大包）。
3. `scripts/run_gen.slurm` 默认使用 `RT_GEN_PYTHON`（若未设置可指定为节点现有 `.venv-dapo-teacher/bin/python`）。

## 3. 完整双向对照表

### 3.1 方法、调度、Loss 与变体

| 主仓库 (Main) | Runner 仓库 (Sanitized) |
| --- | --- |
| `vanilla` | `mode_a` |
| `dynamic` | `mode_b` |
| `static` | `mode_c` |
| `quick` | `fast` |
| `formal` | `full` |
| `traditional_opd` | `loss_a` |
| `compass_opd` | `loss_b` |
| `self_contrastive_opd` | `loss_c` |
| `open` | `v1_01` |
| `close` | `v1_02` |
| `spta` | `v1_03` |
| `disc` | `v1_04` |
| `bicomp_bnd` | `v2_01` |
| `bicomp_all` | `v2_02` |
| `bicomp_def` | `v2_03` |
| `bicomp_spta_late` | `v2_04` |

### 3.2 算子与插件算法 ID

| 主仓库 (Main) | Runner 仓库 (Sanitized) |
| --- | --- |
| `spherical_vmf_lda_proj_axis` | `op_n` |
| `spherical_vmf_lda_proto` | `op_o` |
| `slerp` | `op_a` |
| `additive` | `op_b` |
| `norm_add` | `op_c` |
| `direct_add` | `op_d` |
| `deficit_slerp` | `op_e` |
| `unit_deficit_slerp` | `op_f` |
| `bridge_deficit_slerp` | `op_g` |
| `bridge2_deficit_slerp` | `op_h` |
| `spherical_vmf_proto` | `op_i` |
| `spherical_vmf_axis` | `op_j` |
| `spherical_vmf_soft_axis` | `op_k` |
| `spherical_vmf_lda_axis` | `op_l` |
| `spherical_contraction` | `op_m` |
| `steer_opd_spherical_vmf_lda_proj_axis` | `rt_op_12` |
| `_steer_opd_spherical_vmf_lda_proj_axis` | `_rt_op_12_flag` |
| `steer_opd_spherical_vmf_lda_proto` | `rt_op_13` |
| `_steer_opd_spherical_vmf_lda_proto` | `_rt_op_13_flag` |
| `steer-opd-easysteer-plugin` | `rt-core-plugin` |
| `steer_opd_easysteer_plugin` | `rt_core_plugin` |
| `steer_opd_static` | `rt_core_hooks` |
| `steer_opd_slerp` | `rt_op_01` |
| `steer_opd_norm_add` | `rt_op_02` |
| `steer_opd_deficit_slerp` | `rt_op_03` |
| `steer_opd_unit_deficit_slerp` | `rt_op_04` |
| `steer_opd_bridge_deficit_slerp` | `rt_op_05` |
| `steer_opd_bridge2_deficit_slerp` | `rt_op_06` |
| `steer_opd_spherical_vmf_proto` | `rt_op_07` |
| `steer_opd_spherical_vmf_axis` | `rt_op_08` |
| `steer_opd_spherical_vmf_soft_axis` | `rt_op_09` |
| `steer_opd_spherical_vmf_lda_axis` | `rt_op_10` |
| `steer_opd_spherical_contraction` | `rt_op_11` |
| `_steer_opd_slerp` | `_rt_op_01_flag` |
| `_steer_opd_norm_add` | `_rt_op_02_flag` |
| `_steer_opd_deficit_slerp` | `_rt_op_03_flag` |
| `_steer_opd_unit_deficit_slerp` | `_rt_op_04_flag` |
| `_steer_opd_bridge_deficit_slerp` | `_rt_op_05_flag` |
| `_steer_opd_bridge2_deficit_slerp` | `_rt_op_06_flag` |
| `_steer_opd_spherical_vmf_proto` | `_rt_op_07_flag` |
| `_steer_opd_spherical_vmf_axis` | `_rt_op_08_flag` |
| `_steer_opd_spherical_vmf_soft_axis` | `_rt_op_09_flag` |
| `_steer_opd_spherical_vmf_lda_axis` | `_rt_op_10_flag` |
| `_steer_opd_spherical_contraction` | `_rt_op_11_flag` |

### 3.3 输出保存目录、文件名与 Schema

| 主仓库 (Main) | Runner 仓库 (Sanitized) |
| --- | --- |
| `steer_opd_outputs` | `rt_outputs` |
| `outputs/step_4_train` | `outputs/runs` |
| `step_4_train` | `runs` |
| `metadata/plan.json` | `meta/spec.json` |
| `contraction_initial.json` | `op_m_initial.json` |
| `metadata/verl_config.json` | `meta/engine_cfg.json` |
| `metadata/data_manifest.json` | `meta/data_idx.json` |
| `metadata/opd_launch.lock` | `meta/launch.lock` |
| `metadata/formal_runtime_acceptance.json` | `meta/accept_rt.json` |
| `metadata/acceptance_receipt.json` | `meta/accept_rcpt.json` |
| `metadata/invalid_sampling.json` | `meta/invalid_cfg.json` |
| `metadata/resume_source_retired.json` | `meta/resume_ret.json` |
| `metadata/rollout_seeds` | `meta/seeds` |
| `metadata/probe_rollouts` | `meta/aux_roll` |
| `overlap/latest.json` | `diag/latest.json` |
| `overlap/step_` | `diag/s_` |
| `scorer/batch` | `work/batch` |
| `evaluation/responses` | `eval/out` |
| `evaluation/generations` | `eval/gen` |
| `evaluation/metrics/step_` | `eval/stat/s_` |
| `checkpoints/latest_complete.json` | `checkpoints/latest.json` |
| `latest_complete.json` | `latest.json` |
| `logs/training_events.jsonl` | `logs/events.jsonl` |
| `training_events.jsonl` | `events.jsonl` |
| `teacher_rollouts.jsonl` | `gen_records.jsonl` |
| `teacher_rollouts.json` | `gen_records.json` |
| `.teacher_rollouts-` | `.gen_records-` |
| `S-T_global.pt` | `ref_vec.pt` |
| `.runtime/easysteer-plugin` | `.runtime/rt-plugin` |
| `.runtime/easysteer-build` | `.runtime/rt-build` |
| `.runtime/easysteer_runtime_cpu_check.json` | `.runtime/rt_cpu_check.json` |
| `.runtime/quick_opd` | `.runtime/fast_rt` |
| `.runtime/sft_opd_models` | `.runtime/exp_models` |
| `.runtime/verl_training` | `.runtime/engine_src` |
| `lda_theta_axis` | `op_l_target` |
| `contraction` | `op_m_target` |
| `opd_model_checkpoint_v1` | `rt_model_ckpt_v1` |
| `opd_latest_checkpoint_v1` | `rt_latest_ckpt_v1` |
| `steer_eval_MATH-500` | `eval_ds_m500` |
| `steer_eval_AIME2025` | `eval_ds_a25` |
| `steer_eval_` | `eval_ds_` |
| `steer_opd_single_turn` | `rt_turn_a` |
| `steer_opd_top16_single_turn` | `rt_turn_b` |
| `steer_verl_training_dedicated_teacher_v1` | `rt_plan_ded_v1` |
| `steer_verl_training_shared_four_gpu_v1` | `rt_plan_s4_v1` |
| `steer_verl_training_shared_single_gpu_v1` | `rt_plan_s1_v1` |
| `steer_verl_training_shared_two_gpu_v8` | `rt_plan_s2_v8` |
| `compass_a4_shared_text_span_mean_native_logp_v1` | `align_span_v1` |
| `actual_S-T_global_steered_teacher` | `ref_mode_c` |
| `actual_S-T_dynamic_steered_teacher` | `ref_mode_d` |
| `dynamic_S-T_per_step_steered_teacher` | `ref_mode_b` |
| `teacher_space_student_minus_teacher_reference_per_step_v1` | `proto_step_v1` |
| `teacher_space_clean_probe64_fused_ema_v3` | `proto_aux_v3` |
| `teacher_space_frozen_clean64_crossfamily_v5` | `proto_bank_v5` |
| `dapo_teacher_references_v1` | `gen_ref_v1` |
| `run_dapo_teacher:TeacherVocabulary` | `run_gen:TeacherVocabulary` |
| `dapo35b-pp2` | `rt-gen-job` |

### 3.4 日志事件与阶段名（`logs/events.jsonl`）

| 主仓库 (Main) | Runner 仓库 (Sanitized) |
| --- | --- |
| `dynamic_sv_direction` | `ev_cal_vec` |
| `dynamic_sv_probe_rollouts` | `ev_aux_roll` |
| `dynamic_sv_teacher_read` | `ph_cal_read` |
| `dynamic_sv_teacher_reference` | `ph_ref_gen` |
| `dynamic_sv_teacher_reference_lookup` | `ph_ref_load` |
| `dynamic_sv_gate_stats` | `ev_gate_a` |
| `dynamic_sv_term_gate_stats` | `ev_gate_b` |
| `student_sv_gate_stats` | `ev_gate_c` |
| `dynamic_sv_ht_mix_stats` | `ev_mix_stat` |
| `dynamic_sv_teacher_reference_grade` | `ev_ref_chk` |
| `cpu_dynamic_sv_inbatch_grade` | `ph_batch_chk` |
| `dynamic_sv_inbatch_grade` | `ev_batch_chk` |
| `dynamic_sv_teacher_scoring` | `ph_cal_score` |
| `teacher_sv_capture` | `ph_cal_cap` |
| `teacher_ht_steer_scoring` | `ph_score_m1` |
| `teacher_sv_style_scoring` | `ph_score_m2` |
| `teacher_raw_tangent_scoring` | `ph_score_m3` |
| `student_sv_style_scoring` | `ph_score_m4` |
| `teacher_gdn_glitch_rescored` | `ev_rescore_0` |
| `teacher_ht_steer_gdn_glitch_rescored` | `ev_rescore_1` |
| `teacher_sv_gdn_glitch_rescored` | `ev_rescore_2` |
| `teacher_raw_gdn_glitch_rescored` | `ev_rescore_3` |
| `repetitive_suffix_mask_stats` | `ev_tail_mask` |
| `p0_rollout_health` | `ev_roll_chk` |
| `cpu_p0_rollout_health` | `ph_roll_chk` |
| `cpu_top16_overlap` | `ph_diag_stat` |

### 3.5 配置 JSON 键名（顶层与 `steering` → `cal`）

| 主仓库 (Main) | Runner 仓库 (Sanitized) |
| --- | --- |
| `steering` | `cal` |
| `overlap_metrics` | `diag_metrics` |
| `teacher_reference_rollouts` | `ref_records` |
| `teacher_reference_sampling` | `ref_sampling` |
| `train_output_root` | `out_root` |
| `input_data_dir` | `data_dir` |
| `teacher_scoring` | `ref_scoring` |
| `student_sampling` | `act_sampling` |
| `history_probe_set` | `p_hset` |
| `wrong_only_update` | `p_sel` |
| `contrastive_student_mode` | `p_grp` |
| `cs_opd_filter` | `p_filt` |
| `cs_opd_tau` | `p_cut` |
| `v61_srpo_lambda_grpo` | `p_bwt` |
| `v61_denom_ref` | `p_den` |
| `v61_queue_size` | `p_qsz` |
| `v61_min_questions` | `p_min` |
| `v61_m0` | `p_off` |
| `v61_stale_gamma` | `p_age` |
| `v61_max_stale` | `p_max` |
| `operator` | `op` |
| `alpha` | `w` |
| `teacher_layer` | `layer_id` |
| `teacher_layers` | `layer_ids` |
| `layer_alphas` | `layer_ws` |
| `sv_max_context_len` | `max_ctx` |
| `bank` | `vec_file` |
| `inbatch_positive_only` | `p_ib_pos` |
| `apply_positive_only` | `p_ap_pos` |
| `probe_set` | `p_aux_set` |
| `probe_teacher_pools` | `p_aux_pool` |
| `ema_beta` | `p_ema` |
| `prefix_tokens` | `p_pref` |
| `apply_prefix_tokens` | `p_ap_pref` |
| `apply_low_entropy_quantile` | `p_q` |
| `protect_math_tokens` | `p_prot` |
| `orth_axes` | `p_axes` |
| `zeroleak_gamma` | `p_g1` |
| `tangent_gamma` | `p_g2` |
| `tangent_err_floor` | `p_ef` |
| `per_question` | `p_per_item` |
| `student_sv_path` | `p_loc_vec` |
| `student_layer` | `p_loc_layer` |
| `student_alpha` | `p_loc_w` |
| `frozen_bank` | `p_bank` |
| `variant` | `p_var` |
| `disc_alpha` | `p_w2` |
| `eqdepth_disc_bank` | `p_seg_bank` |
| `disc_min_position` | `p_seg_pos` |
| `style_anchor_coef` | `p_anc` |
| `term_teacher_pools` | `p_t_pool` |
| `term_closing_tokens` | `p_t_cls` |
| `term_apply_tokens` | `p_t_ap` |
| `term_alpha` | `p_t_w` |
| `term_operator` | `p_t_op` |
| `ht_tau` | `p_tau` |

### 3.6 CLI 参数（`--flag`）

| 主仓库 (Main) | Runner 仓库 (Sanitized) |
| --- | --- |
| `--sv-history-probe-set` | `--cal-hset` |
| `--sv-wrong-only-update` | `--cal-sel` |
| `--sv-contrastive-student-mode` | `--cal-grp` |
| `--sv-cs-opd-filter` | `--cal-filt` |
| `--sv-cs-opd-tau` | `--cal-cut` |
| `--v61-srpo-lambda-grpo` | `--cal-bwt` |
| `--v61-denom-ref` | `--cal-den` |
| `--v61-queue-size` | `--cal-qsz` |
| `--v61-min-questions` | `--cal-min` |
| `--v61-m0` | `--cal-off` |
| `--v61-stale-gamma` | `--cal-age` |
| `--v61-max-stale` | `--cal-max` |
| `--dynamic-sv` | `--mode-b` |
| `--baseline` | `--mode-a` |
| `--quick` | `--fast` |
| `--overlap-metrics` | `--diag-metrics` |
| `--train-output-root` | `--out-root` |
| `--teacher-layer` | `--layer-id` |
| `--sv-bank` | `--vec-file` |
| `--sv-max-context-len` | `--cal-max-ctx` |
| `--sv-probe-set` | `--cal-aux-set` |
| `--sv-probe-teacher-pools` | `--cal-aux-pool` |
| `--sv-ema-beta` | `--cal-ema` |
| `--sv-prefix-tokens` | `--cal-pref` |
| `--sv-teacher-layers` | `--cal-layers` |
| `--sv-layer-alphas` | `--cal-layer-ws` |
| `--sv-apply-prefix-tokens` | `--cal-ap-pref` |
| `--sv-apply-low-entropy-quantile` | `--cal-q` |
| `--sv-protect-math-tokens` | `--cal-prot` |
| `--sv-orth-axes` | `--cal-axes` |
| `--sv-zeroleak-gamma` | `--cal-g1` |
| `--sv-tangent-gamma` | `--cal-g2` |
| `--sv-tangent-err-floor` | `--cal-ef` |
| `--sv-per-question` | `--cal-per-item` |
| `--sv-student-sv-path` | `--cal-loc-vec` |
| `--sv-student-layer` | `--cal-loc-layer` |
| `--sv-student-alpha` | `--cal-loc-w` |
| `--sv-frozen-bank` | `--cal-bank` |
| `--sv-variant` | `--cal-var` |
| `--sv-disc-alpha` | `--cal-w2` |
| `--sv-eqdepth-disc-bank` | `--cal-seg-bank` |
| `--sv-disc-min-position` | `--cal-seg-pos` |
| `--sv-style-anchor-coef` | `--cal-anc` |
| `--sv-term-teacher-pools` | `--cal-t-pool` |
| `--sv-term-closing-tokens` | `--cal-t-cls` |
| `--sv-term-apply-tokens` | `--cal-t-ap` |
| `--sv-term-alpha` | `--cal-t-w` |
| `--sv-term-operator` | `--cal-t-op` |
| `--sv-ht-tau` | `--cal-tau` |
| `--no-sv-inbatch-positive-only` | `--no-cal-ib-pos` |
| `--sv-apply-positive-only` | `--cal-ap-pos` |
| `--mask-repetitive-suffix` | `--mask-tail-rep` |

### 3.7 环境变量

| 主仓库 (Main) | Runner 仓库 (Sanitized) |
| --- | --- |
| `STEER_OPD_ROOT` | `RT_CORE_ROOT` |
| `STEER_OPD_PYTHON` | `RT_CORE_PYTHON` |
| `STEER_OPD_RUNTIME_PREFIX` | `RT_CORE_PREFIX` |
| `STEER_OPD_CUDA_HOME` | `RT_CORE_CUDA_HOME` |
| `STEER_OPD_METRIC_WORKERS` | `RT_CORE_WORKERS` |
| `STEER_OPD_GPU_ADMISSION` | `RT_CORE_GPU_LEASE` |
| `STEER_OPD_STATIC_SUPPORT` | `RT_CORE_VOCAB_SUP` |
| `STEER_OPD_SUPPORT_SIZE` | `RT_CORE_SUP_SIZE` |
| `STEER_OPD_CACHE_ONLY` | `RT_CORE_CACHE_ONLY` |
| `STEER_OPD_RUN_ROOT` | `RT_CORE_RUN_ROOT` |
| `STEER_OPD_HF_ATTENTION` | `RT_CORE_HF_ATTN` |
| `STEER_OPD_TRACE_ROLLOUT_TOKENS` | `RT_CORE_TRACE_TOK` |
| `STEER_OPD_ROLLOUT_TOKEN_TRACE_DIR` | `RT_CORE_TRACE_DIR` |
| `STEER_OPD_DAPO_VOCAB_SUPPORT` | `RT_CORE_GEN_SUP` |
| `DAPO_TEACHER_MODEL` | `RT_GEN_MODEL` |
| `DAPO_TEACHER_PYTHON` | `RT_GEN_PYTHON` |

### 3.8 核心 Python 函数 / 类 / 常量符号

| 主仓库 (Main) | Runner 仓库 (Sanitized) |
| --- | --- |
| `_opd_vocab_size` | `_rt_vocab_size` |
| `_opd_valid_output_ids` | `_rt_valid_output_ids` |
| `_opd_valid_output_mask` | `_rt_valid_output_mask` |
| `neg_opd_trajs` | `branch_b_trajs` |
| `neg_opd_tokens` | `branch_b_tokens` |
| `sv_protocol` | `cal_proto` |
| `_sv_teacher_passing_qids` | `_cal_ref_ids` |
| `_sv_classify_wrong` | `_cal_classify` |
| `_sv_train_gold` | `_cal_gold` |
| `cs_opd_tau` | `filter_cut` |
| `cs_opd_filter` | `filter_on` |
| `contrastive_student_mode` | `item_group` |
| `capture_student_contrastive_means` | `collect_group_means` |
| `capture_student_contrastive_units` | `collect_group_units` |
| `contrastive_wrong_right_direction` | `compute_group_delta` |
| `SOLUTION_RULES` | `EXTRA_RULES` |
| `solution_manifest` | `aux_index` |
| `solution_cache` | `aux_records` |
| `load_solutions` | `load_aux_data` |
| `build_solution_inputs` | `build_aux_requests` |
| `score_solution_suffixes` | `score_aux_requests` |
| `solution_advantage` | `adjust_value_d` |
| `route_solutions` | `adjust_aux_batch` |
| `solution_median` | `aux_a` |
| `solution_half` | `aux_b` |
| `solution_mean` | `aux_c` |
| `solution_residual` | `aux_d` |
| `solution_sum` | `aux_e` |
| `solution_discount` | `aux_f` |
| `solution_control` | `aux_g` |
| `solution_reverse` | `aux_h` |
| `rotate_blocks` | `batch_permute` |
| `solution_scoring` | `aux_phase` |
| `solution_stats` | `aux_status` |
| `v7_pool` | `batch_rule` |
| `apply_v7` | `adjust_batch` |
| `pooled_advantage` | `adjust_value` |
| `verified_residual` | `adjust_value_b` |
| `sibling_credit` | `adjust_value_c` |
| `v7_verified_likelihood_pool` | `proto_batch_4` |
| `raw_positive_penalty` | `metric_b1` |
| `pooled_positive_penalty` | `metric_b2` |
| `raw_failed_penalty` | `metric_b3` |
| `pooled_failed_penalty` | `metric_b4` |
| `SPHERICAL_VMF_LDA_PROJ_AXIS_ALGORITHM` | `ALGO_OP_12` |
| `SPHERICAL_VMF_LDA_PROTO_ALGORITHM` | `ALGO_OP_13` |
| `apply_v61_srpo_routing` | `route_batch` |
| `build_wrong_only_masks` | `mask_selected` |
| `capture_cs_opd_loo_projections` | `collect_item_vals` |
| `compute_cs_opd_loo_directions` | `compute_item_vals` |
| `cs_opd_filter_stats` | `ev_batch_filter` |
| `cs_opd_loo_binary_filter_v6` | `proto_batch_2` |
| `cs_opd_loo_direction` | `batch_vec` |
| `cs_opd_proj` | `batch_val` |
| `cs_opd_proj_sha256` | `batch_val_sha256` |
| `cs_opd_teacher_loo_capture` | `ph_batch_val` |
| `lambda_grpo` | `branch_weight` |
| `pos_grpo_tokens` | `branch_a_tokens` |
| `pos_grpo_trajectories` | `branch_a_trajectories` |
| `pos_grpo_trajs` | `branch_a_trajs` |
| `sample_routed_spherical_cs_opd_v61` | `proto_batch_3` |
| `spherical_proto_neg` | `grp_03` |
| `srpo_stats` | `route_stats` |
| `student_contrastive_wrong_only_v6` | `proto_batch_1` |
| `sv_history_probe` | `cal_history` |
| `v51_history_probe_read` | `ph_read_hist` |
| `v51_s0_probe_means` | `history_anchor` |
| `v61_lambda` | `branch_w` |
| `v61_queue` | `batch_queue` |
| `v61_srpo_routing_stats` | `ev_route` |
| `wrong_only` | `select_rows` |
| `wrong_only_mask_stats` | `ev_batch_mask` |
| `wrong_only_trajectories` | `selected_rows` |
| `SlidingContrastiveQueue` | `BatchQueue` |
| `wrong_minus_right` | `grp_01` |
| `right_minus_wrong` | `grp_02` |
| `NORM_ADD_ALGORITHM` | `ALGO_OP_02` |
| `DEFICIT_SLERP_ALGORITHM` | `ALGO_OP_03` |
| `UNIT_DEFICIT_SLERP_ALGORITHM` | `ALGO_OP_04` |
| `BRIDGE_DEFICIT_SLERP_ALGORITHM` | `ALGO_OP_05` |
| `BRIDGE2_DEFICIT_SLERP_ALGORITHM` | `ALGO_OP_06` |
| `SPHERICAL_VMF_PROTO_ALGORITHM` | `ALGO_OP_07` |
| `SPHERICAL_VMF_AXIS_ALGORITHM` | `ALGO_OP_08` |
| `SPHERICAL_VMF_SOFT_AXIS_ALGORITHM` | `ALGO_OP_09` |
| `SPHERICAL_VMF_LDA_AXIS_ALGORITHM` | `ALGO_OP_10` |
| `SPHERICAL_CONTRACTION_ALGORITHM` | `ALGO_OP_11` |
| `SlerpAlgorithm` | `OpAHandler` |
| `NormAddAlgorithm` | `OpCHandler` |
| `DeficitSlerpAlgorithm` | `OpEHandler` |
| `_UnitSphereDeficitSlerp` | `_OpUnitHandler` |
| `_SphericalVMFSteering` | `_OpGateHandler` |
| `_register_unit_deficit` | `_reg_unit_op` |
| `_register_spherical_vmf` | `_reg_gate_op` |
| `_SLERP_OPERATORS` | `_UNIT_OPERATORS` |
| `FROZEN_CF_PROTOCOL` | `BANK_PROTO_ID` |
| `PROBE_PROTOCOL` | `AUX_PROTO_ID` |
| `VALID_SV_VARIANTS` | `VALID_VARIANTS` |
| `LATE_DISC_MIN_POSITION` | `SEG_MIN_POS` |
| `MATH_CONTENT_BYTES` | `PROT_BYTE_SET` |
| `DEFAULT_REFERENCE_ROLLOUTS` | `DEFAULT_REF_RECORDS` |
| `DEFAULT_DAPO_REFERENCE_ROLLOUTS` | `DEFAULT_EXT_REF_RECORDS` |
| `apply_zeroleak_sv_offload` | `adjust_token_scores` |
| `apply_kv_steered_sv_tangent_calibration` | `calibrate_token_scores` |
| `load_frozen_crossfamily_bank` | `load_reference_vectors` |
| `frozen_crossfamily_vectors` | `select_reference_vectors` |
| `load_eqdepth_disc_directions` | `load_segment_vectors` |
| `orthogonalize_disc_directions` | `separate_segment_vectors` |
| `direction_from_batch` | `compute_batch_state` |
| `per_question_directions_from_batch` | `compute_item_states` |
| `load_probe_set` | `load_aux_items` |
| `load_probe_teacher_pools` | `load_aux_ref_pools` |
| `load_probe_teacher_pools_multi` | `load_aux_ref_pools_multi` |
| `is_sequence_probe_pools` | `is_seq_aux_pools` |
| `build_probe_batch` | `build_aux_batch` |
| `grade_probe_rollouts` | `score_aux_outputs` |
| `capture_probe_student_means` | `collect_aux_states` |
| `capture_probe_student_means_multi` | `collect_aux_states_multi` |
| `capture_probe_student_means_open_term` | `collect_aux_states_dual` |
| `direction_from_probe` | `compute_aux_state` |
| `direction_from_probe_multi` | `compute_aux_state_multi` |
| `build_tail_eos_gates` | `build_tail_mask` |
| `load_orth_axes_multi` | `load_proj_axes_multi` |
| `load_student_sv_direction` | `load_local_vec` |
| `student_h16_from_top_logprobs` | `top_entropy_from_lp` |
| `is_math_content_bytes` | `is_protected_bytes` |
| `build_low_entropy_teacher_gates` | `build_ref_sel_mask` |
| `build_low_entropy_student_gates` | `build_act_sel_mask` |
| `build_apply_gates` | `build_span_mask` |
| `build_student_style_mask` | `build_act_group_mask` |
| `build_discourse_boundary_teacher_gates` | `build_seg_boundary_mask` |
| `apply_style_anchor_regularization` | `apply_anchor_term` |
| `repetitive_suffix_keep_length` | `tail_keep_len` |
| `build_repetitive_suffix_masks` | `build_tail_masks` |
| `grade_inbatch_student_rollouts` | `check_batch_outputs` |
| `filter_passing_teacher_references` | `filter_valid_refs` |
| `reference_rollout_path` | `ref_records_path` |
| `load_reference_rollouts` | `load_ref_records` |
| `capture_answer_means` | `collect_pair_states` |
| `lda_kappa_from_units` | `estimate_op_l_gain` |
| `lda_stats` | `op_l_stats` |
| `lda_kappa` | `op_l_gain` |
| `lda_delta_m` | `op_l_delta` |
| `lda_std_m_student` | `op_l_std_act` |
| `lda_std_m_teacher` | `op_l_std_ref` |
| `lda_d_prime` | `op_l_sep` |
| `contraction_scale` | `compute_op_m_scale` |
| `contraction_beta` | `op_m_coeff` |
| `require_easysteer` | `require_backend` |
| `require_easysteer_gpu` | `require_backend_gpu` |
| `steer_plan` | `job_plan` |
| `sv_bank` | `vec_file` |
| `sv_max_context_len` | `cal_max_ctx` |
| `dynamic_sv` | `mode_b_rt` |
| `dynamic_sv_step` | `cal_step_idx` |
| `overlap_monitor` | `diag_monitor` |
| `overlap_metrics` | `diag_metrics` |
| `monitor_overlap` | `enable_diag` |
| `rethinking_defaults` | `base_defaults` |
| `teacher_reference_rollouts` | `ref_records` |
| `teacher_reference_sampling` | `ref_sampling` |
| `mask_repetitive_suffix` | `mask_tail_rep` |
| `_steer_opd_rollout_model_patched` | `_rt_rollout_model_patched` |
| `zeroleak_gamma` | `cal_g1_val` |
| `tangent_gamma` | `cal_g2_val` |
| `tangent_err_floor` | `cal_ef_val` |
| `probe_eqdepth_disc` | `aux_seg_bank` |
| `eqdepth_disc_bank` | `cal_seg_bank_val` |
| `style_anchor_coef` | `cal_anc_val` |
| `disc_alpha` | `cal_w2_val` |
| `disc_min_position` | `cal_seg_pos_val` |
| `orth_axes` | `cal_axes_val` |

### 3.9 额外目录映射

| 主仓库 (Main) | Runner 仓库 (Sanitized) |
| --- | --- |
| `assets/metadata/Qwen3.5-35B-A3B` | `assets/tok_ref` |

### 3.10 最小化文件清单（主仓 → Runner）

| 主仓库 (Main) | Runner 仓库 (Sanitized) |
| --- | --- |
| `scripts/dapo_benchmarks.py` | `scripts/eval_tasks.py` |
| `runtime/training/v7.py` | `runtime/engine/batch_rule.py` |
| `runtime/training/v7.patch` | `runtime/engine/batch_rule.patch` |
| `runtime/training/extend.patch` | `runtime/engine/continue_run.patch` |
| `runtime/training/external_evaluation.patch` | `runtime/engine/eval_sep.patch` |
| `.gitignore` | `.gitignore` |
| `configs/ablation.json` | `configs/templates/base_env.json` |
| `configs/opd/vanilla_quick.json` | `configs/templates/mode_a_fast.json` |
| `configs/opd/vanilla_formal.json` | `configs/templates/mode_a_full.json` |
| `configs/opd/dynamic_quick.json` | `configs/templates/mode_b_fast.json` |
| `configs/opd/dynamic_formal.json` | `configs/templates/mode_b_full.json` |
| `configs/opd/static_quick.json` | `configs/templates/mode_c_fast.json` |
| `configs/opd/static_formal.json` | `configs/templates/mode_c_full.json` |
| `ref/easysteer_runtime/manifest.json` | `ref/backend_manifest.json` |
| `ref/implementation_sources/rethinking_comparison.json` | `ref/runtime_defaults.json` |
| `runtime/easysteer_plugin/.gitignore` | `runtime/plugin/.gitignore` |
| `runtime/easysteer_plugin/pyproject.toml` | `runtime/plugin/pyproject.toml` |
| `runtime/baselines/native_training.patch` | `runtime/base/base_train.patch` |
| `runtime/training/actor_linear_backward.py` | `runtime/engine/linear_bwd.py` |
| `runtime/training/actor_linear_backward.patch` | `runtime/engine/linear_bwd.patch` |
| `runtime/training/dynamic_sv.py` | `runtime/engine/batch_cal.py` |
| `runtime/training/dynamic_sv.patch` | `runtime/engine/batch_cal.patch` |
| `runtime/training/evaluation_text.patch` | `runtime/engine/eval_io.patch` |
| `runtime/training/quick_opd.patch` | `runtime/engine/fast_mode.patch` |
| `scripts/runtime_env.sh` | `scripts/env.sh` |
| `scripts/prepare_training_runtime.py` | `scripts/prep_runtime.py` |
| `scripts/run_on_idle_gpus.py` | `scripts/gpu_dispatch.py` |
| `scripts/run_opd.py` | `scripts/run_job.py` |
| `scripts/run_opd.sh` | `scripts/run_job.sh` |
| `scripts/run_quick_opd.sh` | `scripts/run_fast.sh` |
| `scripts/run_dynamic_sv.sh` | `scripts/run_mode_b.sh` |
| `scripts/evaluate_opd.py` | `scripts/run_eval.py` |
| `scripts/eval_quick_suite.py` | `scripts/run_eval_suite.py` |
| `scripts/prepare_dapo_teacher_data.py` | `scripts/prep_gen_data.py` |
| `scripts/run_dapo_teacher.py` | `scripts/run_gen.py` |
| `scripts/run_dapo_teacher.slurm` | `scripts/run_gen.slurm` |
| `scripts/bootstrap_easysteer.py` | `scripts/init_backend.py` |
| `scripts/check_easysteer_runtime.py` | `scripts/check_backend.py` |
| `src/steer_opd/__init__.py` | `src/rt_core/__init__.py` |
| `src/steer_opd/artifact_paths.py` | `src/rt_core/path_index.py` |
| `src/steer_opd/artifact_reuse.py` | `src/rt_core/cache_reuse.py` |
| `src/steer_opd/batched_controlled.py` | `src/rt_core/batch_exec.py` |
| `src/steer_opd/checkpoint_identity.py` | `src/rt_core/ckpt_hash.py` |
| `src/steer_opd/compass_alignment.py` | `src/rt_core/span_align.py` |
| `src/steer_opd/compass_job.py` | `src/rt_core/ref_job.py` |
| `src/steer_opd/compass_scoring.py` | `src/rt_core/ref_score.py` |
| `src/steer_opd/direction_bank.py` | `src/rt_core/vec_store.py` |
| `src/steer_opd/easysteer_extraction.py` | `src/rt_core/act_capture.py` |
| `src/steer_opd/easysteer_plugin.py` | `src/rt_core/plugin_hooks.py` |
| `src/steer_opd/easysteer_static.py` | `src/rt_core/score_backend.py` |
| `src/steer_opd/easysteer_worker.py` | `src/rt_core/backend_worker.py` |
| `src/steer_opd/evaluation_text.py` | `src/rt_core/eval_records.py` |
| `src/steer_opd/execution_policy.py` | `src/rt_core/exec_policy.py` |
| `src/steer_opd/experiment_runtime.py` | `src/rt_core/runtime_util.py` |
| `src/steer_opd/extraction.py` | `src/rt_core/seq_encode.py` |
| `src/steer_opd/generation_policy.py` | `src/rt_core/gen_policy.py` |
| `src/steer_opd/math_data.py` | `src/rt_core/task_data.py` |
| `src/steer_opd/method_config.py` | `src/rt_core/cfg_schema.py` |
| `src/steer_opd/opd_evaluation.py` | `src/rt_core/eval_runner.py` |
| `src/steer_opd/operators.py` | `src/rt_core/vec_ops.py` |
| `src/steer_opd/overlap_tuning.py` | `src/rt_core/stat_tune.py` |
| `src/steer_opd/prefix_matching.py` | `src/rt_core/prefix_map.py` |
| `src/steer_opd/raw_additive.py` | `src/rt_core/lin_ops.py` |
| `src/steer_opd/resumable_core.py` | `src/rt_core/core_io.py` |
| `src/steer_opd/retention.py` | `src/rt_core/retain_policy.py` |
| `src/steer_opd/rollout_topk.py` | `src/rt_core/topk_io.py` |
| `src/steer_opd/sft_baseline.py` | `src/rt_core/aux_base.py` |
| `src/steer_opd/sft_opd_baseline.py` | `src/rt_core/model_export.py` |
| `src/steer_opd/stage_contracts.py` | `src/rt_core/stage_spec.py` |
| `src/steer_opd/stage_io.py` | `src/rt_core/stage_fs.py` |
| `src/steer_opd/static_masks.py` | `src/rt_core/pos_masks.py` |
| `src/steer_opd/static_screen.py` | `src/rt_core/score_batch.py` |
| `src/steer_opd/steering.py` | `src/rt_core/vec_math.py` |
| `src/steer_opd/strength_schedule.py` | `src/rt_core/scale_sched.py` |
| `src/steer_opd/sv_retention.py` | `src/rt_core/vec_retain.py` |
| `src/steer_opd/training/__init__.py` | `src/rt_core/engine/__init__.py` |
| `src/steer_opd/training/__main__.py` | `src/rt_core/engine/__main__.py` |
| `src/steer_opd/training/benchmarks.py` | `src/rt_core/engine/eval_sets.py` |
| `src/steer_opd/training/checkpoint_policy.py` | `src/rt_core/engine/ckpt_policy.py` |
| `src/steer_opd/training/config.py` | `src/rt_core/engine/loss_cfg.py` |
| `src/steer_opd/training/failure_report.py` | `src/rt_core/engine/diag_report.py` |
| `src/steer_opd/training/idle_launch.py` | `src/rt_core/engine/gpu_launch.py` |
| `src/steer_opd/training/losses.py` | `src/rt_core/engine/loss_fn.py` |
| `src/steer_opd/training/overlap_agent.py` | `src/rt_core/engine/diag_agent.py` |
| `src/steer_opd/training/overlap_agent.yaml` | `src/rt_core/engine/diag_agent.yaml` |
| `src/steer_opd/training/overlap_monitor.py` | `src/rt_core/engine/diag_monitor.py` |
| `src/steer_opd/training/p0_protocol.py` | `src/rt_core/engine/eval_proto.py` |
| `src/steer_opd/training/paths.py` | `src/rt_core/engine/run_paths.py` |
| `src/steer_opd/training/placement_probe.py` | `src/rt_core/engine/slot_probe.py` |
| `src/steer_opd/training/process_cleanup.py` | `src/rt_core/engine/proc_clean.py` |
| `src/steer_opd/training/resume_handover.py` | `src/rt_core/engine/resume_io.py` |
| `src/steer_opd/training/retention.py` | `src/rt_core/engine/ckpt_retain.py` |
| `src/steer_opd/training/rethinking_defaults.py` | `src/rt_core/engine/base_defaults.py` |
| `src/steer_opd/training/rollout_logprobs.py` | `src/rt_core/engine/sample_lp.py` |
| `src/steer_opd/training/rollout_routes.py` | `src/rt_core/engine/sample_routes.py` |
| `src/steer_opd/training/rollout_seeds.py` | `src/rt_core/engine/sample_seeds.py` |
| `src/steer_opd/training/rollout_token_trace.py` | `src/rt_core/engine/tok_trace.py` |
| `src/steer_opd/training/rollout_weight_transfer.py` | `src/rt_core/engine/weight_sync.py` |
| `src/steer_opd/training/run_verl.sh` | `src/rt_core/engine/run_engine.sh` |
| `src/steer_opd/training/scorer_client.py` | `src/rt_core/engine/score_client.py` |
| `src/steer_opd/training/scorer_service.py` | `src/rt_core/engine/score_srv.py` |
| `src/steer_opd/training/scoring.py` | `src/rt_core/engine/score_prep.py` |
| `src/steer_opd/training/scoring_request.py` | `src/rt_core/engine/score_req.py` |
| `src/steer_opd/training/self_contrastive.py` | `src/rt_core/engine/aux_contrast.py` |
| `src/steer_opd/training/shared_pool.py` | `src/rt_core/engine/pool_sync.py` |
| `src/steer_opd/training/sleep_engine.py` | `src/rt_core/engine/idle_engine.py` |
| `src/steer_opd/training/split_rollout.py` | `src/rt_core/engine/split_gen.py` |
| `src/steer_opd/training/storage.py` | `src/rt_core/engine/disk_quota.py` |
| `src/steer_opd/training/telemetry.py` | `src/rt_core/engine/event_log.py` |
| `src/steer_opd/training/verl_adapter.py` | `src/rt_core/engine/train_adapt.py` |
| `src/steer_opd/training/verl_agent.py` | `src/rt_core/engine/gen_agent.py` |
| `src/steer_opd/training/verl_agent.yaml` | `src/rt_core/engine/gen_agent.yaml` |
| `src/steer_opd/training/verl_entry.py` | `src/rt_core/engine/train_entry.py` |
| `src/steer_opd/training/verl_plan.py` | `src/rt_core/engine/plan_builder.py` |
| `src/steer_opd/training/verl_reward.py` | `src/rt_core/engine/eval_grade.py` |
| `src/steer_opd/training/verl_trainer.py` | `src/rt_core/engine/train_loop.py` |


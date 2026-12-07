# First attempt · Math-100 快测

记录截至 2026-12-05 本地已归档的结果。Math-100 指 MATH-500 文件顺序的前 100 题。评测对象是初始模型或第 2 步的裸学生，每题采样 1 条，seed `42`，最多生成 16384 个新 token。训练内评测由 veRL 调用 vLLM rollout worker，离线评测由独立 vLLM 实例加载导出的 checkpoint。表中长度以 token 为单位，`K=1024`，离线截断率为 `cutoff_count / 100`。 [评测入口](../.runtime/evaluate_vanilla_quick_initial.py) · [离线评测记录](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/dynamic_alpha003_4k_ref4k/metrics.json)

已完成的训练快测均用 Qwen3.5-35B-A3B 教师和 Qwen3-4B 初始学生，采用 `traditional_opd`，学习率 `1e-5`，训练 2 步，每步 32 题 × 4 条。单卡 H200 上学生 vLLM 显存预算为 `0.80`，教师为 `0.96`，教师评分窗口为 24576 总 token。早期 Vanilla checkpoint 使用 `offload_policy=true`，其余已完成的两步快测使用 `false`。动态 SV 的教师层从 0 编号。 [早期 Vanilla 运行配置](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_vanilla_json_v1_single_gpu0/metadata/verl_config.json) · [4K 动态运行计划](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_alpha003_4k_ref4k_ablation_math100_single_gpu0_policy0/metadata/plan.json)

## 配置和准确率

| 实验 | 学生 rollout 新 token | SV 提取总 token | 教师参考新 token | 注入层 / Slerp α | 训练内 Math-100 | 离线 Math-100 | 离线截断率 | 记录 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| 初始学生 Qwen3-4B | — | — | — | — | — | 84/100 | 1% | [评测](../outputs/step_5_eval/vanilla_quick_math100_20261205/initial_student/metrics.json) |
| 冻结教师 Qwen3.5-35B-A3B | — | — | — | — | — | 97/100 | 0% | [评测](../outputs/step_5_eval/vanilla_quick_math100_20261205/teacher/metrics.json) |
| 早期 Vanilla，扩题后复测同一 checkpoint | 16K | — | — | α=0 | — | **92/100** | 6% | [离线复测](../outputs/step_5_eval/vanilla_quick_math100_20261205/step_2_student/metrics.json) |
| 早期动态 SV，含同一 checkpoint 离线复测 | 16K | 2K | 2K | L29 / 0.10 | 81/100 | 79/100 | 14% | [训练内](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_json_v1_math100_single_gpu0_policy0/evaluation/metrics/step_2.json) · [离线复测](../outputs/step_5_eval/vanilla_quick_math100_20261205/dynamic_step_2_student/metrics.json) |
| Vanilla 16K 重跑 | 16K | — | — | α=0 | — | 89/100 | 8% | [评测](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/vanilla/metrics.json) |
| 动态 SV 16K | 16K | 2K | 2K | L29 / 0.03 | — | 84/100 | 13% | [评测](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/dynamic_alpha003/metrics.json) |
| Vanilla 4K | 4K | — | — | α=0 | — | **90/100** | 4% | [评测](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/vanilla_4k/metrics.json) |
| 动态 SV 4K，教师参考 2K | 4K | 4K | 2K | L29 / 0.03 | — | 88/100 | 5% | [评测](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/dynamic_alpha003_4k/metrics.json) |
| 动态 SV 4K，教师参考 4K | 4K | 4K | 4K | L29 / 0.03 | — | **91/100** | 4% | [评测](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/dynamic_alpha003_4k_ref4k/metrics.json) |
| 动态 SV L35 方案 | 16K | 2K | 2K | L35 / 0.03 | — | — | — | [配置，未见归档成绩](../.runtime/opd_quick_ablation/dynamic_l35_alpha003.json) |
| 当前默认动态 SV 4K | 4K | 4K | 4K | L29 / 0.10 | — | — | — | [配置，未见归档成绩](../configs/opd/dynamic_quick.json) |

在 4K 学生 rollout 和 4K SV 提取的 L29 / 0.03 对照中，教师参考上限由 2K 提到 4K，对应离线成绩从 88/100 到 91/100，逐题新增 8 道答对、5 道答错。4K 参考组比同档 Vanilla 的 90/100 多答对 1 题，逐题是新增 4 道答对、3 道答错。每个离线分数来自 seed 42 下的一次评测。 [2K 参考](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/dynamic_alpha003_4k/metrics.json) · [4K 参考](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/dynamic_alpha003_4k_ref4k/metrics.json) · [4K Vanilla](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/vanilla_4k/metrics.json)

早期动态 checkpoint 的 81/100 与 79/100 都使用 BF16 和 seed 42，按题号对齐后有 74 题的回答文本不同，忽略空白后计数相同。早期 Vanilla 的训练内评测仍是前 30 题，得分 28/30。同一 checkpoint 的离线前 30 题为 27/30，完整 Math-100 为 92/100。 [动态训练内回答](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_json_v1_math100_single_gpu0_policy0/evaluation/responses/step_2.jsonl) · [动态离线回答](../outputs/step_5_eval/vanilla_quick_math100_20261205/dynamic_step_2_student/responses.json) · [Vanilla 训练内指标](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_vanilla_json_v1_single_gpu0/evaluation/metrics/step_2.json) · [Vanilla 离线分段结果](../outputs/step_5_eval/vanilla_quick_math100_20261205/comparison.json)

## 离线评测的停止原因和回答长度

从逐题记录的 `finish_reason` 分组。`length` 表示达到 16K 评测上限，`repetition` 表示触发重复检测，`stop` 是引擎记录的常规停止。表中每个分数的分母是该组题数，空组记为「—」。回答长度按 `token_ids` 计数。 [评测记录生成代码](../.runtime/evaluate_vanilla_quick_initial.py)

| 实验 | 平均 / 中位 token | 截断 `length` 答对 / 题数 | 重复 `repetition` 答对 / 题数 | 常规 `stop` 答对 / 题数 | 逐题记录 |
|---|---:|---:|---:|---:|---|
| 初始学生 | 1021.3 / 465.5 | 0/1 | — | 84/99 | [回答](../outputs/step_5_eval/vanilla_quick_math100_20261205/initial_student/responses.json) |
| 冻结教师 | 1268.9 / 745.5 | — | 4/6 | 93/94 | [回答](../outputs/step_5_eval/vanilla_quick_math100_20261205/teacher/responses.json) |
| 早期 Vanilla | 2383.4 / 536.5 | 3/6 | 2/5 | 87/89 | [回答](../outputs/step_5_eval/vanilla_quick_math100_20261205/step_2_student/responses.json) |
| 早期动态 SV，α=0.10 | 2816.2 / 517 | 0/14 | 0/4 | 79/82 | [回答](../outputs/step_5_eval/vanilla_quick_math100_20261205/dynamic_step_2_student/responses.json) |
| Vanilla 16K 重跑 | 2532.3 / 496 | 1/8 | 0/1 | 88/91 | [回答](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/vanilla/responses.json) |
| 动态 SV 16K，α=0.03 | 3157.0 / 507.5 | 1/13 | 3/4 | 80/83 | [回答](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/dynamic_alpha003/responses.json) |
| Vanilla 4K | 1684.7 / 525.5 | 0/4 | 0/2 | 90/94 | [回答](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/vanilla_4k/responses.json) |
| 动态 SV 4K，教师参考 2K | 1937.5 / 491 | 1/5 | 0/4 | 87/91 | [回答](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/dynamic_alpha003_4k/responses.json) |
| 动态 SV 4K，教师参考 4K | 1810.6 / 490 | 0/4 | 0/2 | 91/94 | [回答](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/dynamic_alpha003_4k_ref4k/responses.json) |

两组 4K 动态快测的中位回答长度接近（491 和 490 token）。教师参考上限从 2K 到 4K 时，截断从 5 题降到 4 题，重复停止从 4 题降到 2 题。早期 α=0.10 动态组的离线错题中，14 题触顶、4 题由重复检测停止，占 21 道错题中的 18 道。 [2K 参考回答](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/dynamic_alpha003_4k/responses.json) · [4K 参考回答](../outputs/step_5_eval/opd_quick_ablation_math100_20261205/dynamic_alpha003_4k_ref4k/responses.json) · [早期动态回答](../outputs/step_5_eval/vanilla_quick_math100_20261205/dynamic_step_2_student/responses.json)

## 训练 rollout 和 overlap

每格按 step 1 → step 2 排列，均在当步更新前测量。Top16 overlap 比较同一可见前缀上兼容的候选数，`P_overlap` 统计兼容候选的原始概率质量。表中使用 token 加权均值，覆盖率指参与计算的回答 token 占比。H16 是学生 Top16 条件熵，单位 nats。Vanilla 使用原冻结教师，动态组使用当步注入后的教师。SV 范数为归一化前的值。四组动态快测的两步都使用了 32/32 题构造方向，均成功注入。 [指标定义](overlap.md) · [聚合实现](../src/steer_opd/training/overlap_monitor.py)

| 实验 | 学生回答均值（token） | 触及训练长度上限 | Top16 overlap | P_overlap | 覆盖率 | 学生 H16 | SV 原始范数 | 记录 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 早期 Vanilla | 6005.9 → 7809.0 | 11.72% → 21.88% | 0.6339 → 0.6276 | 0.9576 → 0.9615 | 99.987% → 99.991% | 0.1552 → 0.1496 | — | [overlap](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_vanilla_json_v1_single_gpu0/logs/training_events.jsonl) · [长度](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_vanilla_json_v1_single_gpu0/logs/console.log) |
| 早期动态 SV，α=0.10 | 6005.9 → 8253.3 | 11.72% → 31.25% | 0.6332 → 0.6132 | 0.9596 → 0.9720 | 99.987% → 99.993% | 0.1552 → 0.1131 | 1.0084 → 0.9606 | [overlap](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_json_v1_math100_single_gpu0_policy0/logs/training_events.jsonl) · [长度](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_json_v1_math100_single_gpu0_policy0/logs/console.log) |
| Vanilla 16K 重跑 | 6005.9 → 8646.5 | 11.72% → 28.13% | 0.6339 → 0.6213 | 0.9576 → 0.9611 | 99.987% → 99.993% | 0.1552 → 0.1538 | — | [overlap](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_vanilla_ablation_math100_single_gpu0_policy0/logs/training_events.jsonl) · [长度](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_vanilla_ablation_math100_single_gpu0_policy0/logs/console.log) |
| 动态 SV 16K，α=0.03 | 6005.9 → 7598.6 | 11.72% → 21.09% | 0.6338 → 0.6300 | 0.9584 → 0.9614 | 99.987% → 99.991% | 0.1552 → 0.1538 | 1.0065 → 0.9537 | [overlap](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_alpha003_ablation_math100_single_gpu0_policy0/logs/training_events.jsonl) · [长度](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_alpha003_ablation_math100_single_gpu0_policy0/logs/console.log) |
| Vanilla 4K | 3466.3 → 3619.0 | — | 0.6654 → 0.6718 | 0.9368 → 0.9334 | 99.988% → 99.992% | 0.2284 → 0.2560 | — | [overlap](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_vanilla_4k_ablation_math100_single_gpu0_policy0/logs/training_events.jsonl) · [长度](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_vanilla_4k_ablation_math100_single_gpu0_policy0/logs/console.log) |
| 动态 SV 4K，教师参考 2K | 3466.3 → 3495.3 | — | 0.6651 → 0.6690 | 0.9381 → 0.9344 | 99.988% → 99.990% | 0.2284 → 0.2547 | 1.1106 → 1.0422 | [overlap](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_alpha003_4k_ablation_math100_single_gpu0_policy0/logs/training_events.jsonl) · [长度](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_alpha003_4k_ablation_math100_single_gpu0_policy0/logs/console.log) |
| 动态 SV 4K，教师参考 4K | 3466.3 → 3661.0 | — | 0.6655 → 0.6674 | 0.9383 → 0.9384 | 99.988% → 99.993% | 0.2284 → 0.2400 | 1.0613 → 1.0355 | [overlap](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_alpha003_4k_ref4k_ablation_math100_single_gpu0_policy0/logs/training_events.jsonl) · [长度](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_alpha003_4k_ref4k_ablation_math100_single_gpu0_policy0/logs/console.log) |

触及训练长度上限取 veRL 的 `response_length/clip_ratio`，它统计回答长度等于响应张量宽度的比例。16K 组的生成上限和张量宽度都是 16K。4K 组的响应张量仍为 16K，日志只显示每步最长回答到过 4096，实际触及 4096 的比例缺失。 [veRL 长度指标](../.runtime/verl_training/verl-61adb0c7eb90730306e7794c2bf248331211e657/verl/trainer/ppo/metric_utils.py#L573) · [4K 组运行配置](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_alpha003_4k_ref4k_ablation_math100_single_gpu0_policy0/metadata/verl_config.json)

在三组 4K 快测里，教师参考 4K 的动态组第 2 步 `P_overlap` 最高（0.9384），Top16 overlap 最低（0.6674），离线得分为 91/100。早期 α=0.10 动态组第 2 步的 `P_overlap` 为 0.9720，离线得分为 79/100。跨 run 比较 overlap 时，学生轨迹和回答长度也会影响测量值。 [4K 参考组 overlap](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_alpha003_4k_ref4k_ablation_math100_single_gpu0_policy0/overlap/latest.json) · [早期动态 overlap](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/quick_dynamic_json_v1_math100_single_gpu0_policy0/overlap/latest.json)

---

## 2026-12-06 · P0 E0 Vanilla 4K（32 步）评测与 `pp=2.0` 复测诊断

完成 32 步正式 P0 E0 Vanilla 训练（`p0_e0_vanilla_n1024_32steps_spans_gpu0_v1_eval_deferred`）：`Qwen3.5-35B-A3B → Qwen3-4B`（非思考模式），`traditional_opd`，`alignment = spans`，`lr = 1e-6`，每步 32 题 × 4 条 = 128 条 rollout，训练新增上限 **4096**（`presence_penalty = 0.0`），评分窗口 24576。离线快评使用统一探索套件 **MATH-100（100×1）+ AIME2025 `avg@4`（30×4 = 120 条）**，评测新增上限 16384，`temp = 0.7, top_p = 0.8, top_k = 20`。 [训练计划](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/p0_e0_vanilla_n1024_32steps_spans_gpu0_v1_eval_deferred/metadata/plan.json) · [pp=0.0 汇总](../outputs/step_5_eval/p0_e0_vanilla_math100_aime4/summary.json) · [Step 32 pp=2.0 复测](../outputs/step_5_eval/p0_e0_vanilla_math100_aime4_pp2/AIME2025/step_32/metrics.json)

### 离线评测结果（`pp=0.0` vs Step 32 `pp=2.0` 诊断）

| Benchmark | Step | `presence_penalty` | 准确率 / avg@4 | 正确轨数 | 平均 / 中位 token | `stop` | `length` (16K 截断) | `repetition` | 记录 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MATH-100 | 0 | 0.0 | 84.0% | 84 / 100 | 1021.3 / 465.5 | 99 | 1 | 0 | [metrics](../outputs/step_5_eval/p0_e0_vanilla_math100_aime4/MATH-100/step_0/metrics.json) |
| MATH-100 | 16 | 0.0 | **88.0%** | **88 / 100** | 936.0 / 454.0 | 100 | 0 | 0 | [metrics](../outputs/step_5_eval/p0_e0_vanilla_math100_aime4/MATH-100/step_16/metrics.json) |
| MATH-100 | 32 | 0.0 | 84.0% | 84 / 100 | 1706.6 / 464.5 | 90 | 7 | 3 | [metrics](../outputs/step_5_eval/p0_e0_vanilla_math100_aime4/MATH-100/step_32/metrics.json) |
| AIME2025 | 0 | 0.0 | 15.0% | 18 / 120 | 3530.6 / 2364.0 | 100 | 5 | 15 | [metrics](../outputs/step_5_eval/p0_e0_vanilla_math100_aime4/AIME2025/step_0/metrics.json) |
| AIME2025 | 16 | 0.0 | **22.5%** | **27 / 120** | 5690.8 / 3523.5 | 83 | 16 | 21 | [metrics](../outputs/step_5_eval/p0_e0_vanilla_math100_aime4/AIME2025/step_16/metrics.json) |
| AIME2025 | 32 | 0.0 | 17.5% | 21 / 120 | 9510.0 / 16384.0 | 41 | **63** (52.5%) | 16 | [metrics](../outputs/step_5_eval/p0_e0_vanilla_math100_aime4/AIME2025/step_32/metrics.json) |
| AIME2025 | 32 | **2.0** | 18.3% | 22 / 120 | 6881.1 / 3612.5 | 64 | **34** (28.3%) | 22 | [metrics](../outputs/step_5_eval/p0_e0_vanilla_math100_aime4_pp2/AIME2025/step_32/metrics.json) |

### 训练期 4K rollout 健康度演化（`p0_rollout_health`，每步 128 条）

来源：[training_events.jsonl](../outputs/step_4_train/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/p0_e0_vanilla_n1024_32steps_spans_gpu0_v1_eval_deferred/logs/training_events.jsonl)

| Step | 答对 `correct` | 未出 EOS `without_eos` | 其中答对但未出 EOS | 复读无 EOS `repeated_without_eos` | 参与 EOS 监督 `eos_supervised` |
|---:|---:|---:|---:|---:|---:|
| 1 | 13 / 128 | 74 (57.8%) | 0 | 5 | 54 |
| 4 | 16 / 128 | 55 (43.0%) | 0 | 9 | 73 |
| 8 | 23 / 128 | 53 (41.4%) | 0 | 3 | 75 |
| 12 | 10 / 128 | 82 (64.1%) | 1 | 6 | 46 |
| 16 | 17 / 128 | 97 (75.8%) | 5 | 6 | 31 |
| 20 | 9 / 128 | **113 (88.3%)** | 1 | 18 | **15** |
| 24 | 6 / 128 | 112 (87.5%) | 0 | 9 | 16 |
| 28 | 7 / 128 | 108 (84.4%) | 0 | 19 | 20 |
| 32 | 14 / 128 | 91 (71.1%) | 0 | 10 | 37 |

### 诊断结论与训练上限修订

1. **Step 16→32 掉分是权重真实退化，而非 `pp=0.0` 评测假象**：在 Step 32 的 AIME2025 评测中开启 `presence_penalty=2.0` 后，虽然 16K 截断从 63 条（52.5%）降到 34 条（28.3%）、中位长度从 16384 降回 3612.5，但 `avg@4` 仅从 **17.5%（21/120）微升至 18.3%（22/120）**，仍显著低于 Step 16 的 **22.5%（27/120）**；且仍有 **56/120（46.7%）** 无法正常 `stop`（34 截断 + 22 复读）。
2. **截断样本呈“伪推理死循环”而非简单字面复读**：抽检 `pp=2.0` 下的 34 条 16K 截断轨迹，其中 **33/34 连 `\boxed{}` 都没输出**，尾部表现为逐项暴力枚举（如 `b=227, 228, 229...`）或反复打转确认，说明 `pp=2.0` 只能压词面复读、无法修复已退化的推理收敛与终止能力。
3. **4K 硬截断导致中后期 EOS 监督枯竭**：OpenThoughts3 难数学题上，4K 上限使训练中期（Step 16–28）高达 **76%–88%** 的学生 rollout 提前硬截断、`eos_supervised` 骤降至 `15–31 / 128`；叠加原教师在 S0 测出的负向区分度（`vanilla_ra_margin = -0.0506`），导致 Vanilla 在 Step 16 见顶后于 Step 32 坍塌。
4. **后续决策**：正式训练的学生生成新增 token 上限**由 4096 改回 16384（16K）**，以完整监督 EOS；64 题风格探针集 $\mathcal{P}$ 也同步**取消 `< 4K` 截断限制**，统一按 **16K 生成上限 + 师生双对且正常 EOS** 筛选（已在 [run_p0_e0.py](../scripts/run_p0_e0.py)、[p0_s0_v2.py](../src/steer_opd/p0_s0_v2.py)、[p0_v2.md](p0_v2.md) 与 [steer_opd_改进V2.md](steer_opd_改进V2.md) 同步修订）。暂时不先重跑 16K Vanilla，先完成全 EasySteer S0-v2 体检并直接跑 16K Steer MVP。

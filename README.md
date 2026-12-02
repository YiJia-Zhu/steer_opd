# Steering-assisted OPD

固定Qwen3.5-35B-A3B教师与Qwen3-4B学生，研究激活方向干预、师生分布相容性与OPD学习。训练支持教师空间的静态 SV 和动态 SV。

- [代码框架逻辑](docs/代码框架逻辑.md)：先看共同参数与全流程表，再看训练内部拆分、启动／恢复、验收与日志。
- [实验计划](docs/ablation.md)：实验授权、方案、选参与执行记录。
- [文档索引](docs/README.md)：研究稿、指标算例、耗时、文献及备份指南。
- [当前配置模板](configs/ablation.json)与[输出结构](输出结构.md)：配置入口、阶段目录及SHA复用规则。
- [TODO](TODO.md)：保留的任务检查记录。

## 运行环境

项目使用 Python 3.12。激活提取和教师评分使用 EasySteer，OPD 训练使用独立的 veRL 环境。按本机 NVIDIA 驱动选择兼容的 PyTorch、vLLM 和 CUDA 工具链。

## 实验入口

手动CPU预览使用`bash scripts/run_ablation.sh --check`；它不启动模型。GPU运行需使用对应的显式运行入口和独立配置，模板`execution_hold`保留。新参数不能覆盖已完成身份，既有模型／数据资产只读；当前流程和历史结果不在本页重复维护。

Vanilla 和动态 Steer OPD 共用 `scripts/run_opd.sh`，四份配置覆盖快测与正式训练。[Vanilla 快测](configs/opd/vanilla_quick.json) · [动态 Steer 快测](configs/opd/dynamic_quick.json) · [Vanilla 正式](configs/opd/vanilla_formal.json) · [动态 Steer 正式](configs/opd/dynamic_formal.json)

186 的五卡布局把每批 32 题平分给两个学生 rollout 服务。GPU 0 上的 A100 跑 TP1，并与教师分时使用。GPU 1–4 上的四张 3090 通过同一个 vLLM 服务跑 DP4、TP1，同一组卡也运行学生 FSDP2。两个服务均使用 vLLM 默认的调度上限。

```bash
bash scripts/run_opd.sh configs/opd/vanilla_quick.json --check
bash scripts/run_opd.sh configs/opd/dynamic_quick.json --check
```

`--check` 是默认模式，输出实际训练计划和 veRL 参数。`--prepare` 在 CPU 冻结运行计划和数据。`--run` 启动或恢复该配置的运行。修改训练参数后使用新的 `run_name`。Vanilla 和动态 Steer 的 OPD JSON 直接指定模型、tokenizer 和训练题集。

`student_sampling` 给出学生训练采样参数，`evaluation.max_response_tokens` 控制裸学生评测的输出长度。动态 Steer 的 `teacher_reference_sampling` 独立设置教师参考答案的温度、`top_p`、`top_k`、存在惩罚和输出长度。`steering.sv_max_context_len` 是方向提取的上下文上限，`teacher_scoring.max_context_tokens` 是教师评分的上下文上限。

动态训练直接读 step 0 冻结题集。每步生成 32 题 × 4 条学生回答和 32 条教师参考，由同一个教师读取两组文本，提取本批 S−T 后沿原学生回答注入评分。[动态 SV 入口](scripts/run_dynamic_sv.sh) · [方向定义](docs/ablation.md#动态-sv)

静态快测可填入已有 bank，`steering.bank` 为 `null` 时使用默认 bank。静态正式运行在该字段为 `null` 时执行或复用 SV 准备流程。[静态快测](configs/opd/static_quick.json) · [静态正式](configs/opd/static_formal.json)

全流程使用[`scripts/run_full_pipeline.sh`](scripts/run_full_pipeline.sh)，超参数及可选项集中在脚本开头。`--prepare-data`在CPU冻结1024题；`--check`预览；`--run`依次执行全局SV准备、all注入的全训练集overlap和OPD，默认Slerp0.1。全部1024题共用于SV、overlap和训练，无Select／Confirm；每step32题×4条回答，最多64步，每16步及末步评测裸学生。

无 steering 的训练对比共用 `scripts/baselines.sh`。脚本开头的 `BASELINES=(vanilla compassopd)` 决定串行顺序，每个方法从同一初始学生独立训练。默认 `bash scripts/baselines.sh --check` 在 CPU 预览两组。只运行纯 CompassOPD 可用 `METHODS=compassopd GPU_IDS=0,4 bash scripts/baselines.sh --run`。[启动脚本](scripts/baselines.sh) · [方法与配置](docs/ablation.md#无-steering-的训练基线)

per-sample及其机制／参数消融见[提取协议](docs/ablation.md#提取与评分分开)：学生每题先rollout 4条，冻结教师逐条读取后取均值，减去教师参考回答的池化值，每题构建一个S−T方向；四条只用于提取，overlap仍沿用原每题一条固定回答。该协议已实现，437项CPU回归及师生GPU验收通过，16组矩阵已完成。

OPD 默认每步保存一份完整的续训 checkpoint，包含模型、优化器、调度器、随机数和数据加载进度。最新完整状态验证成功后再清理上一份。每 16 步及计划末步长期归档模型权重，供评测和比较。

16组S−T消融已于2026-11-19 04:16完成，结果统一保存在项目`outputs/`，见[汇总分析](outputs/step_6_summary/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/matrix16_n1024_ST_L29_a0.1_53a97cdb70_v1/analysis.md)及[完整CSV](outputs/step_6_summary/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/matrix16_n1024_ST_L29_a0.1_53a97cdb70_v1/comparison.csv)。4类bank和4096条提取rollout保留在对应step目录；该汇总目录的`metadata/implementation/`保留完整源码快照与补丁。隔离工作树已删除，训练使用的主目录源码保持不变。

原全流程的1024题overlap已完成。旧OPD在2次更新后因生成字节的UTF-8对齐错误退出；修复通过429项CPU回归及包检查，2026-11-19已在tmux ste中以新身份`opd_n1024_project_outputs_utf8_v2`从初始学生重跑。训练仍使用GPU2／3、原SV和相同超参数，输出位于项目`outputs/step_4_train/`；启动及验证凭据保存在audit/opd_utf8_restart_20261119。

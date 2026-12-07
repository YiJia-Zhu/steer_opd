# Steering-assisted OPD

固定Qwen3.5-35B-A3B教师与Qwen3-4B学生，研究激活方向干预、师生分布相容性与OPD学习。训练支持教师空间的静态 SV 和动态 SV。

- [代码框架逻辑](docs/代码框架逻辑.md)：先看共同参数与全流程表，再看训练内部拆分、启动／恢复、验收与日志。
- [实验计划](docs/ablation.md)：实验授权、方案、选参与执行记录。
- [文档索引](docs/README.md)：研究稿、指标算例、耗时、文献及备份指南。
- [OPD 配置](configs/opd) · [历史 overlap 配置模板](configs/ablation.json) · [输出结构与 SHA 复用规则](输出结构.md)
- [TODO](TODO.md)：保留的任务检查记录。

## 运行环境

项目使用 Python 3.12。激活提取和教师评分使用 EasySteer，OPD 训练使用独立的 veRL 环境。按本机 NVIDIA 驱动选择兼容的 PyTorch、vLLM 和 CUDA 工具链。

## 实验入口

手动CPU预览使用`bash scripts/run_ablation.sh --check`；它不启动模型。GPU运行需使用对应的显式运行入口和独立配置，模板`execution_hold`保留。新参数不能覆盖已完成身份，既有模型／数据资产只读；当前流程和历史结果不在本页重复维护。

Vanilla、动态 Steer 和静态 Steer OPD 共用 `scripts/run_opd.sh`。三种方法的快测和正式配置都默认使用单卡 GPU 0，对应本机的 H200 NVL。[OPD 配置](configs/opd)

186 服务器使用 `configs/opd/*_5gpu.json`。五卡布局把每批 32 题平分给两个学生 rollout 服务。GPU 0 上的 A100 跑 TP1，并与教师分时使用。GPU 1–4 上的四张 3090 通过同一个 vLLM 服务跑 DP4、TP1，同一组卡也运行学生 FSDP2。两个服务均使用 vLLM 默认的调度上限。

```bash
bash scripts/run_opd.sh configs/opd/vanilla_quick.json --check
bash scripts/run_opd.sh configs/opd/dynamic_quick.json --check
bash scripts/run_opd.sh configs/opd/dynamic_quick_5gpu.json --check
```

`--check` 是默认模式，输出实际训练计划和 veRL 参数。`--prepare` 在 CPU 冻结运行计划和数据。`--run` 启动或恢复该配置的运行。修改训练参数后使用新的 `run_name`。Vanilla 和动态 Steer 的 OPD JSON 直接指定模型、tokenizer 和训练题集。

单卡配置使用独立运行名和仓库附带的冻结题集，也可指定自定义题集。师生分别以 TP1 推理。每步学生生成后先释放 rollout 权重和 KV，再唤醒教师。教师评分并休眠后，学生训练。更新及存档后，学生训练状态卸载到 CPU，下次生成或评测前同步并唤醒 rollout。评测结束后也释放 rollout 权重和 KV，保留 CUDA 上下文。

新单卡运行使用 FSDP2，更新期间关闭 `offload_policy`，阶段交接仍显式卸载参数和优化器。单卡运行名带 `_policy0`，不会覆盖此前的运行。加 `--rollout-memory 0.92` 可单独提高学生 vLLM 的显存预算（默认 `0.80`），以独立运行名测试；教师预算不变。

快测和正式 OPD 的学生训练 rollout 默认最多生成 16384 个新 token，由 `student_sampling.max_response_tokens` 控制。裸学生评测的 `evaluation.max_response_tokens` 默认为 16384。动态 Steer 用 `steering.sv_max_context_len` 设置 SV 提取的总上下文上限，默认 4096，包含 prompt 和回答。教师沿学生完整轨迹评分的上下文由 `teacher_scoring.max_context_tokens` 控制，默认 24576。[配置与评分流程](docs/现在方案.md#31-当前配置)

动态训练直接读 step 0 冻结题集。每步生成 32 题 × 4 条学生回答，并从 `teacher_reference_rollouts` 按题号取 32 条已有教师参考。冻结教师读取两组文本，提取本批 S−T 后沿原学生回答注入评分。[动态 SV 入口](scripts/run_dynamic_sv.sh) · [方向定义](docs/ablation.md#动态-sv)

静态快测直接加载已有 bank，`steering.bank` 为 `null` 时使用默认 bank。静态正式的 `--run` 在该字段为 `null` 时执行或复用 4096 token 上限的 SV 准备流程，单卡模式下师生顺序使用同一张卡。单独调用 `--prepare` 冻结训练计划时需提供已有 bank。[静态快测](configs/opd/static_quick.json) · [静态正式](configs/opd/static_formal.json)

全流程使用从 OpenThoughts3-1.2M 筛选并冻结的 1024 道数学题，供 SV 提取、overlap 和 OPD 共用。`scripts/run_full_pipeline.sh` 开头列出超参数及可选项。`--prepare-data` 在 CPU 准备题集，`--check` 预览，`--run` 依次执行全局 SV 准备、全位置注入的全训练集 overlap 和 OPD，默认 Slerp 0.1。每步 32 题 × 4 条回答，最多 64 步，每 16 步及末步评测裸学生。[全流程入口](scripts/run_full_pipeline.sh)

无 steering 的训练对比共用 `scripts/baselines.sh`。脚本开头的 `BASELINES=(vanilla compassopd)` 决定串行顺序，每个方法从同一初始学生独立训练。默认 `bash scripts/baselines.sh --check` 在 CPU 预览两组。只运行纯 CompassOPD 可用 `METHODS=compassopd GPU_IDS=0,4 bash scripts/baselines.sh --run`。[启动脚本](scripts/baselines.sh) · [方法与配置](docs/ablation.md#无-steering-的训练基线)

per-sample及其机制／参数消融见[提取协议](docs/ablation.md#提取与评分分开)：学生每题先rollout 4条，冻结教师逐条读取后取均值，减去教师参考回答的池化值，每题构建一个S−T方向；四条只用于提取，overlap仍沿用原每题一条固定回答。该协议已实现，437项CPU回归及师生GPU验收通过，16组矩阵已完成。

OPD 默认每步保存一份完整的续训 checkpoint，包含模型、优化器、调度器、随机数和数据加载进度。最新完整状态验证成功后再清理上一份。每 16 步及计划末步长期归档模型权重，供评测和比较。

16组S−T消融已于2026-11-19 04:16完成，结果统一保存在项目`outputs/`，见[汇总分析](outputs/step_6_summary/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/matrix16_n1024_ST_L29_a0.1_53a97cdb70_v1/analysis.md)及[完整CSV](outputs/step_6_summary/ablation/T_Qwen3.5-35B-A3B_S_Qwen3-4B/OpenThoughts3-1.2M/shared/matrix16_n1024_ST_L29_a0.1_53a97cdb70_v1/comparison.csv)。4类bank和4096条提取rollout保留在对应step目录；该汇总目录的`metadata/implementation/`保留完整源码快照与补丁。隔离工作树已删除，训练使用的主目录源码保持不变。

原全流程的1024题overlap已完成。旧OPD在2次更新后因生成字节的UTF-8对齐错误退出；修复通过429项CPU回归及包检查，2026-11-19已在tmux ste中以新身份`opd_n1024_project_outputs_utf8_v2`从初始学生重跑。训练仍使用GPU2／3、原SV和相同超参数，输出位于项目`outputs/step_4_train/`；启动及验证凭据保存在audit/opd_utf8_restart_20261119。

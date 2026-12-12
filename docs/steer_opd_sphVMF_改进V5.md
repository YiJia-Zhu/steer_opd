# SphVMF 改进方案 V5：动态 1D-LDA 门控与精确 $\theta$ 基准角旋转（`spherical_vmf_lda_axis`）

> **更新日期**：2026-12-12（2026-12-13 补充 V5 2-Step 快测实测与全文 SV 提取路线结论）  
> **核心改动**：新增独立算子 **`spherical_vmf_lda_axis`**（保留全部历史算子不变以保障既有实验可复现），在不改变“沿跨家族 SV 差轴 $v$ 做保范数 SLERP 旋转”这一核心机制的前提下，**同步修复原版 `spherical_vmf_axis` 的两处耦合缺陷**：
> 1. **去掉硬编码 `kappa = 30.0`**：每步利用已捕获的批内配对正样本 $(S^+, T^+)$ 逐 token 单位隐状态，以**等题权双侧 1D-LDA** 动态估计集中度 $\kappa_{\text{LDA}}$（零额外模型前向、CPU 毫秒级开销）；
> 2. **修正 SLERP 转角基准角**：将原版以近正交夹角 $\phi = \angle(u_h, v) \approx 92^\circ$ 为基准的转角 $\delta = \alpha w \phi$，修正为沿同一 SV 差轴 $v$ 的**精确原型间距基准角** $\delta = \alpha w \theta$（$\theta = \angle(u_t, u_s)$）。

![原版 sphVMF 的训练流程、教师 L35 球面旋转和固定 κ 门控曲线](figures/sphvmf_pipeline.png)

**图 1　原版 sphVMF 的训练流程。** 左图第 4 步是干预位置。中图蓝色箭头表示旋转目标，右图按原版 $\kappa=30$、$\delta=\alpha w\phi$ 计算。V5 改变门控和转角的计算方式，第七节的候选方案进一步改变蓝色箭头所指的方向。[高清图](figures/sphvmf_pipeline.png) · [矢量图](figures/sphvmf_pipeline.pdf)

---

## 一、问题定位：原版 `sphVMF` 的“两个偏差负负得正”

图 1 底部的 `proto` 指本项目中直接朝学生原型 $u_s$ 旋转的对照。[Spherical Steering 第 3.1 节](https://arxiv.org/abs/2602.08169) 用正负样本的均值差构造方向。这里的[原版正式方案](../configs/opd/dapo_spherical_vmf_axis_step24_lr1e6_l35_a020_pref512_full_maskrep.json) `spherical_vmf_axis` 用师生正答的单位原型之差构造方向 $v = \text{Normalize}(u_s - u_t)$。

但离线几何复核（[sphvmf_theta/analysis.md](../outputs/step_6_summary/dapo_v1/sphvmf_theta/analysis.md)）与真实缓存隐藏态上的 1D-LDA 离线测算揭示了原版中**两处相互掩盖的耦合缺陷**：

1. **缺陷 1（基准角错配）**：因为 $v \perp (u_s + u_t)$，开启门控的 token 与 $v$ 的真实夹角中位数高达 **$\phi \approx 92.3^\circ$**（仅越过等距面 $x = \phi - 90^\circ \approx 2.3^\circ$），而师生原型真实间距 $\theta$ 只有 **`17.2°`（Step 1）$\to$ `9.4°`（Step 24）**。原版直接调用 `slerp(h, v, alpha * w)`，实际转角为 $\delta = \alpha w \phi$，相当于拿 `~92°` 当距离尺子去度量 `~17°` 的原型间距（**偷偷放大了约 `5.4×`**），导致前 17 步（$\theta > 12.18^\circ$）开启位置 **100% 跨过等距面**。
2. **缺陷 2（硬编码 `kappa = 30.0` 严重偏小且耦合层尺度）**：在 `Qwen3.5-35B-A3B L35` 真实缓存隐藏态上直接计算一维余弦差 $m = u_h \cdot (u_t - u_s)$ 的精确 1D-LDA 斜率：
   - **Step 1（早期代理，$\theta = 17.24^\circ, D = 0.2998$）**：学生逐 token $\operatorname{std}(z) = 0.0702$，教师 `probe64` 逐 token $\operatorname{std}(z) = 0.0390$，实测精确双侧 $\kappa_{\text{LDA}} = \mathbf{172.0}$（仅学生侧方差估 $1/\sigma_{z,S}^2 = 203.1$）；
   - **Step 24（4 批留出集，$\theta \in [8.58^\circ, 9.90^\circ]$）**：学生逐 token $\operatorname{std}(z) \in [0.0701, 0.0832]$，单侧 $1/\sigma_{z,S}^2 \in [\mathbf{144.7}, \mathbf{203.8}]$。
   - 硬编码的 `kappa = 30.0` 比真实统计标定值**小了 `5~6×`**，把真实门控 $w$ 压扁至中位数 `0.075~0.180`。

### 为什么必须“两处同时修”，不能只修其一？

在真实缓存隐藏态上的对比计算一目了然：

| 配置组合 | Step 1 门控 $w$（中位 / 最大） | Step 1 转角 $\delta$（均值或中位 / 最大） | Step 24 转角 $\delta$（均值或中位） | 结论 |
|---|---:|---:|---:|---|
| 原版：`κ = 30` + $\phi \approx 92^\circ$ 基准（$\alpha=0.2$） | `0.180 / 0.609` | 均 `3.75°` / 最大 `12.07°` | 均 `1.57°–2.53°` | 两个 ~5.5× 偏差巧合抵消；前期 100% 跨面 |
| 只修基准角：`κ = 30` + $\theta$ 基准（`theta_probe`, $\alpha=0.2$） | `0.180 / 0.609` | 均 `0.69°` / 最大 `2.10°` | 均 `0.19°` | 退化成近乎无操作（等价于固定 `α=0.02`） |
| 只修 `κ`：`κ = κ_LDA (~172)` + $\phi \approx 92^\circ$ 基准（$\alpha=0.2$） | `0.780 / 0.999` | 均 `12.66°` / 最大 `19.80°` | 均 `8.05°–9.64°` | **严重过转**：转角达到甚至超过当批原型夹角 $\theta$ |
| **V5 同步修复：`κ = κ_LDA` + $\theta$ 基准（$\alpha=0.2$）** | **`0.780 / 0.999`** | **中位 `2.69°` / 最大 `3.45°`** | **中位 `0.80°–1.07°`** | **量纲自洽、零魔数 `30`、严格 $\delta \le \alpha\theta$** |
| **V5 同步修复：`κ = κ_LDA` + $\theta$ 基准（$\alpha=0.5$）** | **`0.780 / 0.999`** | **中位 `6.72°` / 最大 `8.62°`** | **中位 `2.0°–2.7°`** | 上界恰为 $\theta/2$，数学上保证永不越过学生原型 |

---

## 二、历史最佳对照与缺陷版 `sphVMF` 实测结果总表

> **统一评测口径**：全部结果均由独立评测 [eval_quick_suite.py](../scripts/eval_quick_suite.py) 在 **100% 裸学生（`Qwen3-4B`, 关闭 thinking, `T=0.7, top_p=0.8, top_k=20, presence_penalty=0.0, max_tokens=16384, seed=42`）** 上测得。`MATH-500` 为 `500 × 1`，`AIME2025 avg@4` 为 `30 × 4 = 120` 条轨迹，`s/l/r` 分别表示 `normal_stops / length_stops / repetition_stops`。不同训练集（纯 `DAPO` vs `OpenThoughts3-1.2M`）与不同步数分表列出，不跨口径直比。

### 1. 纯 `DAPO` 正式 24-Step（`lr = 1e-6`, `mask_rep = true`, 768 题）全量对比

| 方案定位 | 模型 / 配置 | `MATH-500` (`s/l/r`) | `AIME2025 avg@4` (`s/l/r`) | 双基准均值 | 核心现象与结论 |
|---|---|---:|---:|---:|---|
| 初始起点 | `Step 0 初始学生 (Qwen3-4B)` ([summary](../outputs/step_5_eval/math500_suite/student_step0/summary.json)) | `416/500 (83.20%)` (`490/4/6`) | `18/120 (15.00%)` (`115/5/0`) | `49.10%` | 蒸馏前基线 |
| **正式基线** | **`DAPO Vanilla (Step 24)`** ([summary](../outputs/step_5_eval/math500_suite/dapo_formal_vanilla_lr1e6_step24/summary.json)) | `433/500 (86.60%)` (`462/19/19`) | **`36/120 (30.00%)`** (`69/30/21`) | **`58.30%`** | AIME `16→24` 步从 `27→36`，至少命中两次 `11/30` 题 |
| **缺陷版 `sphVMF`** | **`sphVMF L35 Full (k=30, φ≈92°, Step 24)`** ([summary](../outputs/step_5_eval/math500_suite/dapo_formal_spherical_vmf_axis_a020_lr1e6_step24/summary.json)) | **`442/500 (88.40%)`** (`468/20/12`) | `28/120 (23.33%)` (`62/38/20`) | `55.87%` | **MATH 并列最高（`+9` 题、复读 `19→12`）**；AIME 停在 `Step 16` 水平（`21→28→28`），至少命中两次 `6/30` 题；单 seed 43 占净差 7 条（bootstrap 95% 区间 `[-14.17, +0.83]`） |
| 历史对照-1 | `DeficitSlerp α=0.05 (无门控单 v_open, Step 24)` ([summary](../outputs/step_5_eval/math500_suite/dapo_formal_deficitslerp_a005_lr1e6_step24/summary.json)) | **`442/500 (88.40%)`** (`469/15/16`) | `30/120 (25.00%)` (`67/33/20`) | `56.70%` | MATH 并列最高（均长最短 `1,571`），AIME 仍 `-6` 条 |
| 历史对照-2 | `Gate-Free DualSV (Def0.10 + v_term 0.08, Step 24)` ([summary](../outputs/step_5_eval/math500_suite/dapo_formal_gf_dualsv_lr1e6_step24/summary.json)) | `436/500 (87.20%)` (`471/17/12`) | `31/120 (25.83%)` (`70/25/25`) | `56.52%` | 5 种 Steering 正式版里 AIME 最高，但仍低于 Vanilla `-5` 条 |
| 历史对照-3 | `V4-1b (Probe64 Pref512 + Low-H_S q=0.80, Step 24)` ([summary](../outputs/step_5_eval/math500_suite/dapo_formal_v4_1b_lr1e6_step24/summary.json)) | `435/500 (87.00%)` (`466/16/18`) | `26/120 (21.67%)` (`61/33/26`) | `54.33%` | 长训下落后 `DeficitSlerp` 与 `sphVMF` |
| 历史对照-4 | `Naive in-batch Slerp 0.10 (仅前 512 注入, Step 24)` ([summary](../outputs/step_5_eval/math500_suite/dapo_formal_naive_inbatch_pref512_apply512_lr1e6_step24/summary.json)) | `441/500 (88.20%)` (`459/21/20`) | `23/120 (19.17%)` (`57/36/27`) | `53.68%` | MATH `+8`，但 AIME 掉幅最大（`-13` 条） |

- **缺陷版 `sphVMF` 正式 24 步 AIME 过程曲线（分步独立评测）**：
  - `Step 8`：`21/120 (17.50%, 正常 99)` vs `Vanilla 26/120 (21.67%, 正常 96)`（[step8](../outputs/step_5_eval/math500_suite/dapo_formal_spherical_vmf_axis_a020_lr1e6_step8_aime/summary.json)）
  - `Step 16`：**`28/120 (23.33%, 正常 98)`** vs `Vanilla 27/120 (22.50%, 正常 96)`（[step16](../outputs/step_5_eval/math500_suite/dapo_formal_spherical_vmf_axis_a020_lr1e6_step16_aime/summary.json)）
  - `Step 24`：`28/120 (23.33%, 正常 62)` vs `Vanilla 36/120 (30.00%, 正常 69)`（[step24](../outputs/step_5_eval/math500_suite/dapo_formal_spherical_vmf_axis_a020_lr1e6_step24/summary.json)）
  - 同期训练日志 [reachability.csv](../outputs/step_6_summary/dapo_v1/sphvmf_step24/reachability.csv) 中，`sphVMF` 与 `Vanilla` 的全序列 `overlap/question_value` 几乎重合（末步 `0.6537` vs `0.6522`）。

### 2. 纯 `DAPO` 2-Step 快测（`lr = 1e-5`, `mask_rep = true`）——缺陷版 `sphVMF` 全套消融与同期最佳对照

| 分组 | 模型 / 配置 | `MATH-500` (`s/l/r`) | `AIME2025 avg@4` (`s/l/r`) | 双基准均值 | 核心结论 |
|---|---|---:|---:|---:|---|
| 基线 | `DAPO Vanilla (2-step)` ([summary](../outputs/step_5_eval/math500_suite/dapo_vanilla_step2_lr1e5_maskrep/summary.json)) | `438/500 (87.60%)` (`467/22/11`) | `34/120 (28.33%)` (`70/34/16`) | `57.97%` | 纯 DAPO 2-step 标尺 |
| **🏆 DAPO 2-step 最高** | **`V4-1b (Probe64 Pref512 + Low-H_S q=0.80, α=0.05)`** ([summary](../outputs/step_5_eval/math500_suite/dapo_v4_1b_step2_lr1e5_maskrep/summary.json)) | **`444/500 (88.80%)`** (`470/16/14`) | **`39/120 (32.50%)`** (`70/29/21`) | **`60.65%`** | 纯 DAPO 快测双指标最高（`+1.20% / +4.17%`） |
| **🥈 缺陷版 `sphVMF` 主配置** | **`sphVMF L35 Full (in-batch S+/T+ Pref512, α=0.20, k=30)`** ([summary](../outputs/step_5_eval/math500_suite/dapo_quick_sphvmf_axis_l35_a020_full_step2/summary.json)) | **`443/500 (88.60%)`** (`472/14/14`) | **`38/120 (31.67%)`** (`74/31/15`) | **`60.13%`** | **免探针快测双优冠军（`+1.00% / +3.33%`）**，AIME 正常收尾 `74/120`、复读仅 `15` |
| 同期强对照 | `DirectAdd (L35 Pref512, c=0.25)` ([summary](../outputs/step_5_eval/math500_suite/dapo_quick_directadd_l35_c025_pref512_step2/summary.json)) | **`443/500 (88.60%)`** (`465/25/10`) | `36/120 (30.00%)` (`65/29/26`) | `59.30%` | MATH 持平 `sphVMF`，但 AIME 正常收尾少 9 条、复读 `26` |
| 同期强对照 | `Gate-Free DualSV (Def0.10 + v_term 0.08)` ([summary](../outputs/step_5_eval/math500_suite/dapo_gf_dualsv_def010_term008_step2_maskrep/summary.json)) | `437/500 (87.40%)` (`468/14/18`) | **`38/120 (31.67%)`** (`65/38/17`) | `59.53%` | 无门控 AIME 追平 `sphVMF`，MATH 略逊 |
| 兄弟算子对照 | `Spherical Contraction (L35 FullPool, 自适应 β)` ([summary](../outputs/step_5_eval/math500_suite/dapo_quick_spherical_contraction_l35_full_step2/summary.json)) | `439/500 (87.80%)` (`472/15/13`) | `35/120 (29.17%)` (`68/28/24`) | `58.48%` | 不跨面单侧收缩，2-step 略高于 Vanilla 但弱于 `sphVMF` |
| 同期对照 | `DeficitSlerp α=0.05 (无门控)` ([summary](../outputs/step_5_eval/math500_suite/dapo_deficitslerp_a005_step2_maskrep/summary.json)) | `441/500 (88.20%)` (`469/15/16`) | `35/120 (29.17%)` (`69/27/24`) | `58.68%` | 单步力度偏弱 |
| 同期对照 | `V5-8 DeficitSlerp α=0.075 (4-step Cosine 6.8e-6)` ([summary](../outputs/step_5_eval/math500_suite/dapo_v5_8_scale4_cos68e7_deficitslerp0075_maskrep_step4/summary.json)) | `436/500 (87.20%)` (`471/21/8`) | `36/120 (30.00%)` (`66/32/22`) | `58.60%` | 4 步扩训下复读极低（MATH 仅 `8`），但双均值不如 2-step `sphVMF` |
| `sphVMF` 消融-1 | `sphVMF L35 Cold128 (前 128 池化)` ([summary](../outputs/step_5_eval/math500_suite/dapo_quick_sphvmf_axis_l35_a020_cold128_step2/summary.json)) | `441/500 (88.20%)` (`474/17/9`) | `32/120 (26.67%)` (`60/36/24`) | `57.43%` | MATH 正常收尾最高 `474`，但前 128 覆盖不足导致 AIME 掉 `-6` 条 |
| `sphVMF` 消融-2 | `sphVMF L35 FullPool (全文池化)` ([summary](../outputs/step_5_eval/math500_suite/dapo_quick_sphvmf_axis_l35_a020_fullpool_step2/summary.json)) | `437/500 (87.40%)` (`463/22/15`) | `33/120 (27.50%)` (`69/23/28`) | `57.45%` | 全文粗暴平均混入长度/阶段偏置，双跌（`-6 / -5`） |
| `sphVMF` 消融-3 | `sphVMF L27 Full (换中层 L27)` ([summary](../outputs/step_5_eval/math500_suite/dapo_quick_sphvmf_axis_l27_a020_full_step2/summary.json)) | `434/500 (86.80%)` (`467/19/14`) | `29/120 (24.17%)` (`71/38/11`) | `55.48%` | 证伪中层 `L27` 注入，确立 `L35` 优势 |
| `sphVMF` 消融-4 | `sphVMF L35 S+ Only (仅对 S+ 轨迹施加)` ([summary](../outputs/step_5_eval/math500_suite/dapo_quick_sphvmf_axis_l35_a020_spos_only_step2/summary.json)) | `433/500 (86.60%)` (`471/19/10`) | `28/120 (23.33%)` (`64/33/23`) | `54.97%` | 仅对学生正样本注入严重掉点，证伪单侧施加 |

### 3. `OpenThoughts3-1.2M`（OT3）历史全场最高纪录参照（不同训练集，仅供跨集参照）

| 方案定位 | 模型 / 配置（OT3 训练集） | `MATH-500` (`s/l/r`) | `AIME2025 avg@4` (`s/l/r`) | 双基准均值 | 备注 |
|---|---|---:|---:|---:|---|
| 远端长训基线 | `32-step 16K Vanilla (带 EOS, lr=1e-6)` ([summary](../outputs/step_5_eval/math500_suite/remote_vanilla_eos_16k_step32/summary.json)) | `426/500 (85.20%)` (`425/21/54`) | `33/120 (27.50%)` (`36/30/54`) | `56.35%` | 两基准各爆发 `54` 条伪反思复读 |
| 2-step 基线 | `2-step 16K Vanilla (lr=1e-5, α=0)` ([summary](../outputs/step_5_eval/math500_suite/vanilla_16k_step2/summary.json)) | `445/500 (89.00%)` (`452/30/18`) | `41/120 (34.17%)` (`54/45/21`) | `61.58%` | OT3 2-step 无引导基线 |
| **🏆 历史最高 MATH** | **`V4-1b (2-step, L35 Pref512 + Low-H_S, lr=1e-5)`** ([summary](../outputs/step_5_eval/math500_suite/v4_1b_lowent80_l35_slerp005_step2/summary.json)) | **`453/500 (90.60%)`** (`454/31/15`) | `43/120 (35.83%)` (`55/46/19`) | `63.22%` | 全项目 `MATH-500` 最高纪录（超 2 步 Vanilla `+8` 题、超 32 步 `+27` 题） |
| **🚀 历史最高 AIME / 均分** | **`V4-1b (4-step, L35 Pref512 + Low-H_S, lr=5e-6)`** ([summary](../outputs/step_5_eval/math500_suite/v4_1b_scale6_lr5e6_step4/summary.json)) | `445/500 (89.00%)` (`456/26/18`) | **`48/120 (40.00%)`** (`56/45/19`) | **`64.50%`** | 全项目 `AIME2025`（`pass@4=18/30`）与双基准均值最高纪录 |

---

## 三、V5 方案数学定义（`spherical_vmf_lda_axis`）

### 1. 在线原型对与单位对比差轴 SV（保持不变）
每步从当前训练批 32 题中筛出师生均正常收尾且答对的配对正样本 $(S^+, T^+)$，由冻结教师在 `L35` 捕获回答体前 `512` token 隐藏态，每题内先对多条 $S^+$ 求均值、再跨题等权平均得到 $(\mu_T, \mu_S)$：
$$u_t = \frac{\mu_T}{\|\mu_T\|}, \qquad u_s = \frac{\mu_S}{\|\mu_S\|}, \qquad v = \frac{u_s - u_t}{\|u_s - u_t\|}$$
用半角公式计算精确原型夹角（小角度下数值良态）：
$$\theta = 2 \operatorname{atan2}\!\big(\|u_s - u_t\|,\; \|u_s + u_t\|\big)$$

### 2. 动态 1D-LDA 集中度 $\kappa_{\text{LDA}}$（替代 `kappa = 30.0`）
- **为何不用全维球面 vMF MLE** $\hat{\kappa}_{\text{MLE}} \approx \frac{\bar{R}(d - \bar{R}^2)}{1 - \bar{R}^2}$？  
  在 $d \ge 4096$ 维的 LLM 隐空间中，特征集中在窄锥内（$\bar{R} \approx 0.7 \sim 0.95$），全维 MLE 会算出 $\hat{\kappa} \sim O(d) \approx 5{,}000 \sim 20{,}000$，代入 `sigmoid(kappa * m)` 会瞬间饱和为 0/1 硬阶跃。
- **V5 一维等题权双侧 LDA 估计**：  
  既然门控只依赖一维余弦边际 $m(u) = u \cdot (u_t - u_s)$，直接将本步捕获到的所有配对正样本逐 token 单位向量 $u \in \mathbb{S}^{d-1}$ 投影为标量 $m$。为保证每道可用题权重严格相等（与原型计算口径一致），先对每道题 $q$ 分别计算教师参考 $T_q^+$ 与学生多条正答 $S_q^+$（题内 rollout 等权平均）的一阶矩与二阶矩，再跨题平均求混合分布的均值与方差：
  $$\bar{m}_T = \frac{1}{Q}\sum_{q=1}^{Q}\bar{m}_{T,q}, \qquad \sigma_T^2 = \max\!\left(0,\; \frac{1}{Q}\sum_{q=1}^{Q}\overline{m^2}_{T,q} - \bar{m}_T^2\right)$$
  $$\bar{m}_S = \frac{1}{Q}\sum_{q=1}^{Q}\bar{m}_{S,q}, \qquad \sigma_S^2 = \max\!\left(0,\; \frac{1}{Q}\sum_{q=1}^{Q}\overline{m^2}_{S,q} - \bar{m}_S^2\right)$$
  $$\sigma_{\text{pool}}^2 = \frac{1}{2}(\sigma_T^2 + \sigma_S^2), \qquad \Delta\mu_m = \bar{m}_T - \bar{m}_S, \qquad \kappa_{\text{LDA}} = \frac{\Delta\mu_m}{\sigma_{\text{pool}}^2}$$
  在一维等方差高斯判别模型下，$\kappa_{\text{LDA}}$ 正是贝叶斯后验对数几率 $\log \frac{P(T\mid m)}{P(S\mid m)}$ 的精确斜率，**彻底消除人工魔数 `30.0`**。退化情况（$\Delta\mu_m \le 10^{-8}$ 或 $\sigma_{\text{pool}}^2 \le 10^{-12}$）返回 `0.0` 安全跳过注入。

### 3. 逐 Token vMF 门控与精确 $\theta$ 基准角 SLERP 旋转
打分时在教师 `L35` 对每个 token 隐状态 $h$ 计算：
$$u_h = \frac{h}{\|h\|}, \qquad m = u_h \cdot (u_t - u_s)$$
$$p_T = \sigma(\kappa_{\text{LDA}}\, m), \qquad w = \max(0,\; 2p_T - 1) = \max\!\big(0,\; \tanh(\tfrac{1}{2}\kappa_{\text{LDA}}\, m)\big) \in [0, 1]$$
$$\phi = \arccos\!\big(\operatorname{clamp}(u_h \cdot v,\; -1,\; 1)\big), \qquad \text{fraction} = \operatorname{clamp}\!\left(\frac{\alpha \cdot w \cdot \theta}{\max(\phi, \varepsilon)},\; 0,\; 1\right)$$
$$h' = \operatorname{SLERP}(h,\; v,\; \text{fraction})$$

**关键不变量**：
1. **方向不变**：依然严格沿 SV 对比差轴 $v = \text{Normalize}(u_s - u_t)$ 旋转；
2. **严格保范数**：$\|h'\| = \|h\|$；
3. **单侧死区不变**：$m \le 0$（学生侧）严格 $w = 0$，原样透传；
4. **精确角度上界与自然退火**：开启位置实际转角精确等于 $\delta = \alpha \cdot w \cdot \theta \le \alpha\theta$。随着训练推进学生向教师靠拢、原型夹角 $\theta$ 缩小，转角自然按 $\theta$ 退火，而门控 $w$ 不再因固定 `κ=30` 被动萎缩。

### 4. 计算与存储开销
- **额外前向**：**0 次**（复用 `capture_answer_means` 已抓出的逐 token 隐藏态 `states`）。
- **额外耗时**：每批约 `3.2 万` 个 token 向量与 $(u_t - u_s)$ 做一次点积，CPU 耗时约 **5–20 ms**，相对单步分钟级训练耗时占比 `< 0.01%`。
- **缓存复用**：教师参考答案的逐 token 单位向量（`bfloat16`, `≤512 × H`，约 `4 MB / 题`）缓存在 CPU 内存 `inbatch_teacher_unit_cache` 中，跨 epoch 零重复抓教师。

---

## 四、代码实现与零 Schema 改动协议

所有改动均作为独立新增算子 `spherical_vmf_lda_axis` 接入，**完全不修改既有 `spherical_vmf_axis` 等历史算子**：

| 文件 | 改动内容 |
|---|---|
| [src/steer_opd/operators.py](../src/steer_opd/operators.py) | 注册 `"spherical_vmf_lda_axis"` 到 `_SLERP_OPERATORS`；实现纯张量算子 `spherical_vmf_lda_axis(hidden, mu_t, mu_s, alpha, kappa)` |
| [src/steer_opd/easysteer_plugin.py](../src/steer_opd/easysteer_plugin.py) | 注册插件算法 `SPHERICAL_VMF_LDA_AXIS_ALGORITHM = "steer_opd_spherical_vmf_lda_axis"`；沿用 EasySteer 原生 `ConceptPair(h1, h2)`（`normalize=False`），从 `||h1||` 无损还原动态 `kappa`，`h1 / ||h1||` 还原 `u_t`，`h2` 为 `u_s`，**零 EasySteer 协议改动** |
| [src/steer_opd/easysteer_static.py](../src/steer_opd/easysteer_static.py) | 将 `"spherical_vmf_lda_axis"` 接入 `_CONCEPT_PAIR_ALGOS` 与 `engine_options()` 算法白名单 |
| [runtime/training/dynamic_sv.py](../runtime/training/dynamic_sv.py) | 扩展 `capture_answer_means(..., return_token_units=False, teacher_unit_cache=None)`；新增 `lda_kappa_from_units(...)`；在 `direction_from_batch` 中打包 `{layer: (ut * kappa, us)}` 并向 `sv_summary` 记录 `lda_kappa`、`lda_delta_m`、`lda_std_m_student`、`lda_std_m_teacher`、`lda_d_prime`；保留 `prev_direction` 回退时的 `kappa` 透传 |
| [runtime/training/dynamic_sv.patch](../runtime/training/dynamic_sv.patch) | 同步更新 `scorer_service.py`（当 `operator == 'spherical_vmf_lda_axis'` 时开启 `return_token_units=True` 与 `inbatch_teacher_unit_cache`，传入 `paired_units`）及 `verl_entry.py` 的 `--operator` 白名单；已验证 `prepare_training_runtime.py --dynamic-sv` 在 `--fuzz=0` 下通过 |
| [tests/test_spherical_vmf_lda.py](../tests/test_spherical_vmf_lda.py) | 新增独立单元测试：覆盖精确 $\alpha w \theta$ 转角与保范数、死区精确 no-op、退化与 `bfloat16` 3D 形状、不等 rollout 数的等题权 1D-LDA 闭式校验、`(kappa * u_t, u_s)` 打包与空批回退、以及漏传 `paired_units` 显式报错 |

---

## 五、理论边界与尚未解决的残余瓶颈（V5.1 路线）

结合 *Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation*（Jing et al., arXiv:2612.11322）与仓库现有诊断，必须清醒区分 **V5 已解决的问题** 与 **V5 尚未解决的结构瓶颈**：

1. **V5 已解决**：
   - 彻底消除 `kappa = 30.0` 硬编码超参；
   - 彻底解决 SLERP 借用 $\phi \approx 92^\circ$ 作为转角基准导致的尺度放大与前期 100% 跨面问题；
   - 让 $\alpha$ 具有清晰的几何含义（最大转角上界为 $\alpha\theta$，取 $\alpha \le 0.5$ 保证不越过学生原型）。
2. **V5 尚未解决（留待 V5.1 单变量攻关）**：
   - **长链后段门控盲区**：只要原型仍只从前 `512` token 池化提取，第 24 步在 `513–2048`（`2.4%`）与 `2049+`（`0.13%`）位置大多仍落在 $m \le 0$ 死区，调大或动态计算 $\kappa$ **不会改变 $m$ 的正负号**，因此无法打开后段死区。
   - **V5.1 明确后续方向（呼应 arXiv:2612.11322 的 Domain Routing > Unrouted Mixture）**：不在 `Prefix-512` 与粗暴 `fullpool` 之间二选一，而是按等深度位置分段路由多组局部原型与各自的 $\kappa_{\text{LDA}}^{(k)}$（例如 `1–512` / `513–2048` / `2049+`），并同步按位置段拆解训练期 `overlap` 与片段 reverse-KL（检验是否真正改善了统计流形可达性）。

---

## 六、验证步骤与 2-Step 快测实测（2026-12-13 更新）

### 1. V5 2-Step 快测实测结果（`dapo_tpass_n12384`, `lr = 1e-5`, `mask_rep = true`, `α = 0.35`）

在 `dapo_tpass_n12384_all_train_v1` 池上完成两组严格单变量 2-step 快测（同前 64 道题、同 `α = 0.35`、同 `L35` 全文施加，唯一变量为 `prefix_tokens = 512` vs `null` 全文提取），并由独立评测 [eval_quick_suite.py](../scripts/eval_quick_suite.py) 在 100% 裸学生（`Qwen3-4B`, `presence_penalty = 0.0`）上全量测得：

| 方法 | 训练池 | SV 提取 | `MATH-500` (`s/l/r`) | `AIME2025 avg@4` (`s/l/r`) | AIME 均长 | 双基准均值 |
|---|---|---|---:|---:|---:|---:|
| Vanilla OPD (Step 2) | `dapo_n14336` | 无 | `438/500 (87.60%)` (`467/22/11`) | `34/120 (28.33%)` (`70/34/16`) | `8,086` | `57.97%` |
| 原版 sphVMF (`k=30, α=0.20`) | `dapo_n14336` | 前 512 | **`443/500 (88.60%)`** (`472/14/14`) | `38/120 (31.67%)` (`74/31/15`) | `8,316` | `60.13%` |
| 原版 sphVMF FullPool (`k=30, α=0.20`) | `dapo_n14336` | 全文 | `437/500 (87.40%)` (`463/22/15`) | `33/120 (27.50%)` (`69/23/28`) | `7,924` | `57.45%` |
| V5 `sphVMF-LDA` Pref512 (`α=0.35`) ([配置](../configs/opd/dapo_tpass_quick_sphvmf_lda_axis_l35_a035_full.json) · [分析](../outputs/step_6_summary/dapo_v1/sphvmf_v5_tpass_a035_step2/analysis.md)) | `dapo_tpass` | 前 512 | `441/500 (88.20%)` (`473/12/15`) | `34/120 (28.33%)` (`64/37/19`) | `8,909` | `58.27%` |
| **V5 `sphVMF-LDA` FullPool (`α=0.35`)** ([配置](../configs/opd/dapo_tpass_quick_sphvmf_lda_axis_l35_a035_fullpool.json) · [分析](../outputs/step_6_summary/dapo_v1/sphvmf_v5_tpass_a035_fullpool_step2/analysis.md)) | **`dapo_tpass`** | **全文** | `438/500 (87.60%)` (`469/14/17`) | **`40/120 (33.33%)`** (`71/25/24`) | **`7,731`** | **`60.47%`** |

> 注：`dapo_tpass_n12384` 与既有 `dapo_n14336` 在前 2 步 64 题中重叠 **54/64** 题（替换 10 题）；`V5 Pref512` 与 `V5 FullPool` 共享完全一致的前 64 题，为严格单变量对照。

#### 在线 1D-LDA 与 Step 2 训练动力学对照

| 方案（Step 1 → Step 2） | 配对题 | 原型夹角 $\theta$ | $\kappa_{\text{LDA}}$ | $d'$ | Step 2 有效 token | Step 2 `overlap/q` | Step 2 `rollout/H16` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原版 sphVMF FullPool (`k=30, φ≈92°`) | `21 → 20` | `17.328° → 15.931°` | 固定 `30` | — | `497,353`（膨胀） | `0.6394` | `0.1890`（塌缩） |
| V5 Pref512 (`α=0.35, tpass`) | `27 → 25` | `17.327° → 14.384°` | `171.47 → 169.50` | `2.919 → 2.419` | `388,155` | `0.6576` | `0.1996` |
| **V5 FullPool (`α=0.35, tpass`)** | **`27 → 25`** | **`17.388° → 15.581°`** | **`218.72 → 237.30`** | **`3.364 → 3.157`** | **`362,840`**（最克制） | **`0.6593`**（最高） | **`0.2211`**（稳健） |

#### 核心发现与路线选择（主线转向全文 SV 提取）

1. **V5 彻底扭转了全文 SV 提取的失灵**：在原版（硬编码 `k=30` + `φ≈92°` 基准）中，全文提取导致 Step 2 长度膨胀至 `497k` tokens、熵塌缩（`0.1890`）、AIME 暴跌至 `33/120`；而在 V5 动态 $\kappa_{\text{LDA}}$（实测 `219–237`，可分性 $d' = 3.16\text{–}3.36$ 明显高于前 512）与精确 $\theta$ 基准角标定下，**全文提取反而刷新纯 DAPO 2-step AIME 历史最高纪录 `40/120 (33.33%)`**（超越带 Probe64 的 V4-1b `39/120` 与原版 sphVMF `38/120`），双基准均值升至 **`60.47%`**。
2. **严格单变量（V5 FullPool vs V5 Pref512）**：AIME2025 净涨 **`+5.00 pp`**（`11` 错转对 / `5` 对转错，bootstrap 95% CI `[-1.67, +12.50]`），4 个 seed 全线领先（`11/9/9/11` vs `9/8/8/9`，`pass@4 = 15/30`、`4/4 全中 = 6/30` 均为五组最高），AIME 平均长度从 `8,909` 大幅压缩至 `7,731` tokens、`length_stops` 从 `37` 降至 `25`。
3. **主路线倾向**：**后续主线优先采用「V5 `spherical_vmf_lda_axis` + 全文 SV 提取（`prefix_tokens = null`）」**——一方面去掉 `512` 人工前缀截断超参，整体故事更顺畅且与主流表征引导/Spherical Steering 论文的全回答池化设定保持一致；另一方面天然缓解前 512 池化带来的后段门控盲区与 AIME 拉长问题。
4. **残余风险（留待长训与细调观察）**：V5 FullPool 2-step 下 `MATH-500` 为 `438/500 (87.60%)`（略低于 V5 Pref512 的 `441/500` `-0.60 pp`），且 AIME `repetition_stops = 24`（高于前 512 版 `19` 与原版前 512 `15`），后续 24-step 正式长训及 $\alpha$ 细调（如测试 `α = 0.20`）需重点跟踪 MATH 保持与复读控制。

### 2. 后续验证步骤

1. **离线低成本判别（可选，无需更新学生）**：
   - 在已有 28 题推理分叉与 2×2 风格排版探针上，对比 `raw`、`原版 sphVMF (α=0.2)` 与 **`V5 spherical_vmf_lda_axis`（全文 SV，扫 $\alpha \in \{0.20, 0.35, 0.50\}$）**，检查排版/起句风格分差 $\Delta|G|$ 与数学正误排序零翻转。
2. **24-Step 正式训练对照（`lr = 1e-6`, `mask_rep = true`, `dapo_tpass_n12384`）**：
   - 以 **`V5 spherical_vmf_lda_axis` + 全文 SV 提取** 为主候选（可先按需补测 `α = 0.20` 2-step 或直接上 24-step），与同池 `Vanilla` 做 24 步正式对照并在新 seed 下扩评 AIME（每题至少 16 次采样），同步记录每步 `lda_kappa`、`prototype_angle_deg` 与分位置 `overlap`，重点核查 AIME 增益与复读、MATH 表现。

> **数据集资产整理（2026-12-12 同步完成）**：
> - 放宽 [verl_plan.py](../src/steer_opd/training/verl_plan.py) / [verl_entry.py](../src/steer_opd/training/verl_entry.py) 与全部训练补丁的 `1024` 题数硬限制，支持任意 `batch_size=32` 整数倍题库；
> - 移除冗余前缀子集 `dapo_n1024_all_train_v1` 与 `dapo_n4096_all_train_v1`，保留主训练池 `data/opd/dapo_n14336_all_train_v1`（`[2048, 16384)`）；
> - 从 `[2048, 16384)` 严格筛出教师正常收尾且答对（$T^+$）的 **`12,384` 题（`387 × 32`）**，生成干净训练集 `data/opd/dapo_tpass_n12384_all_train_v1`（见 [dapo_tpass_splits_manifest_v1.json](../data/opd/dapo_tpass_splits_manifest_v1.json)，已验证与 `probe`/`diag` 零重叠）；
> - 旧 OT3 训练集更名为 `data/opd/ot3_n1024_all_train_seed42_v1`，并已批量同步仓库内全部配置、脚本与测试路径。

---

## 七、V5.1 候选改进：保留 V5 门控，只改变旋转目标

**如果学生已经在朝教师靠近，能否保留这部分教学信号，只让教师在其余方向上向学生靠近？** [三原型实验](motivation.md)中，48 道题的师生正答差异都大于学生正误差异。前 512 个 token 的逐题夹角中位数分别为 21.13° 和 7.37°。这个差距值得拆开看，其中可能同时包含表达习惯和有用的数学知识。

![V5.1 训练流程与球面旋转。蓝色的 V5 和绿色的 V5.1 从同一个位置出发，在相同的门控下向不同方向旋转。](figures/sphvmf_projection.png)

**图 2　同一个 token，换一个旋转方向。** 先看中图的灰箭头。假设学生从初始到现在，正答原型向左移动。V5 的蓝箭头朝右上方，其中向右的分量恰好与学生过去的移动方向相反。V5.1 去掉这部分，只保留向上的分量，得到绿箭头。

右下角放大了真正走过的一小段。取 $\alpha=0.2$、门控权重 $w=0.5$、师生原型夹角 $\theta\approx14^\circ$，两版都转约 **1.4°**，落点却不同。这里的 token 和 $w$ 是示例。两个**目标方向**之间约 **50.0°** 的夹角由[第 17 步的原型记录](../outputs/step_6_summary/dapo_v1/sphvmf_projection/train17_geometry.json)计算得到。[高清图](figures/sphvmf_projection.png) · [矢量图](figures/sphvmf_projection.pdf) · [绘图脚本](../scripts/analysis/sphvmf_projection_figure.py)

### 1. 用学生的历史位移分解师生差异

沿用 [Spherical Steering 第 3 节](https://arxiv.org/abs/2602.08169) 的保范数旋转和置信度门控。用冻结教师 L35 读取回答的前 512 个 token，在固定题集中选出初始学生和当前学生都答对的题，按题等权得到两个单位原型 $\bar s_0,\bar s_k$。用它们估计历史位移 $p_k$，当前训练批的师生原型 $u_t,u_s$ 仍按第三节计算。

$$
p_k=\bar s_k-\bar s_0,\qquad
g_k=u_t-u_s,\qquad
r_k=g_k-\frac{g_k^\top p_k}{\|p_k\|^2}p_k .
$$

- **是否旋转、转多少**仍由完整差异 $g_k$ 决定。沿用 V5 的 $m=u_h^\top g_k$、$\kappa_{\rm LDA}$、门控 $w$ 和转角预算 $\delta=\alpha w\theta$。
- **朝哪里转**改用 $v_\perp=-r_k/\|r_k\|$。将第三节中的 $\phi$ 重新计算为 $\angle(u_h,v_\perp)$，沿新目标轴做 SLERP，实际转角取 $\min(\delta,\phi)$。没有可靠历史位移时沿用 V5，剩余分量接近零时跳过旋转。

### 2. 为什么单独换方向

[已有投影实验](../scripts/analysis/projection/axes.py)固定 $\kappa=30$，同时用 $r_k$ 计算门控和旋转目标。在 [32 道留出题](../outputs/step_6_summary/dapo_v1/sphvmf_projection/geometry.csv)上，前 512 个位置的按题平均开启率从原版 sphVMF 的 **22.52% 降至 1.12%**。这次对照同时改变了方向和干预覆盖率，难以判断方向本身的效果。

建议从同一学生和优化器状态出发，在同一批轨迹上分别用 V5 和候选方案更新一步。先核对两组门控逐位置一致，再比较独立数学分叉上学生对正确续写与错误续写的对数概率差变化，以及原先答对的分叉有多少回退。第五节的分段原型另做实验。

**验证边界**　$r_k\perp p_k$ 只约束目标轴。历史位移也可能包含变长和复读，能否保留有效纠错信号仍需学生实验验证。

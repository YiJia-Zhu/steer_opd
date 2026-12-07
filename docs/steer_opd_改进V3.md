# Steer-OPD 改进方案 V3：等长前缀干净探针 + 单层 `L35 · Slerp`（安全前沿内动态转向）

本稿为 Steer-OPD 的最终收敛主稿（2026-12-07），完整记录从 V2 离线体检到 V3 理论诊断、多层/前缀消融、工程落地与 **16K 2-step 实训双基准（`MATH-100 + AIME2025 avg@4`）正面反超 `Vanilla`** 的全链路实证。遵循奥卡姆剃刀原则，**零外挂弱参考模型（无需 CompassOPD 的 `0.8B`）、零训练批 Verifier、零多余门控/损失堆砌、零二次学生 vLLM 唤醒**，最终收敛为一套极致简洁、统一、可解释的纯动态 SV 方案：**`128+64` 同批融合干净探针 + `Prefix-512` 等长前缀池化 + EMA（$\beta=0.85$）+ 冻结教师 `L35` 单层保模 `Slerp`（$\alpha \in [0.03, 0.05]$）**。

---

## 一、核心诊断与三次关键发现

### 1.1 为什么旧版 `RA-Margin` 为负 & 为什么必须 16K 统一协议
对 S0-v2 验真 479 条轨迹做逐位置与分桶取证后，定位三项根因：
1. **旧 4K 验真集的“虚假一致”污染（`2610.03185` / `2611.27125`）**：旧 4K 验真集中 **139/377（37%）错题是 4K 截断无 EOS 的低熵半复读长尾**（尾 512 token `stu_logp = -0.0684`、`A_van = -0.0679` 远高于正常答对的 `-0.1725`），导致全量 `RA_all = -0.0515`；仅剔除这批无 EOS 截断样本（337 条 `NORMAL_EOS`），同题 **`RA_sameQ` 立刻翻正为 `+0.0016`**（优于 CompassOPD 的 `-0.0039`）。正式训练与探针筛选因此统一锁定 **16K（`16384`）新增上限**。
2. **Gibbs 边界与跨家族风格冲突定位**：在学生分布采样下 $\mathbb{E}_{p_S}[\log p_T - \log p_S] = -\mathrm{KL}(p_S\|p_T)\le 0$ 恒成立，且跨家族风格冲突高度集中在前段（`First256` 达 `-0.38 ~ -0.42`，且 `RA_all = +0.0457` 为正），到尾段衰减至 `-0.08 ~ -0.13`。在 `s0_v2` 479 条轨迹上实测，纯单层 `L35 · Slerp` 的逐 token 教师偏移 $\Delta T = \log p_{T(+v)} - \log p_T$ 与 CompassOPD 跨家族修正项 $\log p_S - \log p_{\text{Ref}}$ 的相关系数高达 **`+0.4480`**（在 `A_van < -1.0` 强风格冲突位上精准抬升 `+0.217`），证明无外挂弱模型即可直击跨家族风格噪音。
3. **旧版在线动态 SV（`A_unfiltered`）的污染与高开销**：旧版直接用 32 题难训练批上的 `S_all_16K - T_pp2` 提取方向，训练批学生 rollout 均值 `6,006–8,059` token 且 `12%–28%` 触顶 16K（>80% 答错/跑偏），不仅在 `geometry.json` 上与正确性呈负相关（$\cos = -0.068$），还使每步 `dynamic_sv_teacher_read` 耗时高达 **`75–101 秒`**，并导致 2-step 实训学生熵塌缩（`H16: 0.1538 → 0.1478`）、AIME2025 退化至 `30.00%`（异常停机增至 `77/120`）。

### 1.2 全深度前沿扫描（`L23 ~ L39`）揭示层位深度相变
在 `Qwen3.5-35B-A3B`（40 层混合架构：`3,7,...,31,35,39` 为 `full_attention`，其余为 `linear_attention` GDN）上扫描全深度（[v3_layer_frontier.json](../outputs/step_6_summary/p0_v2/s0_v2/offline_report/v3_layer_frontier.json)）：
- **过早（`L23–L27`）**：干扰核心数学推理回路，同题 `EOS_sQ` 直接翻负（`-0.0010 ~ -0.0001`）。
- **过中深 GDN（`L33`）**：虽离线 `Comp_r` 达 `0.3920`，但深入推理层旋转压制了 `assume (-0.212)`、`specific (-0.331)`、`where (-0.071)`、`if (-0.063)` 等推理连接词，叠加全文探针长度差后在 2-step 16K 实训中令 AIME 正常停机准确率从 `74.1%` 跌至 `50.0%`（总分 `22.50%`）。
- **过晚（`L39`）**：紧贴 LM head，同等强度下 `dT(A<-1)` 折半且 `H_t` 迅速发散。
- **最优唯一层位锁定 `L35`（倒数第二个 `full_attention` block）**：既位于推理主体之后、又不直接冲击输出头，在 2-step 实训中保持高推理精度与强风格对齐。

### 1.3 发现并彻底剥离 `26%` 长度混杂：`Prefix-512` 等长前缀匹配
对 64 题干净探针集 [probe_set.json](../outputs/step_6_summary/p0_v2/s0_v2/probe64/probe_set.json) 审计发现：学生回答均值仅 **`5,982` 字符**（~1,500 tok），而教师参考均值高达 **`22,152` 字符**（~6,000 tok，**近 3.7 倍长度差**）！
- 直接做全文均值池化 `S_full - T_full` 时，`L35` 上全文方向与等长前 512 token 方向 `S_pref512 - T_pref512` 的余弦仅 **`0.8602`**（即 **$1 - 0.86^2 = 26\%$ 的方差是“短答 vs 长反思”长度混杂**，而非纯粹的跨家族风格差！）。
- **改为 `Prefix-512` 等长前缀池化后**（[v3_multilayer_prefix.json](../outputs/step_6_summary/p0_v2/s0_v2/offline_report/v3_multilayer_prefix.json)）：
  1. **离线首次实现五项指标全线不跌反升**：`L35 · Prefix-512 · Slerp (0.05 / 0.10)` 在保持 `ESC (+0.0073 ~ +0.0115)`、`Comp_r (0.3900 / 0.3882 > 0.3819)`、`ALL_RA (+0.0042 ~ +0.0073)` 同步提升的同时，**首次让干净同题 `EOS_sQ` 保平并严格反超 Vanilla（`+0.0016 → +0.0019`）**；
  2. **在线速度提速 62 倍**：每步教师只需 prefill 约 40 条干净探针的前 512 response token，实测 `dynamic_sv_teacher_read` 从 **`75–101s` 暴降至 `1.54–1.71s`**！

---

## 二、V3 最终主方案（极简、统一、零外挂）

> **一句话总结**：每步学生单次唤醒同批生成 `128 (训练) + 64 (探针)`，CPU 筛出 `normal_eos ∧ graded_correct` 的干净学生探针，冻结教师仅 prefill 其前 `512` token 提取 `L35` 均值并减去离线预缓存的教师等长前缀池，经 `EMA (β=0.85)` 平滑得到纯风格单位向量 $v_{\text{style}}^{(k)}$，以安全前沿内常值 `Slerp`（$\alpha \in \{0.03, 0.05\}$）单前向注入冻结教师 `L35` 完成打分。

### 2.1 方向提取与单次唤醒融合流程
1. **离线一次准备**（0 训练开销）：
   - 64 题固定探针集 $\mathcal{P}$（[probe_set.json](../outputs/step_6_summary/p0_v2/s0_v2/probe64/probe_set.json)，与训练批/验真集/基准严格隔离）及其冻结教师 `L35` 等长前 512 token 预缓存池 $\phi_T^{(512)}(x_p, y_p^T)$（[pools.pt](../outputs/step_6_summary/p0_v2/s0_v2/pools/v3_pref512_teacher/pools.pt)）。
2. **学生端单次唤醒（`128 + 64 = 192` 同批融合推理，拒绝二次启动 vLLM）**：
   - 在 `SeededRolloutManager` 中（[dynamic_sv.py](../runtime/training/dynamic_sv.py) · [dynamic_sv.patch](../runtime/training/dynamic_sv.patch)）通过 veRL 原生 `DataProto.concat([train_batch, probe_batch])` 将 `32×4=128` 训练题与 `64×1` 探针题合并送入单次 `generate_sequences`（统一 16K 上限、同采样策略），生成后通过 `.slice()` 透明拆回 128 条训练轨与 64 条探针轨。
   - CPU 立即对 64 条探针轨执行 `rollout_health`（`normal_eos`）+ `math_verify` 判分（<0.3s），保留干净双对子集 $\mathcal{P}_k^+$（实测 ~38–46 题）。
3. **教师端单次唤醒（`1.6s` 读探针 → 立即注入打分）**：
   - 冻结教师关钩子对 $\mathcal{P}_k^+$ 的前 `512` response token 做纯 prefill 捕获 `L35` FP32 均值（实测 **`1.54–1.71s`**），与预缓存教师前缀激活配对作差并做 EMA 平滑（$\beta=0.85$）：
     $$d^{(k)} = \frac{1}{|\mathcal{P}_k^+|}\sum_{p\in\mathcal{P}_k^+}\Big(\phi_T^{(512)}(x_p, y_p^{(k)}) - \phi_T^{(512)}(x_p, y_p^T)\Big), \qquad d_{\text{ema}}^{(k)} = \beta\, d_{\text{ema}}^{(k-1)} + (1-\beta)\, d^{(k)}, \qquad v_{\text{style}}^{(k)} = \frac{d_{\text{ema}}^{(k)}}{\|d_{\text{ema}}^{(k)}\|_2}$$
   - 随即挂上 `L35` 单层 `Slerp` 钩子对 128 条训练轨迹单前向打分，并保留单轨 GDN 偶发异常（`mean_logp < -5.0`）自动重算兜底（所有实验实测 0 次漏网）。

### 2.2 `L35` 保模旋转注入公式
仅作用于冻结教师 `Qwen3.5-35B-A3B` 的 **`L35`（`full_attention`）**、仅覆盖**预测回答 token 位置**（绝不触碰题干 prompt）：
$$h_t' = \operatorname{Slerp}\!\Big(h_t,\; v_{\text{style}}^{(k)},\; \alpha\Big) = \|h_t\|_2 \Big(\cos(\alpha\theta_t)\,u_t + \sin(\alpha\theta_t)\,e_\perp\Big)$$
其中 $u_t = h_t/\|h_t\|_2$，$\theta_t = \arccos(u_t\cdot v_{\text{style}}^{(k)})$，$e_\perp = \mathrm{unit}(v_{\text{style}}^{(k)} - (u_t\cdot v_{\text{style}}^{(k)})u_t)$。实测锁定最优安全前沿 **$\alpha \in [0.03, 0.05]$**（默认推荐 **`α = 0.03`** 追求最高综合准确率，或 **`α = 0.05`** 兼顾最短生成长度与最少 16K 截断）。

---

## 三、完整实证汇总（离线体检 + 2-step 16K 双基准实训）

### 3.1 离线全套消融汇总（479 条 held-out 验真集 & 337 条 `NORMAL_EOS` 子集）
数据来源：[v3_deficit_ab.json](../outputs/step_6_summary/p0_v2/s0_v2/offline_report/v3_deficit_ab.json) · [v3_sv_candidates.json](../outputs/step_6_summary/p0_v2/s0_v2/offline_report/v3_sv_candidates.json) · [v3_safe_deficit_ab.json](../outputs/step_6_summary/p0_v2/s0_v2/offline_report/v3_safe_deficit_ab.json) · [v3_layer_frontier.json](../outputs/step_6_summary/p0_v2/s0_v2/offline_report/v3_layer_frontier.json) · [v3_multilayer_prefix.json](../outputs/step_6_summary/p0_v2/s0_v2/offline_report/v3_multilayer_prefix.json)

| 方案（EasySteer 单前向） | `ESC` 中位 | `Comp_r` | `ALL 479` `RA_all` | `EOS 337` `EOS_sQ` | `H_t` | `A>0%` | `dT(<-1)` | `p(EOS)` | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Vanilla`（无注入） | `0.8474` | `0.3819` | `-0.0515` | `+0.0016` | `0.1838` | `35.72%` | `0.000` | `0.8656` | 基线 |
| **`L35 · Prefix-512 · Slerp (0.05)`** | **`0.8547`** | **`0.3900`** | **`-0.0473`** | **`+0.0016`** | `0.1909` | `33.07%` | `+0.216` | `0.8639` | **🏆 单层极简全项占优（`Comp_r` 峰值）** |
| **`L35 · Prefix-512 · Slerp (0.10)`** | **`0.8589`** | **`0.3882`** | **`-0.0442`** | **`+0.0019`** | `0.1976` | `30.27%` | `+0.392` | `0.8625` | 离线 `EOS_sQ` 首超 Vanilla，实训偏强回落 |
| `L35 · Full-Body · Slerp (0.05)` | `0.8555` | `0.3895` | `-0.0469` | `+0.0013` | `0.1884` | `33.66%` | `+0.217` | `0.8686` | 含 26% 长度混杂，`EOS_sQ` 低于 Vanilla |
| `L33 (GDN) · Full-Body · Slerp (0.05)` | `0.8522` | `0.3920` | `-0.0459` | `+0.0012` | `0.1816` | `35.58%` | `+0.210` | `0.8680` | 压制推理连接词，实训 AIME 跌至 `22.5%` |
| `L29 (GDN) · Full-Body · Slerp (0.05)` | `0.8504` | `0.3880` | `-0.0456` | `+0.0006` | `0.1763` | `36.88%` | `+0.205` | `0.8790` | 过深导致 `EOS_sQ` 大跌 |
| `L35..L38 · Prefix-512 · Slerp (0.03)` | `0.8645` | `0.3903` | `-0.0429` | `+0.0019` | `0.2077` | `26.68%` | `+0.479` | `0.8640` | 多层前沿强，但 `H_t` 已达 `0.208`（留作扩展） |
| `Smooth-Deficit L35 (0.08 / 0.16)` | `0.8543/0.8579` | `0.3826/0.3740` | `-0.0469/-0.0433` | `+0.0014/+0.0015` | `0.1878/0.1910` | `34.1/32.5%` | `+0.22/+0.40` | `0.868/0.871` | ❌ 同 `RA` 下被朴素常值 Slerp 帕累托支配 |
| `L35 · Slerp (0.20)` / `Hard-Deficit (0.40)` | `0.8661/0.8548` | `0.3610/0.3310` | `-0.0399/-0.0420` | `+0.0016/+0.0021` | `0.2023/0.1885` | `26.9/34.1%` | `+0.65/+0.44` | `0.880/0.873` | ❌ 越界失真（`Comp_r` 骤降，实训掉至 `83%`） |
| `v_style + 0.25/0.50 v_ground`（遮蔽题干） | `0.8578/0.8490` | `0.3694/0.3779` | `-0.0416/-0.0439` | `+0.0013/+0.0005` | `0.1901/0.1785` | `28.9/30.6%` | `+0.51/+0.34` | `0.885/0.887` | ❌ 位移模长仅 `0.196`，全指标退化淘汰 |

### 3.2 16K 2-step 实训与双基准评测总表（`lr=1e-5`, `batch=32×4=128`, `16384`, `seed=42`, 100% 同口径）
评测工具：[eval_quick_suite.py](../scripts/eval_quick_suite.py)（单次加载裸学生 vLLM，同口径测 `MATH-100 (100×1)` + `AIME2025 avg@4 (30×4 = 120)`）。

| # | 方案（均零额外损失补丁，100% 纯动态 SV 对比） | `MATH-100` | `MATH len/rep` | `AIME2025 avg@4` | `AIME stop/len/rep` | `AIME 均长` | `Step 2 H16` | `Top16 Ov` | `训练截断率` | `SV 读取` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | **Step 0 初始学生 (`Qwen3-4B`)** | `84.0%` | `1 / 0` | `15.00%` (18/120) | `115 / 5 / 0` | — | `0.1552` | — | `11.7%` (S1) | — |
| 1 | **`Vanilla 16K Step 2`（`α=0.00`）** | **`90.0%`** | `7 / 2` | `34.17%` (41/120) | `54 / 45 / 21` | `10,484` | `0.1538` | `0.6213` | `28.1%` | `0s` |
| 2 | 旧版 `L35 · A_unfiltered`（`α=0.05`） | `89.0%` | `11 / 5` | `30.00%` (36/120) | `43 / 51 / 26` | `9,923` | `0.1478` | `0.6273` | `26.6%` | `75–101s` |
| 3 | 旧版 `L35 · A_unfiltered`（`α=0.20`） | `83.0%` | — | — | — | — | `0.1380` | `0.6205` | `22.7%` | `74–95s` |
| 4 | `V3 L33 (GDN) · 全文 Probe64`（`α=0.05`） | `82.0%` | `9 / 9` | `22.50%` (27/120) | `48 / 48 / 24` | `9,631` | `0.1640` | `0.6312` | `25.0%` | `5.7–6.2s` |
| **5** | **`V3 L35 · Prefix-512 · Slerp (α=0.03)` 🏆** | **`89.0%`** | **`5 / 6` 🏆** | **`36.67%` (44/120) 🏆** | `50 / 50 / 20` (**rep `20` 🏆**) | `10,559` | **`0.1665`** | **`0.6339`** | **`23.4%`** | **`1.54s` 🏆** |
| **6** | **`V3 L35 · Prefix-512 · Slerp (α=0.05)` 🏆** | `88.0%` | `7 / 5` | **`35.83%` (43/120) 🏆** | **`54 / 35 / 31` (len `35` 🏆)** | **`9,336` 🏆** | **`0.1655`** | **`0.6335`** | **`21.1%`** | **`1.61s` 🏆** |
| 7 | `V3 L35 · Prefix-512 · Slerp (α=0.10)` | `87.0%` | `8 / 8` | `30.83%` (37/120) | `47 / 45 / 28` | `10,249` | `0.1760` | `0.6370` | `18.8%` | `1.60s` |
| 8 | `V3 FullAttn-3 (L31,35,39) · Prefix-512 (α=0.03)` | `89.0%` | `6 / 8` | `32.50%` (39/120) | `46 / 41 / 33` | `10,052` | `0.1556` | `0.6269` | — | `2.38s` |
| 9 | `V3 Late-4 (L35..38) · Prefix-512 (α=0.02)` | `89.0%` | `8 / 6` | `29.17%` (35/120) | `44 / 47 / 29` | `9,789` | `0.1659` | `0.6194` | — | `2.38s` |

**核心实证结论（每一项均形成清晰因果闭环）**：
1. **双强度连续稳定反超 Vanilla**：`V3 L35 · Prefix-512 · Slerp` 在 **`α = 0.03`（`36.67%`，`+2.50%`）** 与 **`α = 0.05`（`35.83%`，`+1.67%`）** 两档均在硬题基准 `AIME2025 avg@4` 上正面超越 `Vanilla 16K Step 2`（`34.17%`），同时两档均全面改善训练期健康度——学生条件熵 `H16` 逆转塌缩（`0.1538 → 0.1655–0.1665`）、Top16 对齐覆盖率提升（`0.6213 → 0.6335–0.6339`）、16K 训练截断率压低 **`4.7–7.0` 个百分点（`28.1% → 21.1%–23.4%`）**、`α=0.05` 下 AIME 长度停机减少 22%（`45 → 35`）且均长缩短 `1,148` token、`α=0.03` 下 `MATH-100` 保持 `89.0%` 且截断最少（`5/100`）。
2. **完整消融闭环验证**：
   - **干净探针 + `Prefix-512` 的贡献**：同为 `L35 · Slerp (0.05)`，从旧版 `A_unfiltered` 切换到 V3 干净 `Prefix-512` 探针，AIME2025 暴涨 **`+5.83%`**（`30.00% → 35.83%`），`H16` 从塌缩 `0.1478` 逆转至 `0.1655`，教师 SV 读取提速 **62 倍**（`75–101s → 1.61s`）。
   - **层位 `L35 (full_attention)` vs `L33 (GDN)` 的贡献**：同为干净探针 `α=0.05`，`L35 · Prefix-512` 领先 `L33 · 全文` 高达 **`+13.33%`**（`35.83% vs 22.50%`）与 **`+6.0%`** MATH-100（`88% vs 82%`）。
   - **安全前沿倒 U 定律**：`α = 0.00 (34.17%) → 0.03 (36.67%) → 0.05 (35.83%) → 0.10 (30.83%)`，与离线 `Comp_r` 和教师熵 `H_t` 前沿精准吻合。

### 3.3 两套统一 SV 进阶方案（突破 Gibbs 负 Margin 壁垒）的离线与 2-step 16K 实证对比

为检验在**严格不把 Verifier 标签拼入优势函数（零拼凑、非循环审计）**的前提下能否同时达到 `ESC > Vanilla` 与 `RA-Margin > 0`，我们提出并完整实现了两套以动态 SV（`L35 · Prefix-512 · EMA 0.85`）为核心的统一方案：
- **方案 1 · `Dynamic Steer-CompassOPD`**：$A_t = \log p_{T(+v_k)}(y_t \mid x) - \log p_{\text{Ref0.8B}}(y_t \mid x) - 0.5\big(\log p_S(y_t) - \log p_{S_0}(y_t)\big)$（保留同族冻结参考模型打破 Gibbs 壁垒，用动态 SV 将冻结 `35B` 教师对齐演化中的学生）。
- **方案 2 · `Self-Contrastive Steer-OPD`**：$A_t = \log p_{T(+v_k)}(y_t \mid x, y_{<t}) - \log p_{T(0)}(y_t \mid \tilde{x}, y_{<t})$（**零 `0.8B` 参考模型、零 `S0` 锚点引擎**，在同一次教师唤醒内用问题屏蔽提示 $\tilde{x}$ 扣除风格与低熵复读先验；对比非对称版 2a 与对称版 2b）。

#### (a) 479 条 S0-v2 留出轨迹离线 `ESC + RA-Margin` 统一对比（[v3_two_schemes_offline.json](../outputs/step_6_summary/p0_v2/s0_v2/offline_report/v3_two_schemes_offline.json)）

| 方案 / 条件 | `ESC (↑)` | `ALL_RA (↑)` | `ALL_sQ (↑)` | `EOS_RA (↑)` | `EOS_sQ (↑)` | `Comp_r` | `A>0%` | `AdvStd` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla OPD (`T - S`) | 0.8417 | -0.0515 | -0.0058 | -0.0251 | +0.0016 | 0.3819 | 35.7% | 0.707 |
| Pure SV L35 Pref512 `α=0.05` (`T+v - S`) | 0.8488 | -0.0473 | -0.0053 | -0.0229 | +0.0016 | 0.3900 | 33.1% | 0.649 |
| CompassOPD 基线 (`T - Ref0.8B`) | 0.8417 | +0.0226 | +0.0044 | +0.0044 | -0.0039 | 1.0000 | 69.5% | 0.662 |
| **方案 1 · Steer-Compass L35 `α=0.05`** | **0.8488** | **+0.0268 (+19%)** | **+0.0050 (+14%)** | **+0.0066 (+50%)** | -0.0039 | 0.9896 | 65.7% | 0.652 |
| **方案 1 · Steer-Compass L35 `α=0.10`** | **0.8534** | **+0.0298 (+32%)** | **+0.0057 (+30%)** | **+0.0085 (+93%)** | **-0.0035** | 0.9632 | 61.3% | 0.650 |
| **方案 1 · Steer-Compass Late4 `α=0.03`** | **0.8584** | **+0.0311 (+38%)** | **+0.0058 (+32%)** | **+0.0094 (+114%)** | -0.0036 | 0.9590 | 54.0% | 0.645 |
| 方案 2 基线 · CCE-OPD `α=0` (`T\|x - T\|xm`) | 0.8417 | +0.0125 | +0.0011 | +0.0106 | +0.0022 | 0.2469 | 50.5% | 0.458 |
| **方案 2a · Self-Contr 非对称 L35 `α=0.05`** | **0.8488** | **+0.0167 (+34%)** | **+0.0017 (+55%)** | **+0.0128 (+21%)** | **+0.0022** | 0.2289 | 32.2% | 0.420 |
| **方案 2a · Self-Contr 非对称 L35 `α=0.10`** | **0.8534** | **+0.0198 (+58%)** | **+0.0023 (+109%)** | **+0.0147 (+39%)** | **+0.0025** | 0.1944 | 24.7% | 0.397 |
| 方案 2b · Self-Contr 对称 L35 `α=0.05` | 0.8488 | +0.0144 | +0.0011 | +0.0116 | +0.0019 | 0.2322 | 49.3% | 0.421 |
| 方案 2b · Self-Contr 对称 L35 `α=0.10` | 0.8534 | +0.0163 | +0.0013 | +0.0126 | +0.0020 | 0.2103 | 47.8% | 0.389 |

#### (b) 同口径 16K 2-step 实训与双基准快测结果（`lr=1e-5`, `batch=32×4=128`, `seed=42`）

| 家族 | 方案 | 额外模型 | `MATH-100` | `MATH 均长` | `AIME2025 avg@4` | `AIME stop/len/rep` | `AIME 均长` | `Step 2 有效 token` | `Step 2 H16` | `Step 2 grad_norm` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **传统 OPD** | Vanilla (`α=0`) | 无 | **90.0%** | — | 34.17% (41/120) | 54 / 45 / 21 | 10,484 | — | 0.1538 | — |
| **传统 OPD** | **V3 Pure SV L35 Pref512 `α=0.03` 🏆** | **无** | **89.0%** | — | **36.67% (44/120) 🏆** | **50 / 50 / 20** | **10,559** | — | **0.1665** | — |
| **方案 1** | CompassOPD 基线 (`α=0`) | `0.8B` + `S0` | 83.0% | 516 | 16.67% (20/120) | 116 / 1 / 3 | 1,799 | 464,158 (-40%) | 0.1507 | 0.719 |
| **方案 1** | **Steer-Compass L35 Pref512 `α=0.05`** | `0.8B` + `S0` | **86.0% (+3.0%)** | 523 | 14.17% (17/120) | 113 / 4 / 3 | 1,934 | 499,968 (-35%) | 0.1369 | 0.633 |
| **方案 2** | CCE-OPD 基线 (`α=0`) | **无** | 83.0% | 1,129 | **21.67% (26/120)** | 91 / 13 / 16 | 4,947 | 742,258 (-3%) | 0.1570 | 0.170 |
| **方案 2** | **Self-Contr Steer L35 Pref512 `α=0.05`** | **无** | **88.0% (+5.0%)** | 797 | 17.50% (21/120) | 85 / 11 / 24 | 3,523 | 726,430 (-5%) | 0.1524 | 0.129 |

#### (c) 核心机理复盘（为什么离线全正 Margin 与 2-step `lr=1e-5` 长推理表现出现分化）
1. **动态 SV 在三个损失家族中全部成立**：
   - 方案 1 加入动态 SV 后，离线 `ESC +0.0071 / ALL_RA +19% / EOS_RA +50%`，实训 `MATH-100` 净增 **`+3.0%`**（`83% → 86%`）、梯度更平稳（`0.719 → 0.633`）；
   - 方案 2 加入动态 SV 后，离线 `ESC +0.0071 / ALL_RA +34% / EOS_RA +21%`（且 4 项 Margin 全为正），实训 `MATH-100` 暴涨 **`+5.0%`**（`83% → 88%`），`probe64` 干净通过题数在 1 步后即从 `39/64` 跃升至 **`44/64`**，且零外部 `0.8B` 模型。
2. **离线正 Margin 与 `lr=1e-5` 长链早停坍缩的结构性张力**：
   - `CompassOPD` 存在 `+0.105` 强正向直流偏置（`A>0% = 69.5%`）且 `EOS_sQ = -0.0039 < 0`，在 Step 1 时 `S = S0` 导致锚点项 `-0.5*(S - S0) = 0` 完全失效，于 `lr=1e-5` 两步内即把 AIME 均长从 `10,484` 暴砍 **-82%** 至 `1,799–1,934`，直接摧毁长链难题思考预算（`AIME 34.2% → 14.2%–16.7%`）。
   - `Self-Contrastive` 将直流偏置缩小 5 倍（`+0.011/+0.023`）且将 `EOS_sQ` 翻正至 `+0.0022`，将训练期长度坍缩从 `-40%` 压回 `-3% ~ -5%`，AIME 均长保住 `3.5K–4.9K`（显著优于 CompassOPD `+5%`），但由于同样移除了 `-log p_S` 的逐 token 反向 KL 熵壁垒，在激进 `lr=1e-5` 下仍比传统 OPD 压缩了约半数 AIME 思考长度，导致 AIME 低于传统 OPD。
   - **最终排序结论**：在当前 `Qwen3-4B ← Qwen3.5-35B-A3B` 跨家族 16K 蒸馏任务中，**传统 OPD + V3 动态 SV（`L35 · Prefix-512 · Slerp · α=0.03/0.05`）** 凭借 `-log p_S` 天然的长度/熵稳压器叠加动态 SV 的跨家族几何对齐，取得了**全表最高的综合表现（`MATH-100 = 89.0%`, `AIME2025 avg@4 = 36.67%`，全面领先 Vanilla `34.17%`、CCE `21.67%` 与 CompassOPD `16.67%`）**；而若要在正式低学习率（`lr=1e-6`, 32 step）下检验 `CompassOPD` 或 `Self-Contrastive`，则 `Steer-CompassOPD` 与 `Self-Contrastive Steer-OPD` 均已就绪且可直接复用。

### 3.4 近期参数搜索、长度/EOS 根因诊断与 `λ` / `q_centered` 离线扫描

#### (a) 多层动态 SV 参数搜索实测（16K 2-step 同口径）
在验证单层 `L35` 倒 U 前沿（`α = 0.03 → 36.67%`, `0.05 → 35.83%`, `0.10 → 30.83%`）后，进一步测试了两种多层分布注入（均采用 `Prefix-512 + EMA 0.85` 一次性多捕捉，单步读取仅 `2.3–2.4s`）：
- **`FullAttn-3 (L31, L35, L39) · α=0.03`**（避开全部 GDN 层）：`MATH-100 = 89.0%`（`86/6/8`），`AIME2025 avg@4 = 32.50% (39/120)`（`46/41/33`，均长 `10,052`），`probe64` 通过数 `39 → 42/64`，三层方向模长均收敛（`L31: 1.12→1.03, L35: 2.02→1.85, L39: 6.60→6.36`）；但纳入贴近 `lm_head` 的末层 `L39` 导致 AIME 复读停机从 `20` 升至 `33`。
- **`Late-4 (L35, L36, L37, L38) · α=0.02`**（避开 `L39`、压低单层强度）：`MATH-100 = 89.0%`（`86/8/6`），`AIME2025 avg@4 = 29.17% (35/120)`（`44/47/29`，均长 `9,789`），`probe64` 通过数 `39 → 37/64`；包含 `L36–38`（GDN 层）且全位置均匀施力进一步放大了对推理能力的扰动。
- **搜索结论**：单纯继续在“均匀 `S - T` + 层位/强度”空间搜参存在帕累托天花板——因为 `v_raw = h(y_S^+) - h(y_T^+)` 同时混杂了**跨家族风格差 $\Delta_{\text{style}}$** 与 **4B vs 35B 能力降智差 $\Delta_{\text{cap}}$**，且全位置注入扰动了关键推理分叉 token。

#### (b) 方案 1 / 方案 2 长度偏置与 `EOS` 诊断（479 条 S0-v2 留出轨迹）

| 方案 | `mean(A)` | `corr(len, A)` | `EOS_tok_A` | `A(短答 <1K)` | `A(长答 >3K)` | 根因解读 |
|---|---:|---:|---:|---:|---:|---|
| `Vanilla (T - S)` | `-0.1024` | **`+0.851`** | **`-0.1188`** | `-0.2560` | `-0.0785` | 惩罚早停、强推长推理 |
| `PureSV L35 0.05 (T+v - S)` | `-0.0943` | **`+0.856`** | **`-0.1164`** | `-0.2345` | `-0.0720` | 保持长链推力且压低风格摩擦 |
| `CompassOPD (T - Ref0.8B)` | `+0.0900` | `-0.346` | **`+0.5708`** | `+0.1027` | `+0.0772` | `0.8B` 在 EOS 崩出 `+0.57` 假早停奖 |
| `S1 Steer-Compass 0.05` | `+0.0981` | `-0.425` | **`+0.5732`** | `+0.1242` | `+0.0838` | 无 114k SFT 冷启动 + `lr=1e-5` 锁死 1.8K |
| `CCE (T\|x - T\|xm)` | `+0.0039` | `-0.355` | `+0.0709` | `+0.0290` | `+0.0013` | 长链后段 $y_{<t}$ 复述题干引发上文泄漏 |
| `S2a SelfContr Asym 0.05` | `+0.0121` | `-0.521` | `+0.0732` | `+0.0505` | `+0.0078` | 短答更赚，AIME 均长压至 3.5K |

#### (c) 几何平均基线 $\lambda$ 扫描与同题去均值 (`q_centered`) 离线诊断

- **几何平均基线** $A_t = \log p_{T(+v)}(y_t|x) - [(1-\lambda)\log p_{\text{Base}}(y_t) + \lambda\log \pi_S(y_t)]$：
  - **方案 2 (`Self-Contrastive-KL`, `L35 α=0.05`)**：`λ = 0.25` 处 5 项全绿（`ESC = 0.8488`, `ALL_RA = +0.0007`, `EOS_RA = +0.0039`, `EOS_sQ = +0.0020`, `corr(len, A) = +0.203`, `mean(A) = -0.0161`, `EOS_tok_A = +0.0258`）；`α=0.10, λ=0.25` 处 `ESC = 0.8534, ALL_RA = +0.0038, EOS_RA = +0.0057, EOS_sQ = +0.0024, corr(len, A) = +0.018`。
  - **方案 1 (`Steer-Compass-KL`, `0.8B, α=0.05`)**：即使 `λ = 0.35`，`EOS_tok_A` 仍高达 `+0.3318` 且 `EOS_RA = -0.0037`（受制于 `0.8B` 自身的 EOS 畸变）。
- **同题 4-rollout 去均值 (`q_centered`)**：
  - `CompassOPD [q_centered]`：`ALL_RA` 从 `+0.0226` 跌至 `-0.0001`、`EOS_RA = -0.0045`、`EOS_tok_A = +0.4610`（说明原 `+0.0226` 绝大部分是跨题难度偏置）；
  - `S1 Steer-Compass 0.05 [q_centered]`：`ALL_RA = +0.0004`、`EOS_RA = -0.0046`、`EOS_tok_A = +0.4522`；
  - `S2a SelfContr 0.05 [q_centered]`：`ALL_RA = +0.0013`、`EOS_RA = +0.0004`（唯一去掉跨题偏置后仍双正的方案）、`EOS_tok_A = +0.0520`。

#### (d) SV 注入教师独立解题 `MATH-100` 体检（[all_summaries.json](../outputs/step_5_eval/steered_teacher_math100/all_summaries.json)，16K，`seed=42`）

| 教师注入条件（`ApplySpec(prompt_positions=[-1], generation='all')`） | `MATH-100` | `MeanTok` | `MedTok` | `stop / len / rep` |
|---|---:|---:|---:|---:|
| `teacher_vanilla (α=0.00)` | `96.0%` (96/100) | `1,406.5` | `742.5` | `94 / 1 / 5` |
| `L35 · Prefix-512 · Slerp (α=0.03)` | **`97.0%`** (97/100) | `1,410.5` | `746.0` | `90 / 0 / 10` |
| `L35 · Prefix-512 · Slerp (α=0.05)` | **`97.0%`** (97/100) | `1,404.3` | `747.5` | `93 / 1 / 6` |
| `L35 · Prefix-512 · Slerp (α=0.10)` | **`98.0%`** (98/100) | `1,477.0` | `687.0` | `90 / 1 / 9` |
| `L33 (GDN) · Full-Body · Slerp (α=0.05)` | `96.0%` (96/100) | **`1,193.9` (-15%)** | `754.5` | `95 / 0 / 5` |

**实证结论**：
- `L35 · Prefix-512` 在 `α = 0.03 / 0.05 / 0.10` 全档上**均未损伤 35B 教师独立解题能力（`97%–98%` ≥ 基线 `96%`）**且未缩短均长；
- `L33 · Full-Body` 因含 3.7 倍长度混杂，直接把教师自身生成均长压短了 **-15%（`1,406 → 1,194`）**；
- `L35 α=0.10` 独立解题达 `98%` 却在 OPD 实训中回落（AIME `36.7% → 30.8%`），说明问题不在“教师不会做题”，而在**全位置均匀注入把原始全词表熵 `H_t` 均匀撑胖（`0.1838 → 0.1976`），过度软化了高熵关键推理位上的 OPD 监督信号**——直接指向 [steer_opd_改进V4.md](steer_opd_改进V4.md)。

---

## 四、已落地代码与配置索引

- **动态探针核心实现（含多层一次性捕获）**：[dynamic_sv.py](../runtime/training/dynamic_sv.py)（`load_probe_set`、`load_probe_teacher_pools[_multi]`、`build_probe_batch`、`grade_probe_rollouts`、`capture_probe_student_means[_multi](..., prefix_tokens=512)`、`direction_from_probe[_multi]` + EMA）
- **两套统一进阶方案实现**：[self_contrastive.py](../src/steer_opd/training/self_contrastive.py) · [config.py](../src/steer_opd/training/config.py) · [losses.py](../src/steer_opd/training/losses.py) · [scorer_client.py](../src/steer_opd/training/scorer_client.py) · [verl_plan.py](../src/steer_opd/training/verl_plan.py)
- **训练运行时补丁与入口**：[dynamic_sv.patch](../runtime/training/dynamic_sv.patch) · [native_training.patch](../runtime/baselines/native_training.patch) · [run_opd.py](../scripts/run_opd.py) · [easysteer_plugin.py](../src/steer_opd/easysteer_plugin.py)
- **单元测试（43/43 PASS）**：[test_dynamic_sv.py](../tests/test_dynamic_sv.py) · [test_opd_launcher.py](../tests/test_opd_launcher.py) · [test_quick_opd.py](../tests/test_quick_opd.py) · [test_p0_protocol.py](../tests/test_p0_protocol.py)
- **离线诊断与快评脚本**：[eval_v3_layer_frontier.py](../scripts/eval_v3_layer_frontier.py) · [eval_v3_multilayer_and_prefix.py](../scripts/eval_v3_multilayer_and_prefix.py) · [eval_v3_self_contrastive.py](../scripts/eval_v3_self_contrastive.py) · [eval_quick_suite.py](../scripts/eval_quick_suite.py)
- **快测配置文件与结果索引**：
  - 综合冠军 `V3 Pure SV L35 (α=0.03)`：[v3_quick_probe64_pref512_l35_slerp003.json](../configs/opd/v3_quick_probe64_pref512_l35_slerp003.json) → [summary.json](../outputs/step_5_eval/v3_quick_suite/probe64_pref512_l35_slerp003_16k_step2/summary.json)
  - 亚军 `V3 Pure SV L35 (α=0.05)`：[v3_quick_probe64_pref512_l35_slerp005.json](../configs/opd/v3_quick_probe64_pref512_l35_slerp005.json) → [summary.json](../outputs/step_5_eval/v3_quick_suite/probe64_pref512_l35_slerp005_16k_step2/summary.json)
  - 多层对照 `FullAttn-3 (L31,35,39 · α=0.03)`：[v3_quick_probe64_pref512_fullattn3_slerp003.json](../configs/opd/v3_quick_probe64_pref512_fullattn3_slerp003.json) → [summary.json](../outputs/step_5_eval/quick_suite/fullattn3_pref512_slerp003_step2/summary.json)
  - 多层对照 `Late-4 (L35..38 · α=0.02)`：[v3_quick_probe64_pref512_late4_slerp002.json](../configs/opd/v3_quick_probe64_pref512_late4_slerp002.json) → [summary.json](../outputs/step_5_eval/quick_suite/late4_pref512_slerp002_step2/summary.json)
  - 方案 1 基线 `CompassOPD (α=0)`：[v3_quick_compass_baseline.json](../configs/opd/v3_quick_compass_baseline.json) → [summary.json](../outputs/step_5_eval/quick_suite/compass_baseline_step2/summary.json)
  - 方案 1 `Steer-CompassOPD (α=0.05)`：[v3_quick_steer_compass_pref512_l35_a005.json](../configs/opd/v3_quick_steer_compass_pref512_l35_a005.json) → [summary.json](../outputs/step_5_eval/quick_suite/steer_compass_l35_a005_step2/summary.json)
  - 方案 2 基线 `CCE-OPD (α=0)`：[v3_quick_cce_baseline.json](../configs/opd/v3_quick_cce_baseline.json) → [summary.json](../outputs/step_5_eval/quick_suite/cce_baseline_step2/summary.json)
  - 方案 2 `Self-Contrastive Steer-OPD (α=0.05)`：[v3_quick_self_contrastive_pref512_l35_a005.json](../configs/opd/v3_quick_self_contrastive_pref512_l35_a005.json) → [summary.json](../outputs/step_5_eval/quick_suite/self_contrastive_l35_a005_step2/summary.json)

---

## 五、下一步核心重构方向（基于 ESC 精确导数的“保能力、只纠风格”动态 SV）

由 ESC（Entropy-Shape Correlation）对隐状态扰动的一阶精确导数：
$$\nabla_v\,\mathrm{ESC}(S, T(v)) \;\propto\; \sum_{t=1}^M \big(\tilde{H}_S(t) - r\,\tilde{H}_T(t)\big)\,\nabla_{h_t} H_T(t)$$
可见：**均匀抬高教师熵对 ESC 净贡献为 0 却损伤关键推理，真正拉低 ESC 的是学生低熵笃定位上的教师“假高熵风格尖峰”（$e_t \ll 0$）**。下一步停止盲目网格调参，转向三项从一阶原理推导出的核心改造（先 3 分钟离线验真，再 2-step 实训 PK Vanilla）：

1. **提取侧 · 去能力化的纯风格/摩擦 SV**：
   - **路线 A（`ESC-Aligned Friction SV`，零教师参考、零能力混杂）**：直接在同一批学生轨迹的低熵风格位（$H_S(t) < \tau_S$）上做对比 $v_{\text{ESC}} = \mathbb{E}[h_T \mid H_S\text{ 低}, H_T\text{ 低}] - \mathbb{E}[h_T \mid H_S\text{ 低}, H_T\text{ 高}]$，专压假高熵风格尖峰（$\delta H_T < 0$ at $e_t < 0$）；
   - **路线 B（正交去能力化 $v_{\text{style}} \perp v_{\text{cap}}$）**：从动态 `Prefix-512` 的 `S - T` 中通过 Gram-Schmidt 投影剔除纯能力轴 $v_{\text{cap}}$（如学生内 `S+ - S-` 或预缓存的同族 `35B - 0.8B`）。
2. **注入侧 · 低熵门控选择性施力（Steer Style, Spare Reasoning）**：
   - 利用 rollout 免费拿到的学生熵 $H_S(t)$，通过 EasySteer 原生逐 token `gates` 只在低熵风格位（~75–80%）注入 SV，**Top-20% 高熵关键推理分叉位 `gate=False`（保留 100% 未扰动 35B 教师推理）**。
3. **理论对照与正式长步数验证**：
   - 在 `L39` 用 `lm_head` 权重无反传解析计算闭式 ESC 梯度方向 $v^*_{\text{ESC}} = \sum_t e_t g_t$ 作为理论对照；待新重构方案在 2-step 快测实现 `MATH-100` 与 `AIME2025` 双优后，再进入 `lr=1e-6`、16–32 step 正式长步数验证（`MATH-500 + AIME2025 avg@16`）。

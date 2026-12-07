# Steer-OPD 改进方案 V2：故事主线、现状诊断与下一步执行计划

本文为动态 Steer-OPD 的精简统一主稿（截至 2026-12-06），已剔除过时假设与冗余内容，整合两篇核心奠基论文（[Rethinking OPD](../papers/sources/2604.13016v2.txt)、[Steering Vectors as a Training Signal](../papers/sources/2610.40998v1.txt)）、[CompassOPD](../ref/2609.10154v1_compass_opd.pdf) 跨家族设定以及本地已跑出的快测与 S0 诊断数据。

---

## 一、核心故事逻辑：跨家族 OPD 卡在哪里？双论文怎么拼出我们的解法？

### 1.1 跨家族 OPD 的真正病灶（不是单纯 Overlap 低）

在标准 `traditional_opd`（[losses.py](../src/steer_opd/training/losses.py#L170-L175)）中，学生轨迹上的逐 token 优势为 $A_t^{\text{Vanilla}} = \log p_T(y_t\mid x,y_{<t}) - \log p_S(y_t\mid x,y_{<t})$。引入与强教师同家族、能力接近学生的弱参考 $R_T$（如 `Qwen3.5-0.8B`），可将其正交分解为：

$$A_t^{\text{Vanilla}} = \log \frac{p_T(y_t \mid x, y_{<t})}{p_S(y_t \mid x, y_{<t})} = \underbrace{\log \frac{p_T(y_t \mid x, y_{<t})}{p_{R_T}(y_t \mid x, y_{<t})}}_{\text{① 能力/推理纠错信号（要保留）}} + \underbrace{\log \frac{p_{R_T}(y_t \mid x, y_{<t})}{p_S(y_t \mid x, y_{<t})}}_{\text{② 家族先验/风格偏移（噪音）}}$$

- **核心矛盾是梯度信噪比被第 ② 项淹没**：CompassOPD 证实弱参考 $R_T$ 与强教师 $T$ 在 70% 的对齐片段上给出相同更新方向；`SD-OPD` 量化数学 OPD 中风格位 $|\Delta\log p|$ 均值是数学推理位的 3.5 倍；**我们刚跑完的 S0 离线报告更是直接测出原教师的 `vanilla_ra_margin = -0.0506`（为负）**——即原冻结教师给学生答对轨迹的平均优势反而低于错题，实证监督存在显著偏移。
- **Overlap 只是相容性侧写，不能盲目拉高**：OPD 依赖关键推理分叉点上的“低 overlap 纠错分歧”。[first_attempt.md](first_attempt.md) 中早期动态 SV（$\alpha=0.10$）的 Step 2 `P_overlap` 飙至全场最高 **0.9720**，却伴随熵坍缩（$H_{16}=0.1131$）与截断暴涨（14%），Math-100 跌到全场最低 **79/100**。

### 1.2 两篇奠基论文的精确拼图与我们的定位

现有三类解法各有高昂代价：离线 SFT 热身（Rethinking OPD）修改学生初始权重、静态一次性且易引发 OOD 遗忘；CompassOPD 必须额外具备并运行同族弱模型 $R_T$ 与锚点 $S_0$；SPTA/SCOUT 需要昂贵的教师 RLVR 微调。

我们将 **Paper 1（Rethinking OPD）** 与 **Paper 2（SV as a Training Signal）** 的两套不同机制准确拼合，定位为**冻结教师恒定坐标系内的免参数在线隐空间适配**：

| 维度 | Paper 2 **§4：SFT / 离线蒸馏** | Paper 2 **§5：GRPO（`SV-Rescue`）** | **我们的双路线动态 Steer-OPD** |
|---|---|---|---|
| **训练外框** | Off-policy 监督学习 | On-policy RL（0/1 奖励） | **On-policy 蒸馏（OPD）** |
| **核心痛点** | 教师文本对学生 off-policy | 全错组 reward 方差为 0 | **学生文本对教师 off-policy**，家族偏移淹没纠错信号 |
| **SV 用法** | 前向隐状态 Hook 注入（卸载风格偏移） | **不注入！只读隐状态内积投影修补 Advantage** | **路线一（§4 镜像注入）** / **路线二（§5 只读投影修补）** |
| **坐标系** | 持续更新的学生（附录 C.2 动态刷新失败） | 冻结参考/学生投影 | **完全冻结的教师 $T_0$（坐标系恒定，动态刷新不漂移）** |

- **Paper 1 提供目标与瓶颈**：OPD 有效梯度集中在共享 overlap 区域，低相容会卡死自强化循环，原论文只能靠 200K 离线 SFT 冷启动破局。
- **Paper 2 §4 支撑「路线一（教师隐状态动态注入）」**：做 teacher forcing 遇到 off-policy 文本时，在隐状态注入差分方向可免参数提升似然并卸载风格偏移（权重更新与 SV 正交 $\cos\approx -0.05$）。OPD 中恰好是**冻结教师对学生轨迹做 teacher forcing**，因此往冻结教师深层注入纯化后的 $S_{\theta_k}^+ - T_0^+$，本质是把教师临时翻译到学生表达域（**免 $R_T$ 版 CompassOPD**）。
- **Paper 2 §5 支撑「路线二（零扰动只读投影修补 Advantage）」**：完全不修改教师前向流形（**100% 免疫 Paper 2 Table 7 冻结模型前向注入导致的掉点与 MoE 路由失稳**），复用教师正常打分前向顺手读出深层隐状态投影，在 Advantage 端直接去风格噪音（2A）或补充词表无关的语义正确性信号（2B）。

---

## 二、现状梳理与已实证的 5 个关键问题

### 2.1 当前代码链路与实测状态

当前在线动态 SV 实现（[dynamic_sv.py](../runtime/training/dynamic_sv.py)、[现在方案.md](现在方案.md#33-评分与优化)）每步执行：学生生成 32×4=128 条回答 → 冻结教师自回归生成 32 条参考（4096 上限）→ 冻结教师读取两组回答在 `L29` 求均值作差并单位化 → `L29` 用 `Slerp`（$\alpha=0.03$）沿全回答位置注入，在 24576 窗口打分并做 1 次 OPD 更新。

截至 2026-12-06，P0 已落地关键实测进展（详见 [p0_v2.md](p0_v2.md)）：
- **跨词表对齐与梯度审计已完成**（[cosine.json](../outputs/step_6_summary/p0_v2/s0/gradients/cosine.json)）：严格 1:1 占有效学生 token 的 **95.16%**，EOS/span 零分歧；严格位 vs mismatch 位梯度余弦 Vanilla **`+0.2801`**、CompassOPD **`+0.0639`**（均 > `-0.1`）→ **确认沿用 `alignment = spans`**。
- **E0 Vanilla 4K 32 步已完成并快评，暴露出 4K 硬截断导致 Step 16→32 权重退化**（详见 [first_attempt.md](first_attempt.md)）：`MATH-100` `84% → 88% → 84%`，`AIME2025 avg@4` `15.0% → 22.5% → 17.5%`（`length_stops` 飙至 `63/120`）；Step 32 开启 `pp=2.0` 复测仅回升至 `18.3%`（`length_stops` 仍有 `34/120`，且 `33/34` 未写 `\boxed{}`）。训练日志显示 Step 16–28 有 **76%–88%** 的 4K rollout 提前截断无 EOS、`eos_supervised` 跌至 `15–31 / 128` → **正式训练新增 token 上限已决定改回 16384（16K）**。

### 2.2 已暴露出的 5 个核心问题（决定下一步怎么改）

1. **长度上限的两难：4K 硬截断丢 EOS，16K 后段弱监督需治理**：2 步快测里把 rollout 压到 4K 短期看似降截断（[first_attempt.md](first_attempt.md)），但 32 步 E0 Vanilla 实测证明 OpenThoughts3 难数学题在 4K 上限下中后期高达 **76%–88%** 轨迹被提前硬截断、EOS 监督枯竭，导致 Step 16→32 坍塌（且 `pp=2.0` 复测救不回）。因此正式训练必须**恢复 16K（16384）新增上限**以保住完整推理与 EOS；而 16K 轨迹中后段对教师越来越 off-policy、监督变弱的问题，应靠后段保护/前缀门控（E3）与正确性/风格修补解决，而不是靠 4K 硬腰斩。
2. **单层 `L29` + 单位化 `Slerp` 存在“强度悖论”**：`L29` 为 GDN 层且后接 10 层 256 选 8 MoE，同时 `Slerp` 丢弃了真实模长 $\|d_k\|_2$。$\alpha=0.10$ 触发 Paper 2 Table 7 损伤陷阱（离线跌至 79/100）；$\alpha=0.03$ 又微弱到几乎等于 Vanilla（Step 1 `P_overlap` 仅动 `0.0015`）。
3. **4K 难训练批双对样本枯竭 + 教师参考生成踩坑与 13× 算力倒挂**：
   - 动态训练中每步重生成 32 条教师参考耗时 **197–211 秒**，而真正学生打分仅 **17–18 秒**；
   - P0 刚重跑的 `presence_penalty=0.0` 教师参考在 OpenThoughts3 难数学题上发生灾难性尾部 `\boxed{}` 复读（**666/1024 触发 `repetition_detected`、正常 `stop` 仅 117/1024**），导致 S0 双对拟合题只剩 **2 题**、路线一 18 组与 2A 全部跳空；而仓库现成的 `pp=2.0` 教师文本（[teacher_rollouts.json](../outputs/step_1_rollout/teacher/teacher_rollouts.json)）有 **950/1024（92.8%）正常 `stop`** 且 `model_content_id` 完全一致，**直接复用做纯 prefill 读激活即可彻底省掉生成耗时**。
   - 更本质地，E0 Vanilla 4K 实时日志显示：OpenThoughts3 难批在 4K 限制下，每步正常 EOS 答对的学生回答仅 `8–28 / 128` 条（Step 20 仅 8 条、88% 截断），**直接在难训练批里抠双对样本必然枯竭，且批次难度波动会严重污染动态范数轨迹**——因此必须把「测风格的固定探针集」与「高难训练批」解耦。
4. **路线二 2B 的跨题全局均值混入了题目难度/长度差**：S0 离线报告（[metrics.json](../outputs/step_6_summary/p0_v2/s0/offline_report/metrics.json)）显示，2B 跨题 `raw_auc` 达 **`0.753 / 0.748 / 0.738`**，但同题配对 `within_question.auc` 仅 **`0.575 / 0.550 / 0.525`**——说明全局 `答对均值 − 答错均值` 主要在区分“简单短题 vs 难长题”，必须改为**同题配对差分**。
5. **非思考配对差距偏温和**：Paper 2 §4.3.3 证实 `mode dominates family`，非思考 `Qwen3.5 → Qwen3` 初始 `P_overlap` 已高达 `0.94–0.96`，若本配对空间偏薄，需及时切往**思考教师 → 非思考学生**高失配主战场。

---

## 三、两条核心改进路线（按优先级：先 S0 离线验真，再投 GPU 训赢家）

### 路线一（P1 · Paper 2 §4 镜像升级）：固定探针集动态提取 + 冻结教师隐状态注入

> **关键厘清（为何提取用双对 `T+/S+`，与训练主力靠错题 `T+/S-` 不矛盾）**：OPD 训练反传仍使用全部 128 条难训练轨迹（主力纠错梯度来自学生答错的 `T+/S-` 题）；而路线一注入冻结教师的方向符号是 $S - T$（把教师拉向学生），若混入学生错题 $S^-$ 会把教师往“会犯错”方向掰、破坏纠错信号。只有用双对 `T+/S+` 做控制变量减法，才能剥离对错差异、提纯出跨家族表达风格差，再用“改说学生方言但保留正确逻辑的教师”去教全部 `T+/S-` 错题。

- **方案设计**：
  1. **固定中等难度探针集 $\mathcal{P}$（解耦“测风格尺子”与“高难训练批”，零额外数据集）**：
     - **第一版探针集构建（一次性离线完成，严格隔离 MATH-500 / AIME2025 测试集与 S0 验真集）**：从现有 1024 题池的 `256..1023` 段中，按 **16K（16384）新增上限** 采样初始学生 $S_0$，筛出**学生正常 EOS 答对 + 现成 `pp=2.0` 教师参考（[teacher_rollouts.json](../outputs/step_1_rollout/teacher/teacher_rollouts.json)）正常 `stop` 答对**的题（**不设 0–4K 长度截断**，与 16K 正式训练分布对齐），选取 **64 题** 组成固定探针集 $\mathcal{P}$。
     - **离线预缓存教师端**：一次性对这 64 题的现成教师文本做纯 prefill，缓存其在安全层 $\ell^*$ 的完整正文 FP32 均值激活 $\phi_{T,\ell^*}(x_p, y_p^T)$ 及初始模长 $N_0 = \|d_{\text{probe}}^{(0)}\|_2$。
     - **训练中每步在线刷新（零滞后，单步额外耗时 ~30–50 秒，比旧方案提速 ~5–7×）**：主训练照常在 OpenThoughts3 高难批（32 题 × 4 条，含所有 `T+/S-` 错题，**新增 token 上限 16K**，仅屏蔽死循环复读坏样本）上跑 OPD；每步**搭在当步学生 rollout 唤醒窗口内**顺手扫一遍 64 道探针题（`n=1`，16K 上限），判分筛出本轮学生正常 EOS 答对的子集 $\mathcal{P}_k^+$（稳定留 **45–60 题**），再**搭在当步教师打分唤醒窗口内**由冻结教师纯 prefill 读取（零额外引擎切换开销）并同题配对作差：
       $$d_{\text{probe}}^{(k)} = \frac{1}{|\mathcal{P}_k^+|} \sum_{p \in \mathcal{P}_k^+} \Big(\phi_{T,\ell^*}(x_p, y_p^{(k)}) - \phi_{T,\ell^*}(x_p, y_p^T)\Big)$$
  2. **EMA 平滑 + 真正可比的范数比自衰减**：因为探针题 $x_p$、教师参考 $y_p^T$ 与读取者 $T_0$ 全程恒定，唯一变化的是学生策略 $S_{\theta_k}$，剥离了训练批难度抖动；每步刷新用 EMA（$\beta=0.85$）平滑单位化得 $v^{(k)}$，并把真实范数比乘回强度、末 20% 步归零：
     $$\alpha_k = \begin{cases} \alpha_0 \cdot \operatorname{clip}\!\left(\dfrac{\|d_{\text{ema}}^{(k)}\|_2}{N_0},\, 0,\, 1\right), & k < \lfloor 0.8 K \rfloor \\ 0, & k \ge \lfloor 0.8 K \rfloor \end{cases}$$
  3. **层位与算子筛选**：避开 `L29` 下游 10 层 MoE 级联，重点验证 `L35` 与 **`L39`（最末层 Full-Attn / `lm_head` 前残差流，零下游 MoE 扰动，线性偏移等价于 logit 偏置 $\Delta z = W_{\text{head}} v$）**，对照 `Slerp` 与 `Norm-Add`（$\alpha_0 \in \{0.02, 0.03, 0.05\}$）。
  4. **后段弱监督保护（E3）**：对照全位置 vs **前 20% Prefix-Only** / **教师低熵保护门控**（原教师笃定位关 SV）。
- **为何有效**：① 彻底解决 4K 高难训练批后期双对题枯竭与批次难度噪声；② 实现真正零滞后的 per-step on-policy 追踪，让 32 步完整的 $\|d_{\text{probe}}^{(k)}\|_2 / N_0$ 和相邻余弦成为纯净的学生演化物理量；③ 冻结教师恒定坐标系 + 预缓存把额外开销压在单步总耗时的 10% 以内。
- **核心风险与 S0 验真**：需在 S0 离线直接验证**跨难度风格迁移性**——即用 64 题探针集提出来的 $v_{\text{probe}}$，在 OpenThoughts3 难验真集（128 题）上能否与难批双对方向保持高余弦，并在**完全不依赖 CompassOPD 的客观主指标**（原版师生 `ESC(Student, Teacher)` 上升 + 全局 `RA_all` 与同题 `RA_sameQ` 上升 + 教师独立解题不掉点）上明确胜出 Vanilla。

---

### 路线二（P2 · Paper 2 §5 迁移）：冻结教师隐状态只读投影修补 Advantage（零流形破坏）

- **方案设计**：冻结教师**完全关闭 steering**，照常对 128 条学生轨迹做一次无干预打分 prefill，顺手读出深层隐状态 $h_{T,\ell^*,t}$（**不改前向、不增二次前向**），构造两种互补修补：
  1. **子方案 2A（Token 级风格投影降权）**：直接复用路线一固定探针集 $\mathcal{P}$ 动态维护的纯净风格单位方向 $\hat{v}_{\text{style}}^{(k)}$，计算每个 token 偏移强度 $s_t = |\langle h_{T,t} - \bar{\phi}_{T,\ell^*}, \hat{v}_{\text{style}}^{(k)} \rangle|$（标准化得 $\tilde{s}_t$），在优势端平滑降权：
     $$A_t^{\text{2A}} = \exp(-\gamma \cdot \tilde{s}_t) \cdot \left(\bar{\ell}_{T_0}(c(t)) - \bar{\ell}_{S_{\theta_k}}(c(t))\right)$$
  2. **子方案 2B（同题配对语义正确性投影修补，彻底免去教师参考生成）**：**修正为同题配对差分**——仅在既有答对又有答错的混合题集 $\mathcal{B}_{\text{mix}}$ 上，先题内求 `答对均值 − 答错均值` 再跨题平均，剥离题目难度和长度混杂：
     $$v_{\text{corr}}^T = \frac{1}{|\mathcal{B}_{\text{mix}}|} \sum_{i \in \mathcal{B}_{\text{mix}}} \left( \frac{1}{|\mathcal{R}_i^+|}\sum_{r\in\mathcal{R}_i^+} \bar{h}_{T,\ell^*}(x_i, y_{i,r}^S) - \frac{1}{|\mathcal{R}_i^-|}\sum_{r\in\mathcal{R}_i^-} \bar{h}_{T,\ell^*}(x_i, y_{i,r}^S) \right)$$
     对轨迹后半段（或推理段）求投影并组内标准化为 $\bar{z}_{i,k}^{\text{sv}}$，叠加到 OPD 优势：$A_{i,k,t}^{\text{2B}} = A_{i,k,t}^{\text{OPD}} + \lambda \cdot \bar{z}_{i,k}^{\text{sv}} \cdot m_{i,k}$（$m_{i,k}=1$ 全局，或 $\mathbf{1}[r_{i,k}=0]$ 专修错题）。
  3. **组合态（2A + 2B）**：$A_{i,k,t}^{\text{2A+2B}} = w_t \cdot A_{i,k,t}^{\text{OPD}} + \lambda \cdot \bar{z}_{i,k}^{\text{sv}} \cdot m_{i,k}$。
- **为何有效**：
  1. **100% 免疫教师能力损伤与 MoE 路由失稳**，冻结教师原生分布完好无损；
  2. **在词表无关的深层语义空间绕开跨家族表达壁垒**（2B），同时在 token 级过滤风格噪音权重（2A）；
  3. **极致性价比**：复用打分同一次前向，单步耗时几乎追平 Vanilla（2B 甚至完全不需要教师参考文本）。

---

## 四、下一步执行计划（最大化复用已有成果，控算力快出结论）

### 评测分层约定（降开销、提区分度）
- **探索筛选期快评**：统一使用 **MATH-100（100 题 × 1）+ AIME2025 `avg@4`（30 题 × 4 = 120 条）= 共 220 条**，在 Step 0 / 16 / 32 离线快评裸学生（开销仅为全量 980 条的 ~1/4，同时用 AIME `avg@4` 解决纯 MATH-100 贴近 90% 天花板、单 seed $\pm 3$ 题噪声过大的问题）。
- **论文定稿全评**：因为 Step 16 / 32 模型权重均已留盘，等快评锁定稳定赢过 Vanilla 的胜出方案后，再统一离线补跑 **全量 MATH-500 + AIME2025 `avg@16`** 以及 **CompassOPD 32 步主表对照**。

### 四步执行顺序（复用本地 ~90% 已有 GPU 成果）

| 步骤 | 做什么（复用什么） | 为什么做 | 为了说明什么 |
|---|---|---|---|
| **Step 1（已完成）** | 4K E0 Vanilla 32 步训练及 `MATH-100 + AIME avg@4` 快评（含 Step 32 `pp=2.0` 诊断复测）已完成归档（见 [first_attempt.md](first_attempt.md)） | 验证 4K 32 步中后期真实表现，并区分退化来自评测设置还是训练权重 | **已证伪 4K 训练上限**：Step 16 见顶（AIME `22.5%`）、Step 32 坍塌（`17.5%`，开 `pp=2.0` 仍仅 `18.3%`），确认训练与探针筛选均改回 **16K 新增上限（取消 0–4K 截断）** |
| **Step 2（已完成 · S0-v2 全 EasySteer 离线体检）** | 已完成 16K 64 题无长度限制探针集构建、`L29/L35/L39` 池化、四组筛选消融与原版师生 `ESC` / 客观 `RA-Margin` 全面扫描（[metrics.json](../outputs/step_6_summary/p0_v2/s0_v2/offline_report/metrics.json) · [esc_st_summary.json](../outputs/step_6_summary/p0_v2/s0_v2/offline_report/esc_st_summary.json)） | 零训练成本锁定真正安全有效的层位、算子、强度，并验证路线二 `2A/2B` 与四组筛选的真实表现 | **结论已完全收敛**：淘汰 `2B` 与单用 `2A`，淘汰 `L29/L39`；唯一三项客观主指标同步登顶的冠军为 **`L35 · Slerp`（$\alpha_0 \in [0.10, 0.20]$）**（师生 `ESC` 最高 `+0.0194 / strict +0.0206`，`RA_all +0.0116`，同题 `RA_sameQ +0.0013`） |
| **Step 3（直接跑 16K Steer MVP，暂不先重跑 16K Vanilla）** | ① 用 S0-v2 胜出配置直接跑 **16K 新增上限的 32 步 Steer MVP**（路线一 E1：16K 64 题探针集每步刷新 + EMA $\beta=0.85$ + 范数比自衰减；和/或路线二 R1/R2/R3），统一 `spans` / `lr=1e-6` / **16K 生成上限**，用 `MATH-100 + AIME avg@4` 快评 Step 16/32（先对照 Step 0 `84%/15.0%` 与 4K Vanilla 峰值 `88%/22.5%`、同时观察 Step 32 长度与 EOS 健康度）；② 若 S0-v2 离线显示 A/B/D 存在显著差异，补跑一组 **16 步轻量训练筛选消融**（`A. 无筛选` vs `D. 64 题探针双对`） | 把算力直接押在最核心的 Steer 增效验证上，不先耗 4–5 小时重跑 16K Vanilla；同时用 16K 完整监督 EOS，验证 Steer 在 Step 16→32 持续涨分不坍塌 | **最快验证 Steer-OPD 真实有效性与 16K EOS 稳定性**：一旦 Steer MVP 明确跑出高分且不坍塌，立刻进入 Step 4 补齐同口径 16K 基线主表 |
| **Step 4（补齐 16K 主表基线 + 全量评测 + 高失配放大）** | ① 补跑同口径 **16K E0 Vanilla 32 步** 与 **16K CompassOPD 32 步**，并对赢家与基线补全量 **MATH-500 + AIME `avg@16`** 以及精准消融（E2 动态 vs 静态、E3 前 20% 前缀/低熵保护、离线 LoRA-SFT 热身 + OOD 留存）；② 切入**高失配主战场（Qwen3.5 思考模式教师 → Qwen3 非思考学生）**，按需扩展至 `Granite` / `OLMo` 真跨家族学生 | 等 Steer 方向确认有效后再集中补齐论文主表基线和全量评测，避免无效基线空耗；同时向高失配跨模式/真跨家族战场放大增益 | 补齐论文完整可发表主表，证明在线隐空间教师适配在 16K 完整推理与跨模式/跨家族失配场景下稳定优于 Vanilla、SFT 热身与 CompassOPD |

---

## 五、后续按需解锁的高阶扩展（仅在 Step 3 跑出正信号后启用）

- **突破全局 Rank-1 上限（路线一）**：窗口跨题差分 SVD 低秩主子空间（`PreSO` `2610.14001`）、风格与正向恢复方向正交双向量（`ACSD` `2609.38342` + `2610.37517`）、输入自适应仿射映射（`WAQS` `2610.24367`）、单教师早退层自参考对比。
- **过程级细粒度投影（路线二）**：将 2B 轨迹均值细化为逐推理段增量投影 $\Delta z_k = z_k - z_{k-1}$，配合 `SV-Explore`（全错组升温探索）与后段弱监督衰减。
- **正交 OPD 损失与跨词表组合**：`DIAL-OPD` / `FUW` 选词加权、`Bernoulli OPD` / `DrOPD` 修补 RKL 高置信抑制、`VOPD` / `SD-OPD` 对照、`TA-OPSD` 终止修复、`ESCD` 跨词表一步字节补全（用于低词表重合度的 `Granite` / `OLMo`）。

# V6 · Contrastive Steer-OPD（CS-OPD）基于学生正误对比的错答蒸馏与支持域对齐

**主方案（原第 6.1 节最简方案 · CS-OPD Negative）：仅在可判分的学生错答上做 OPD 更新，并用批内同题学生正误表征差将冻结教师 L35 隐藏状态向错答侧微调（5% 相对扰动），使教师分布对齐到学生失败模式的局部可达支持域。**

原“全轨迹保留 + LOO 逐片段二值符号筛选”方案在首轮 24 步正式实验上虽显著改善了停机与长度健康度，但受限于单 span 投影差分信噪比偏低与保留原分母导致的有效步长缩水，准确率未超过 Vanilla OPD，现降级为第 4 节的**待改进方案**保留。

> **实验状态**　本文已包含 `tpass` 题库（全文提取 SV）下完整的快速消融（B/C/D 三组，`step 2, lr=1e-5`）与 24 步正式实验（Vanilla、V5、V5.1、V6 主方案 6.1C、V6 待改进二值筛选方案，`step 24, lr=1e-6`）实测结果；汇总见 [v5_v6_tpass_fullpool_summary.md](../outputs/step_6_summary/dapo_v1/v5_v6_tpass_fullpool_summary.md)。

---

## 1. 研究动机：为什么聚焦错答并向错答侧微调教师？

[研究动机](motivation.md)中有 48 道题同时具备学生正答（$S^+$）、学生错答（$S^-$）和教师正答（$T^+$）。在每道题上，教师读取师生两份正答时的表征夹角，都大于它读取学生正答与错答时的夹角。这揭示了标准 OPD 的两个核心摩擦：

1. **正答上的无差别 OPD 容易变成风格模仿与梯度稀释。** 师生可以用不同方式做对同一道题；当学生已经答对时，原 OPD 优势 $A_b = \overline{\log \pi_T}_b - \overline{\log \pi_{S,\mathrm{old}}}_b$ 仍大量非零，其中混杂着排版、措辞、篇幅和等价解法偏好。把大量梯度花在 $S^+$ 上既稀释了真正需要纠错的错题信号，也可能压低学生已经掌握的正确解法。
2. **错答上存在“教师分布不可达”的局部断层。** 在学生走偏的错答上下文中，冻结教师的原始输出分布与当前学生策略相距较远；若反过来沿正答方向推教师（使教师更偏向 $S^+$），会进一步拉大支持域失配。相反，沿学生批内“错答减正答”的方向对教师 L35 表征施加小幅微扰（约 5% 相对范数），相当于将教师轻拉向学生失败轨迹所在的局部表征支持域，使教师在学生出错处给出的纠偏信号更平滑、更易被当前学生吸收。

| 维度 | 直接做 Vanilla OPD（全轨迹） | 只学错答（Wrong-only, $\alpha=0$） | **V6 主方案：CS-OPD Negative（错答 + 教师向 $S^-$ 微调）** | 反向对照：CS-OPD Positive（错答 + 教师向 $S^+$ 微调） |
|---|---|---|---|---|
| 训练轨迹 | 全部轨迹（含 $S^+$ 与未判分） | 仅可判分错答 $S^-$ | **仅可判分错答 $S^-$** | 仅可判分错答 $S^-$ |
| 教师隐藏状态 | 原教师（不注入） | 原教师（不注入） | **$h'_C = h + \alpha r_k$（向错答支持域对齐）** | $h'_D = h - \alpha r_k$（向正答侧拉远） |
| 核心作用 | 全量蒸馏基准 | 去掉正答风格噪声，集中纠错 | **集中纠错 + 缓解错答上下文的师生分布断层** | 方向消融反证 |

### 1.1 理论辨析：为什么 $h + \alpha(u_{S^-,T} - u_{S^+,T})$ 不是“把学生往错误方向推”？

直观上容易把 $h + \alpha(u_{S^-,T} - u_{S^+,T})$ 误解为“沿错答方向注入，会不会把教师变蠢、或把学生往错误方向推？”这种担心往往源于**同模型自引导（self-steering / CAA）论文的直觉迁移**，但在本文的跨家族 OPD 设定下，空间与作用机制完全不同：

1. **向量提取空间不同（教师读学生轨迹 vs 学生自身表征）**：传统自引导方法是在**生成模型自身**的隐藏空间里提取 $u_{S^-,S} - u_{S^+,S}$ 并在生成时注入自身，因此确实会直接把生成模型推向错误模式。本文的 $r_k = \overline{u_{S^-,T} - u_{S^+,T}}$ 是由**冻结教师**读取学生轨迹在教师 L35 空间中提取的，既不来自学生隐藏层，也不注入学生采样或学生权重。
2. **跨家族几何尺度的本质差异（见 [motivation.md](motivation.md)）**：在 Qwen3.5-35B-A3B 教 Qwen3-4B 的跨家族场景中，48/48 道题均满足师生正答差异远大于学生正误差异（全文逐题中位数 $\angle(S^+, T^+) = 21.02^\circ$、$\angle(S^-, T^+) = 21.65^\circ$，而 $\angle(S^+, S^-) = 7.31^\circ$，$R_q$ 中位数 $2.91$；整体原型夹角更是 $17.85^\circ$ vs $1.81^\circ$）。在教师表征空间里，$S^+$ 与 $S^-$ 紧挨在同一侧，而教师自身分布 $T^+$ 远在另一端。
3. **作用环节是“教师给已采样错答打分”，而非“教师生成错解让学生模仿”**：教师在这里并不生成任何回答，而是在读入学生已经走偏的错答前缀后，输出逐 token 评分 $\log \pi_{T'}(y_t \mid x, y_{<t})$ 来构造 OPD 优势 $A_b = \overline{\log \pi_{T'}}_b - \overline{\log \pi_{S,\mathrm{old}}}_b$。对教师 L35 施加仅 5% 相对范数的 $+\alpha r_k$，并不是让 35B 教师“学会犯错”，而是将其打分视角向学生失败前缀所在的局部上下文支持域轻度校准；相反，若注入 $-\alpha r_k$（D 组），反而把教师从学生错答前缀处进一步推离，导致快测中 D 组全面落后于 C 组（`56.73%` vs `58.78%`）。

**需要保留的可证伪疑问（供审稿与后续诊断）**：即便厘清上述区别，仍需用实证回答一个更细的机制问题——在学生错答 $y \in S^-$ 的打分过程中，$h + \alpha r_k$ 究竟是**主要抬高了非核心/风格位置上的教师评分（从而减少无关惩罚、同时保留关键数学错误处的尖锐负优势）**，还是**对关键错误位置也同步做了“软化/降噪式”的惩罚阻尼**？这一疑问可通过第 3.2 节第 4 项的分叉评分诊断直接量化检验，而无需停留在口头争论。

---

## 2. V6 主方案：Wrong-only CS-OPD Negative

沿用 `tpass` 全文版配置（`data/opd/dapo_tpass_n12384_all_train_v1`，每步 32 题，当前学生 `Qwen3-4B` 每题采样 4 条共 128 条，`mask_repetitive_suffix = true`，`presence_penalty = 0.0`）。教师为冻结的 `Qwen3.5-35B-A3B`，在 **L35** 提取并注入全文表征。

### 2.1 批内判分与可配对题集

1. **三态判分。** 对每条学生 rollout 检查停机状态与最终 `\boxed{...}` 答案解析：
   - 正常 EOS 结束、无重复停止、且答案可解析并验证正确，记为正答 $S^+$；
   - 正常 EOS 结束、无重复停止、且答案可解析并验证错误，记为错答 $S^-$；
   - 长度截断、重复停止、缺少答案框或解析/判分异常的轨迹记为 `invalid`，不用于估计方向，也不进入主方案的错答损失。
2. **可配对题集 $\mathcal M_k$。** 第 $k$ 步中同时包含至少一条 $S^+$ 与至少一条 $S^-$ 的题目构成 $\mathcal M_k$。

### 2.2 教师 L35 全文对比方向与微扰注入

每步先关闭注入，用冻结教师在 L35 读取可配对题目的学生正误全文（去掉提示词和末尾 EOS）。先在每条回答内部做全 token 均值，再对同题同类轨迹等权平均，得到 $u_{S^+,T}(j)$ 和 $u_{S^-,T}(j)$。定义批内原始均值差方向：

$$
r_k = \frac{1}{|\mathcal M_k|} \sum_{j \in \mathcal M_k} \bigl(u_{S^-,T}(j) - u_{S^+,T}(j)\bigr).
$$

在给错答重新打分时，在教师 L35 预测下一 token 的隐藏状态上施加固定系数 $\alpha > 0$ 的加法微扰（正反向消融仅翻转符号）：

$$
\boxed{h'_C = h + \alpha r_k} \quad (\text{V6 主方案 · CS-OPD Negative}),
\qquad
h'_D = h - \alpha r_k \quad (\text{反向对照 · CS-OPD Positive}).
$$

- **系数 $\alpha$ 标定规则**：在 Step 1 上实测未注入教师隐藏状态平均范数 $\|h\|$ 与 $\|r_k\|$，令相对扰动 $\alpha \|r_k\| / \|h\| \approx 5\%$ 固定 $\alpha$，全程保持常数不随步数漂移。本次 `tpass` 实测 Step 1 上 $|\mathcal M_1|=16$、$\|r_1\|=0.400551$、$\overline{\|h\|}=11.2084$，标定得 **$\alpha = 1.4$**（Step 1 实测相对扰动 `5.01%`）。
- **四条全错题与退化回退**：四条全错的题目同样使用本批其他可配对题估计的 $r_k$ 重新打分；若整批 $|\mathcal M_k|=0$ 或 $\|r_k\|$ 接近零，自动回退到未注入教师（B 组）。

### 2.3 仅错答 OPD 损失与分母约定

沿用现有 [CompassOPD 文本片段对齐](../src/steer_opd/training/losses.py#L125)，用微扰后教师给出的对数概率 $\pi_{T'}$ 计算片段优势：

$$
A_b = \overline{\log \pi_{T'}}_b - \overline{\log \pi_{S,\mathrm{old}}}_b.
$$

仅保留可判分错答 $S^-$ 的有效位置集合 $\mathcal V_{S^-}$（同时受原有对齐掩码与 `mask_repetitive_suffix` 约束），损失分母**只计有效错答 token 数**：

$$
\mathcal L_{\mathrm{CS\text{-}Neg}}
= -\frac{1}{|\mathcal V_{S^-}|}\sum_{t \in \mathcal V_{S^-}}
\operatorname{stopgrad}\!\bigl(A_{b(t)}\bigr)\log\pi_\theta(y_t \mid x, y_{<t}).
$$

- 正答 $S^+$ 仅在估计 $r_k$ 时读取教师表征，不参与学生梯度更新；若全批无有效错答则跳过该步优化器更新。

### 2.4 消融矩阵设计（原 6.1 节 A/B/C/D）

| 组别 | 参与学生更新的轨迹 | 教师 L35 打分方式 | 检验目的 |
|---|---|---|---|
| A · Vanilla OPD | 原训练掩码下的全部轨迹 | 原教师（$\alpha=0$） | 全量蒸馏基线 |
| B · Wrong-only OPD | 仅可判分错答 $S^-$ | 原教师（$\alpha=0$） | 检验“只学错答”本身的净效应 |
| **C · CS-OPD Negative（主方案）** | **仅可判分错答 $S^-$** | **$h'_C = h + 1.4 r_k$** | **检验向错答支持域对齐的增益（对比 B、A）** |
| D · CS-OPD Positive | 仅可判分错答 $S^-$ | $h'_D = h - 1.4 r_k$ | 方向反证（C vs D 仅翻转符号） |

---

## 3. 实验验证结果与分析

评测统一在裸学生模型上运行 [eval_quick_suite.py](../scripts/eval_quick_suite.py)：`MATH-500 (500×1)` + `AIME2025 avg@4 (30×4=120)`，`presence_penalty = 0.0`。停机三元组 `s/l/r` 为 `normal_stops / length_stops / repetition_stops`。

### 3.1 快速消融与正式 24 步核心结论（完整指标见第 6 节总表）

- **快速消融方向检验明确（`step 2, lr=1e-5`）**：在完全相同的错答集合、掩码、分母与 5% 扰动幅度（$\alpha=1.4$）下，**C 组（`h'+1.4 r_k`）在 MATH-500（`88.40%` vs `86.80%`）、AIME2025（`29.17%` vs `26.67%`）和双基准均值（`58.78%` vs `56.73%`）上全面击败 D 组（`h'-1.4 r_k`）**，且双基准均值及难题 AIME2025 均超过不干预的 B 组（`58.65%`），选定 C 组进入 24 步正式训练。
- **正式 24 步表现领先（`step 24, lr=1e-6`）**：**V6 主方案 6.1C（正式 #4）**取得全部 5 组正式实验**最高双基准均值 `59.52%`**（`MATH-500 88.20%` 第一、`AIME2025 30.83%` 第二，超 Vanilla `+3.22 pp`）；全程训练诊断为 `grad_norm` 均值 `0.981`、`mixed_q` 均值 `12.9/32`、`rel_perturb` 均值 `4.36%`、`wrong_only` 轨迹从 `51` 降至 `24/128`（均值 `42.9`）。

### 3.2 主方案的已知局限与下一步验证项

1. **补跑 B 组（Wrong-only, $\alpha=0$）24 步正式实验**：精确拆出 `+3.22 pp` 总增益中“仅学错答”与“$+1.4 r_k$ 教师支持域对齐”各自的净贡献。
2. **长程训练下的样本缩水与长度控制**：正式 24 步中 `wrong_only` 轨迹已从 Step 1 的 `51/128` 降至 Step 24 的 `24/128`，且 AIME2025 均长（`7937 tok`）与截断数（`33/120`）偏高、`grad_norm` 较高（`0.981`）。若扩展至更长步数（如 48–100 步），建议评估在主方案中加入轻量 $S^+$ 锚定项（如小权重正答 KL 锚定或低置信度正答保留）以防止策略漂移与长度膨胀。
3. **验证 LOO 方向替代批内方向**：在 C 组中另行对照排除本题的 $r_{k,-q}$，确认性能收益不依赖本题标签自相关。
4. **量化教师打分机制（回应第 1.1 节疑问）**：在[28 个数学分叉](../outputs/step_6_summary/dapo_v1/sphvmf_forks/decisions.csv)与风格改写位置上，对比原教师、$h + 1.4 r_k$（C 组）与 $h - 1.4 r_k$（D 组）对正确/错误续写的对数概率差 $\log \pi_{T'}(y^+\mid c) - \log \pi_{T'}(y^-\mid c)$ 及风格位置 $|A_b|$ 的变化，明确 C 组收益究竟来自“保留关键纠错同时压低无关风格惩罚”，还是“对极端负优势的整体软化阻尼”。

---

## 4. 待改进方案：基于 LOO 投影差分的逐片段二值筛选（原主方案保留）

本节保留原“正答和错答都学、按 span 级表征移动与优势符号一致性做二值置零”的细粒度筛选设想。该方案理论目标更细（不篡改教师分布、同时保护正答有效推理与错答正确前缀），但首轮实测表明其受限于**全轨迹方向到单 span 差分的信噪比不足**与**有效更新量缩水**，列为待改进方案。

### 4.1 设计思路与四象限问题

先将**整条回答的结果**和**当前片段的反馈**分开：$S^+$、$S^-$ 由最终答案判定；正反馈表示教师相对于学生更支持已采样的写法，负反馈表示更不支持。

| 学生最终结果 | 当前 OPD 反馈 | 值得保留的可能情形 | 需要防范的可能情形 |
|---|---|---|---|
| $S^+$ 答对 | 正反馈 | 鼓励关键代换或复查 | 反复强化教师偏好的格式 |
| $S^+$ 答对 | 负反馈 | 抑制后来才被纠正的算错步骤 | 压低学生已经掌握的等价解法 |
| $S^-$ 答错 | 正反馈 | 保留出错前正确的列式 | 强化错误路径中的惯用措辞 |
| $S^-$ 答错 | 负反馈 | 抑制导致失败的计算错误 | 连同正确的中间步骤一起惩罚 |

### 4.2 逐片段筛选公式与 LOO 计算流程

1. **留一题（LOO）成功方向**：在同批可配对题集 $\mathcal M_k$ 上，令 $N(x)=x/\|x\|$，为每道题 $q$ 构造排除本题的单位成功方向：
   $$
   d_j = N(u_{S^+,T}(j)) - N(u_{S^-,T}(j)),
   \qquad
   v_{k,-q} = N\!\left(\sum_{j \in \mathcal M_k \setminus \{q\}} d_j\right).
   $$
   无其他可配对题或方向退化时，本题回退至原 OPD 并单独记录。
2. **片段边界投影变化与二值掩码**：冻结教师保持零注入（$\alpha=0$）。对覆盖教师回答位置 $[l, r)$ 的对齐片段 $b$，计算读入前后沿 $v_{k,-q}$ 的投影变化与二值掩码：
   $$
   s(h) = N(h)^\top v_{k,-q},
   \qquad
   \Delta s_b = s(h_{r-1}) - s(h_{l-1}),
   $$
   $$
   m_b = \mathbf{1}\!\left\{\operatorname{sign}(A_b)\,\Delta s_b > \tau\right\},
   \qquad
   A_b^{\mathrm{CS}} = \operatorname{stopgrad}(m_b A_b).
   $$
   仅允许保留或置零原优势，不反转符号、不放大系数；首片段（无回答内前态）与 EOS 若原掩码有效则沿用原 OPD。
3. **固定分母损失**：在原有效集合 $\mathcal V$（含全部 $S^+$、$S^-$ 及未判分轨迹）上只将被屏蔽位置优势置零，分母仍计 $|\mathcal V|$：
   $$
   \mathcal L_{\mathrm{CS}} = -\frac{1}{|\mathcal V|}\sum_{t \in \mathcal V} A_{b(t)}^{\mathrm{CS}} \log \pi_\theta(y_t \mid x, y_{<t}).
   $$
4. **直觉示例（正答三次选择与错答余数分叉）**：
   - 正答中若先写错余数后复查改对，理想情况下写错步（负反馈 + 向错答移动）保留惩罚、改对步（正反馈 + 向正答移动）保留鼓励、纯换行差异（$|\Delta s_b| \le \tau$）被置零。
   - [第 13 题分叉记录](../outputs/step_6_summary/dapo_v1/sphvmf_forks/decisions.csv)中，学生将余数 `395` 误写为 `401`，首数字 `4` 的原教师/学生 log 概率分别为 `-2.876 / -0.391`（$A_b \approx -2.485$）；若读完 `4` 后 $\Delta s_b < -\tau$ 则保留该惩罚，否则置零。

### 4.3 首轮 24 步实测结果与瓶颈诊断

- **独立 32×4 阈值标定**（[build_v6_cs_opd_calib.py](../scripts/build_v6_cs_opd_calib.py) → [tau_calib.json](../outputs/step_6_summary/dapo_v1/v6_cs_opd_tau_calib32/tau_calib.json)，取自与 `tpass` 零重合的 `dapo_probe_n1024_v1` 前 32 题，11 道 mixed 题、322,943 个有效 span）：
  - 标定得固定阈值 $\tau = p_{25}(|\Delta s_b|) = \mathbf{0.00821618}$。
  - **关键信号诊断**：$\tau=0$ 时总保留率仅为 **`49.81%`**（$S^+$ `49.58%`、$S^-$ `49.67%`、未判分 `50.41%`），几乎等于随机抛硬币的 `50%`；$\tau=p_{25}$ 时总保留率为 **`37.55%`**（几乎等于 $0.5 \times 0.75 = 37.5\%$）。
- **正式 24 步实测**（[config](../configs/opd/dapo_tpass_formal_v6_cs_opd_loo_fullpool_step24_lr1e6_maskrep.json) → [summary.json](../outputs/step_5_eval/math500_suite/dapo_tpass_formal_v6_cs_opd_loo_fullpool_lr1e6_step24/summary.json)）：
  - 工程运行完全稳定：`mixed_q` 均值 `13.38/32`（`min=8, max=19`），`fallback=0`，平均非零保留率 `39.89%`（$S^+$ `40.75%`、$S^-$ `40.32%`、未判分 `36.31%`）。
  - **正面特征**：取得全部 5 组正式实验中**最短推理长度与最高正常停机率**（`MATH-500` `486/500 = 97.2%` 正常停机、均长 `1350 tok`；`AIME2025` `94/120 = 78.3%` 正常停机、均长 `5635 tok`，比 Vanilla 分别短 13% / 27%）。
  - **两大核心瓶颈**：
    1. **跨粒度信噪比不足**：全轨迹均值方向在整条轨迹上把正答排在错答前面的留一题胜率本就有限（下表 4.4 为 `32/48 = 66.7%`，控长度后 `24/40, p=0.201`），直接用于单 span 差分 $\Delta s_b = s(h_{r-1}) - s(h_{l-1})$ 时噪声主导，导致与 $A_b$ 的符号一致性接近 50%。
    2. **保留原分母导致有效更新量打 4 折**：约 60% token 优势归零但分母不变，`grad_norm` 均值跌至 `0.513`（Vanilla `0.771`，主方案 6.1C `0.981`），在 `lr=1e-6`、24 步下明显推进不足，最终准确率停留在 `MATH-500 87.00% / AIME2025 25.00%`（双基准 `56.00%`）。

### 4.4 已有离线表征证据（保留作改进基线）

1. **48 题整条轨迹排序能力**（[复算脚本](../outputs/step_6_summary/dapo_v1/sphvmf_credit_check/check.py) · [统计汇总](../outputs/step_6_summary/dapo_v1/sphvmf_credit_check/summary.json)）：

   | 排序依据 | 前 512 个教师 token | 全文 |
   |---|---:|---:|
   | 谁更靠近同题教师正答 | 24/48 | 28/48 |
   | 每次留出一题，用其余 47 题估计方向 | 17/48 | **32/48** ($p=0.031$) |
   | 每题只取长度接近（比值 $\le 1.5$）的正误对，再留一题 | 17/40 | 24/40 ($p=0.201$) |

2. **分批包含本题 vs 排除本题（LOO）对比**（48 题按 4 批各 32 题模拟，[base_means.pt](../outputs/step_6_summary/dapo_v1/sphvmf_centroids/base_means.pt)）：

   | 全文方向 | 第 1 批 | 第 2 批 | 第 3 批 | 第 4 批 | 合计 |
   |---|---:|---:|---:|---:|---:|
   | 计算方向时包含本题 | 13/14 | 7/7 | 11/14 | 12/13 | 43/48 |
   | 计算方向时排除本题 | 7/14 | 7/7 | 9/14 | 8/13 | **31/48** |

3. **答案框范围检查**：48 题的 186 条有效回答中，119 条含多个答案框，111 条在结尾前已出现与最终答案框相同文本；截到第一个 `\boxed` 前的正文字符比例中位数为 `98.7%`。

### 4.5 后续改进方向与必做对照

若后续重新推进本方案，需按以下优先级逐项排雷：
1. **先过“等保留率随机筛选”门槛**：在同等保留率（~40%）和放大后的学习率（如 `2e-6`–`2.5e-6`，或 48–60 步对齐有效梯度量）下，直接对照 `CS-OPD 筛选` vs `同类同符号随机筛选` vs `按最终结果符号筛选（正答仅保留正反馈、错答仅保留负反馈）` vs `旧版连续加权` $w_b = 1 + \lambda[\operatorname{sign}(A_b)\Delta s_b]_+$；同时检验 $\tau=0$、$p_{10}$、$p_{25}$。
2. **提升局部信用分配信噪比**：把单 span 差分改为**滑窗/步骤级（sentence/paragraph 或 $W$-token 窗口）投影差分**，或检验“第一个 `\boxed` 前提取”与“非单层/探针式多维方向”，避免用全局一维方向硬做单 token 差分。
3. **离线分叉与排版对照检验**：在[受控排版与计算对照](../outputs/step_6_summary/dapo_v1/style_holdout/protocol.md)与[28 个数学分叉](../outputs/step_6_summary/dapo_v1/sphvmf_forks/analysis.md)上直接检查排版片段与关键计算错误片段的保留率差及 $D_q = \Delta s(c, y^+) - \Delta s(c, y^-)$ 胜率；若筛掉排版的同时等比例筛掉关键错误，则需更换信号构造方式。

---

## 5. 与已有方法的关系

详见 [V6 相关工作](相关工作.md#v6-相关工作)。

- [V5](steer_opd_sphVMF_改进V5.md)（及 V5.1）比较**师生正答**并在球面上旋转教师隐藏状态（全轨迹训练）；**V6 主方案（CS-OPD Negative）**比较**学生自身正误轨迹**，仅训练可判分错答并将教师表征向错答侧微调 5% 以做支持域对齐（对应 ACSD、OGLS-SD、SR-OPD 一线）。
- 第 4 节的**待改进二值筛选方案**对应 R²-OPD、GRPD（[第 4.4 节](https://arxiv.org/pdf/2608.24696v4#page=8)按轨迹级组内优势符号筛选教师反馈）、SSA、Lightning OPD 2.0、SHEAR 与 Hindsight Self-Distillation（[第 3.1 节](https://arxiv.org/pdf/2606.15576v1#page=3)）一线，尝试将轨迹级筛选细化到片段级，但受限于单 span 投影差分的信噪比，留待后续改进。

---

## 6. 全部实验结果汇总表（`tpass` 全文提取，共 8 组）

### 6.1 5 组正式实验汇总（`step 24`, `lr=1e-6`, `tpass`, 全文提取）

| 序号 | 实验 | MATH-500 (`s/l/r`, mean tok) | AIME2025 avg@4 (`s/l/r`, mean tok) | 双基准均值 | 相对 Vanilla | 评测文件 |
|---|---|---:|---:|---:|---:|---|
| 正式 #1 | `tpass Vanilla OPD` | `438/500 (87.60%)` (`470/13/17`, `1555`) | `30/120 (25.00%)` (`69/31/20`, `7673`) | `56.30%` | `0.00 pp` | [outputs/step_5_eval/math500_suite/dapo_tpass_formal_vanilla_lr1e6_step24/summary.json](../outputs/step_5_eval/math500_suite/dapo_tpass_formal_vanilla_lr1e6_step24/summary.json) |
| 正式 #2 | `V5 sphVMF-LDA FullPool (α=0.35)` | `440/500 (88.00%)` (`472/14/14`, `1549`) | `29/120 (24.17%)` (`72/21/27`, `7226`) | `56.08%` | `-0.22 pp` | [outputs/step_5_eval/math500_suite/dapo_tpass_formal_sphvmf_lda_axis_l35_a035_fullpool_lr1e6_step24/summary.json](../outputs/step_5_eval/math500_suite/dapo_tpass_formal_sphvmf_lda_axis_l35_a035_fullpool_lr1e6_step24/summary.json) |
| 正式 #3 | `V5.1 全文投影改进 (α=0.35)` | `436/500 (87.20%)` (`470/19/11`, `1661`) | **`38/120 (31.67%)`** (`73/27/20`, `7067`) | `59.43%` | **`+3.13 pp`** | [outputs/step_5_eval/math500_suite/dapo_tpass_formal_v51_sphvmf_lda_proj_axis_l35_a035_fullpool_lr1e6_step24/summary.json](../outputs/step_5_eval/math500_suite/dapo_tpass_formal_v51_sphvmf_lda_proj_axis_l35_a035_fullpool_lr1e6_step24/summary.json) |
| 正式 #4 | **`V6 主方案 · 6.1C CS-OPD Negative (α=1.4)`** | **`441/500 (88.20%)`** (`468/15/17`, `1662`) | `37/120 (30.83%)` (`67/33/20`, `7937`) | **`59.52%`** | **`+3.22 pp`** | [outputs/step_5_eval/math500_suite/dapo_tpass_formal_v6_61C_cs_neg_a140_lr1e6_step24/summary.json](../outputs/step_5_eval/math500_suite/dapo_tpass_formal_v6_61C_cs_neg_a140_lr1e6_step24/summary.json) |
| 正式 #5 | `V6 待改进 · CS-OPD (LOO 二值过滤, τ=0.008216)` | `435/500 (87.00%)` (**`486/8/6`**, **`1350`**) | `30/120 (25.00%)` (**`94/14/12`**, **`5635`**) | `56.00%` | `-0.30 pp` | [outputs/step_5_eval/math500_suite/dapo_tpass_formal_v6_cs_opd_loo_fullpool_lr1e6_step24/summary.json](../outputs/step_5_eval/math500_suite/dapo_tpass_formal_v6_cs_opd_loo_fullpool_lr1e6_step24/summary.json) |

### 6.2 3 组快速消融汇总（V6 6.1 B/C/D，`step 2`, `lr=1e-5`, `tpass`, 全文提取）

| 序号 | 实验 | MATH-500 (`s/l/r`, mean tok) | AIME2025 avg@4 (`s/l/r`, mean tok) | 双基准均值 | 评测文件 |
|---|---|---:|---:|---:|---|
| 快测 #1 | `6.1B Wrong-only OPD (α=0)` | **`449/500 (89.80%)`** (`469/17/14`, `1908`) | `33/120 (27.50%)` (`62/33/25`, `8658`) | `58.65%` | [outputs/step_5_eval/math500_suite/dapo_tpass_quick_v6_61B_wrong_only_step2/summary.json](../outputs/step_5_eval/math500_suite/dapo_tpass_quick_v6_61B_wrong_only_step2/summary.json) |
| 快测 #2 | **`6.1C CS-OPD Negative (h'+1.4 r_k)`（胜者）** | `442/500 (88.40%)` (`457/29/14`, `2133`) | **`35/120 (29.17%)`** (`63/35/22`, `8970`) | **`58.78%`** | [outputs/step_5_eval/math500_suite/dapo_tpass_quick_v6_61C_cs_neg_a140_step2/summary.json](../outputs/step_5_eval/math500_suite/dapo_tpass_quick_v6_61C_cs_neg_a140_step2/summary.json) |
| 快测 #3 | `6.1D CS-OPD Positive (h'-1.4 r_k)` | `434/500 (86.80%)` (`470/18/12`, `1681`) | `32/120 (26.67%)` (`61/29/30`, `7823`) | `56.73%` | [outputs/step_5_eval/math500_suite/dapo_tpass_quick_v6_61D_cs_pos_a140_step2/summary.json](../outputs/step_5_eval/math500_suite/dapo_tpass_quick_v6_61D_cs_pos_a140_step2/summary.json) |

# V6.1 · Sample-Routed Spherical CS-OPD（正答 GRPO 分流 + 错答球面引导 OPD）

> **更新日期**：2026-12-15  
> **核心定位**：针对 V6（`6.1C · CS-OPD Negative`）在 64 步长训中暴露的三大退化放大器，提出 **V6.1**：
> 1. **样本分流（SRPO 机制）**：正答 $S^+$ 走 **Dr.GRPO**（纯学生自身奖励强化，零跨家族风格冲突，同时锚定正常收尾），错答 $S^-$ 走 **微扰教师 OPD**，`invalid` 以 $r=0$ 参与同题 GRPO 均值但不进入梯度；
> 2. **保范数球面引导（严格遵循原论文 *Spherical Steering*, `arXiv:2602.08169` + 动态估计 $\kappa$）**：用**同题配对滑动队列（Ring Buffer）**稳定估计原型 $(u_+, u_-)$ 与集中度 $\kappa$（1D-LDA 实测估计），直接沿原论文的 **vMF 置信度门控 + 朝目标原型 $u_-$ 的 SLERP 测地线旋转**替代原版 V6 固定 $\alpha=1.4$ 的未归一化加法；
> 3. **稳健归一化与 8K 训练上限**：引入分母下限保护 $N_{\text{ref}}$、将重复检测周期扩至 `1–512`、将 OPD **训练生成上限缩减至 `8,192` token（评测保持 `16,384`）**。
>
> **旧版去留**：原 [V6 第 4 节](steer_opd_CS_OPD_改进V6.md#4-待改进方案基于-loo-投影差分的逐片段二值筛选原主方案保留)的“LOO 单 span 投影差分二值筛选”方案已实测证伪（$\tau=0$ 保留率 `49.81%` 接近随机，有效梯度缩水且准确率落后 Vanilla），在 V6.1 中**正式废弃**，仅保留其“单位原型求差”口径与离线分叉/标定诊断工具。

---

## 方案总览示意图

![V6.1 Sample-Routed Spherical CS-OPD 单步训练流程、冻结教师 L35 球面旋转几何与离线实测门控/队列稳定性](figures/v61_pipeline.png)

**图 1　V6.1 方案总览。** (a) 单步训练与 SRPO 三路分流：$S^+$ 走 Dr.GRPO 正优势强化（零跨家族教师风格冲突），$S^-$ 走球面引导教师 OPD，`invalid` 仅以 $r=0$ 参与同题 $\bar{r}_q$ 抬高 $S^+$、自身 mask 置零且严禁估方向；底部采用分母下限 $N_{\text{ref}}$ 防止稀疏批梯度爆炸。(b) 同题 FIFO 滑动队列（$W=32$）+ 动态 1D-LDA $\kappa$ + 原论文 *Spherical Steering*（`arXiv:2602.08169`）保范数 proto-SLERP，仅在 $S^+$ 侧（$\Delta > 0$）朝 $u_-$ 旋转、$S^-$ 侧落入死区防过推。(c) 仓库已有 L35 缓存上的离线实测门控曲线与窗口容量 $W$ 稳定性对比。[绘图脚本](../scripts/analysis/v61_pipeline_figure.py)

---

## 1. 问题复盘：为什么原版 V6 在 24→64 步崩得比 Vanilla 更狠？

据 [主实验记录.md](主实验记录.md) 与 [v6_wrong_grad_64.json](../outputs/step_6_summary/dapo_main/v6_wrong_grad_64.json)，三组（Vanilla、V5.1、V6）在 24→64 步均出现共性长循环退化，但 V6 相对同一步 Vanilla 额外多掉了 `7.78 pp`（`35.07%` vs `42.85%`），直接由四个算法放大器造成：

1. **Wrong-only 后期样本枯竭与单条绑架梯度**：损失仅按有效错答 token 数归一化。当有效错答从前期 40–50 条缩水到后期 1–3 条时，裁剪前梯度范数中位数从 `0.94`（$\ge 10$ 条）飙升至 `2.79`（`4–9` 条）和 `4.76`（`1–3` 条）；第 46 步与第 63 步各仅剩 1 条错答（`738` / `1,459` tok），裁剪前梯度范数高达 `9.28` 和 `9.34`。即使有 `grad_clip=1.0`，单条样本仍完全主导了整步更新方向。
2. **缺少 $S^+$ 锚定 + `invalid` 免死金牌效应**：原 V6 丢弃全部 $S^+$ 梯度，模型缺少维持“已掌握正确推理 + 按时打 EOS”的正向锚定；同时正常答错被重罚，而陷入复读一直触顶变成 `invalid` 反而 `loss=0`，形成生存偏差，加速长循环蔓延。
3. **固定 $\alpha=1.4$ 乘未归一化 $r_k$ 导致后期注入失控**：逐题正误差异方差远大于多题平均（[motivation.md](motivation.md#32-先逐题计算再看分布) 逐题中位数 `7.31°` vs 48 题原型 `1.81°`）。当后期可配对题数 $|\mathcal{M}_k|$ 从 16 跌到 1–2 道时，$\|r_k\|$ 随 $1/\sqrt{|\mathcal{M}_k|}$ 放大，固定 $\alpha=1.4$ 使实际相对扰动从前 24 步均值 `4.36%` 飙升至第 35/40 步的 `18.3%`、第 49/58 步的 `21%–24%` 及**第 59 步的 `66.41%`**，且加法不保范数。
4. **16K 上限与 1–64 周期检测漏放长循环**：在线检测漏掉周期中位数约 `143` token 的长循环；16K 允许循环白白多复制上万 token，而教师在重复第 8 遍时给复读段的条件概率高达 `95.77%`（[主实验记录.md](主实验记录.md#L237-L248)）。

### V6 与 V6.1 核心变更对照

| 维度 | 原版 V6（6.1C · CS-OPD Negative） | **V6.1（Sample-Routed Spherical CS-OPD）** |
|---|---|---|
| 正答 $S^+$ 处理 | 仅估 $r_k$，不产生梯度 | **走 Dr.GRPO 正优势强化**（不追教师风格，锚定正确路径与 EOS） |
| 错答 $S^-$ 处理 | 微扰教师 OPD（仅 $S^-$ 进分母） | **球面引导教师 OPD**（与 $S^+$ 共用稳健分母） |
| `invalid` 处理 | 完全丢弃（零惩罚、免死金牌） | **细分子类；默认以 $r=0$ 参与同题 GRPO 均值，自身 mask 不进 loss**（可选干净前缀回收） |
| 方向估计 | 仅用当批可配对题 $\mathcal{M}_k$，无配对则突停 | **同题配对 FIFO 滑动队列（$W=32$）+ 陈旧衰减**，严禁 `invalid` 入队 |
| 注入算子与强度 | 未归一化加法 $h + 1.4 r_k$（不保范数，易炸至 66%） | **原论文 Spherical Steering**（vMF 门控 + 朝 $u_-$ 的 proto-SLERP + 动态 1D-LDA $\kappa$） |
| 损失分母 | 仅计 $|\mathcal{V}_{S^-}|$（1 条时方差炸裂） | **$\max(|\mathcal{V}_{S^+} \cup \mathcal{V}_{S^-}|,\; N_{\text{ref}})$**（加可选最小 token 跨步累积） |
| 生成长度与重复检测 | 训练/评测均 `16,384`，重复检测周期 `1–64` | **训练上限缩至 `8,192`（评测保持 `16,384`）**，重复检测周期扩至 **`1–512`** |

---

## 2. 训练长度上限与基础设施调整（训练 8K / 评测 16K）

### 2.1 将 OPD 训练最大生成长度缩减至 `8,192` token
- **训练与评测解耦**：训练期 `student_sampling.max_response_tokens = 8192`，**评测期严格保持 `16384`**（确保与全部历史 16K 评测同口径对比，并检验模型在 8K 训完后长链外推是否稳定）。
- **设置依据**：
  1. **实测分布**：三组前 24 步（峰值期）训练均长仅 `2,600–4,000` token；回看 V6 第 24 步正常结束且答对的评测轨迹，`MATH-500` 仅 `3/439`（`0.7%`）、`AIME2025` 仅 `8/37`（`21.6%`）超过 `7,168` token（放到 `8,192` 截断比例更低）。相反，16K 下第 33–64 步触顶轨迹占了 `91.6%` 的有效训练位置，其中 `53%–64%` 以上全是精确循环复制段。
  2. **文献佐证**：*Rethinking OPD*（`arXiv:2604.13016` §6.1）证实 3K/7K 训练比 10K/15K 显著更稳，教师从学生前缀继续解题的正确率优势从 1K 的 `37 pp` 跌至 16K 的 `2 pp`；*ESR*（`arXiv:2605.27028`）同样证实缩短 OPD 训练 rollout 能减噪提效。
  3. **算力红利**：砍掉 8K–16K 长尾复读的 rollout、教师打分和反向传播，大幅缩短单步耗时。
- **监控护栏**：记录每步 8K 截断率；健康训练前 10 步截断率预期在 `15%–20%` 以内，且截断轨迹按第 3 节的 DAPO Overlong Filtering 保护，避免误罚“8K 时仍在正确推理但未写完”的样本。

### 2.2 扩展重复检测与后缀掩码周期至 `1–512`
- 将在线重复早停/诊断与 `mask_repetitive_suffix` 的周期检测窗口从 `1–64` 扩展至 **`1–512`**（覆盖前期离线诊断测得的中位数 `143` token 长周期精确复读）。
- 明确边界：8K 上限与 `1–512` 重复检测是**减噪与止损基础设施**，需与 V6.1 的 $S^+$ GRPO 锚定（以及 SFT 冷启动等初始化改进）协同发挥作用。

---

## 3. 轨迹分类与 `invalid` 细分处理协议

每步从训练集取 32 题，当前学生每题采样 4 条共 128 条轨迹。在 CPU 判分阶段执行**四态细分类**与**统一二值奖励** $r_i \in \{0, 1\}$：

| 轨迹类别 | 判定条件 | GRPO 奖励 $r_i$ | 是否参与方向估计 | 默认主方案 Loss 处理 |
|---|---|---:|---|---|
| **$S^+$（正常正答）** | 正常 EOS、无 `1–512` 周期重复、`\boxed{}` 解析正确 | `1` | **是**（需同题有 $S^-$） | 走 **Dr.GRPO** 正优势强化 |
| **$S^-$（正常错答）** | 正常 EOS、无 `1–512` 周期重复、`\boxed{}` 解析错误 | `0` | **是**（需同题有 $S^+$） | 走 **Spherical Steered OPD** 纠错 |
| **`invalid_loop`** | 触发 `1–512` 周期连续重复（早停或离线后缀命中） | `0` | **严禁** | **参与算同题 $\bar{r}_q$，自身全 mask 置零** |
| **`invalid_trunc_or_no_box`** | 无重复但 `8,192` 触顶；或正常 EOS 但缺 `\boxed{}` / 解析失败 | `0` | **严禁** | **默认同上（DAPO Overlong Filtering）** |

### 关键设计说明
1. **为什么 `invalid` 要参与算同题均值 $\bar{r}_q$ 但自身 mask 置零？**
   - **消灭免死金牌**：某题若出现 1 条正常 $S^+$ 与 3 条 `invalid`（触顶/复读），$\bar{r}_q = 0.25$，正常 $S^+$ 立刻获得很强的正优势 $1 - \bar{r}_q = 0.75$，直接强化“正常算对并按时 EOS”的路径，间接压制触顶和复读。
   - **避免复读毒药与截断噪声**：循环复制段绝不进入 OPD/RL 反向传播；8K 截断的合理推导也不会被粗暴施加整条负优势。
2. **严禁任何 `invalid` 进入方向估计**：防止 8K 截断或复读表征混入 $(u_+, u_-)$，否则向 $u_-$ 旋转会把教师推向“截断/复读模式”。
3. **可选回收开关（`recover_clean_invalid_prefix = false`，默认关闭）**：
   - 仅当实测中正常 $S^-$ 仍长期稀缺时作为独立消融开启：对**确认未包含正确答案**的 `invalid_trunc_or_no_box`（仅截取前 $L_{\text{rec}} = 4{,}096$ token）或 `invalid_loop` 切掉重复后缀后的干净前缀，以低权重（`0.3–0.5`）作为次级 $S^-$ 进入 OPD（仍不参与方向估计，且重复后缀严格置零）。

---

## 4. 同题滑动队列与原论文 Spherical Steering 注入（动态估计 $\kappa$）

### 4.1 同题配对 FIFO 滑动队列（Ring Buffer）
- **保持严格同题配对**：不采用跨题全局均值差（避免混入“难题全错 vs 简单题全对”的难度与题型偏置）。
- **滑动队列更新**：维护容量为 $W = 32$ 道可配对题的 FIFO 队列 $\mathcal{B}_k$。每步对本批同时含 $S^+$ 与 $S^-$ 的题目 $\mathcal{M}_k$，关闭注入（`steering=False`），由冻结教师在 **L35** 读取其回答全文（去 prompt 与末尾 EOS），按题记录：
  - 题内单位原型 $u_{S^+,q} = N(\bar{h}_{S^+,q})$、$u_{S^-,q} = N(\bar{h}_{S^-,q})$（先轨迹内全 token 平均、再题内同类平均、再单位化）；
  - 题内逐 token 单位隐状态样本（或轻量缓存）用于实际估计 $\kappa$。
- 新配对题入队（超出 $W$ 挤出最老题），令 $N_{\text{buf}} = |\mathcal{B}_k|$。队列内等题权聚合正误单位原型：
  $$u_+ = N\!\left(\frac{1}{N_{\text{buf}}}\sum_{q \in \mathcal{B}_k} u_{S^+,q}\right), \qquad u_- = N\!\left(\frac{1}{N_{\text{buf}}}\sum_{q \in \mathcal{B}_k} u_{S^-,q}\right).$$

### 4.2 $\kappa$ 的实际统计估计（1D-LDA，禁止高维 vMF MLE）
原论文将 $\kappa$ 作为 vMF 分布的集中度参数控制后验锐度；在高维隐空间（$d \ge 2560$）下全球面 MLE $\hat{\kappa} \sim O(d) \sim 10^4$ 会使 softmax 硬饱和，因此采用二分类 vMF 对数几率 $\log\frac{p_+}{p_-} = \kappa \hat{h}^\top(u_+ - u_-)$ 在一维边际 $m(u) = u \cdot (u_+ - u_-)$ 上的精确 1D-LDA 估计：
- 对队列中每道题 $q \in \mathcal{B}_k$ 的 $S^+$、$S^-$ 逐 token 单位向量 $u \in \mathbb{S}^{d-1}$，先题内后跨题等权计算一二阶矩：
  $$\bar{m}_+ = \frac{1}{N_{\text{buf}}}\sum_q \bar{m}_{+,q}, \quad \bar{m}_- = \frac{1}{N_{\text{buf}}}\sum_q \bar{m}_{-,q}, \quad \sigma_{\text{pool}}^2 = \frac{1}{2}(\sigma_+^2 + \sigma_-^2),$$
  $$\Delta \mu_m = \bar{m}_+ - \bar{m}_-, \qquad \kappa_{\text{LDA}} = \frac{\Delta\mu_m}{\sigma_{\text{pool}}^2}, \qquad d' = \frac{\Delta\mu_m}{\sigma_{\text{pool}}}.$$

### 4.3 原论文 Spherical Steering 保范数注入（仅对 $S^-$ 开启）
严格遵循 *Spherical Steering: Geometry-Aware Activation Rotation for Language Models*（You et al., `arXiv:2602.08169`，对应 [easysteer_plugin.py](../src/steer_opd/easysteer_plugin.py#L177) 的 `proto` 路线并接入动态 $\kappa_{\text{LDA}}$），以 $u_+$ 为源/对抗原型、$u_-$ 为目标原型，仅对标记为 $S^-$ 的轨迹开启教师 L35 注入（$S^+$ 与 `invalid` 不注入）：

1. **vMF 后验概率与置信度门控**：
   $$\hat{h} = \frac{h}{\|h\|_2}, \qquad [p_+,\; p_-] = \operatorname{softmax}\!\Bigl(\bigl[\kappa_{\text{LDA}}(\hat{h}^\top u_+),\; \kappa_{\text{LDA}}(\hat{h}^\top u_-)\bigr]\Bigr),$$
   $$\Delta = p_+ - p_- = \tanh\!\left(\frac{1}{2}\kappa_{\text{LDA}}\,\hat{h}^\top(u_+ - u_-)\right).$$
   - 当 $\Delta \le \beta$（原论文默认阈值 $\beta = 0$，即当前隐状态已经更偏向 $u_-$ 侧）时，**不触发旋转**，原样返回 $h$；
   - 仅当 $\Delta > \beta$ 时触发旋转。
2. **沿测地线朝目标原型 $u_-$ 做保范数 SLERP 旋转**：
   $$\psi = \arccos\!\bigl(\operatorname{clamp}(\hat{h}^\top u_-,\; -1,\; 1)\bigr), \qquad t = \operatorname{clamp}\!\bigl(\alpha \cdot s_{\text{conf}} \cdot \Delta,\; 0,\; 1\bigr),$$
   $$\hat{h}' = \frac{\sin((1 - t)\psi)}{\sin\psi}\hat{h} + \frac{\sin(t\psi)}{\sin\psi}u_-, \qquad h' = \|h\|_2 \cdot \hat{h}'.$$
   - 若 $\psi < 10^{-4}$ 则原样返回 $h$；
   - 其中 $s_{\text{conf}} = \frac{N_{\text{buf}}}{N_{\text{buf}} + M_0} \cdot \gamma^{t_{\text{stale}}}$（默认 $M_0 = 8, \gamma = 0.85$）为滑动队列的样本量收缩与陈旧衰减因子（队列充盈且新鲜时接近常数，连续超过 8 步无新配对时归零回退原教师）。
   - **为何无需任何 V5 的角度/门控额外重缩放**：原论文 SLERP 直接朝目标原型 $u_-$ 旋转，基准角是当前隐状态到目标原型的真实夹角 $\psi = \angle(\hat{h}, u_-)$（响应均值级已达 `16.5°–17.7°`，逐 token 级更大），而不是两原型间极小的 `1.8°` 夹角，因此 $t = \alpha \Delta$ 天然落在合理的 `1°–3°` 小角区间。

> **离线缓存实测核验（2026-12-15，纯 CPU 复算 `*_means.pt`，按原论文公式 `SLERP(h_hat, u_-, alpha * Delta)`）**：  
> - **滑动队列必要性（$W=1$ vs $W=24\text{–}32$）**：在 `base` 上单题方向（`W=1`）与全量方向余弦仅 **`0.244`**（旧版 $\alpha=1.4$ 加法扰动中位数飙至 `18.4%`、P90 `35.9%`）；队列扩至 `W=24` / `W=32` 后方向余弦跃升至 **`0.816` / `0.890`**（`sft54` 上 `W=24` 达 **`0.948`**）。  
> - **原论文 proto-SLERP 实测转角（响应均值级，$\kappa=\kappa_{\text{LDA}}, \beta=0$）**：  
>   - `base`（$\kappa_{\text{LDA}}=185.8$，开启率 `46.2%`，$\psi_{\text{med}}=16.52^\circ$，$\Delta_{\text{med}}=0.133$）：$\alpha=0.5$ 时中位转角 `1.05°`（P90 `1.93°`），$\alpha=1.0$ 时 `2.10°`（P90 `3.86°`）；  
>   - `sft54`（$\kappa_{\text{LDA}}=263.7$，可分性 $d'$ 较 `base` 提升 +52% 至 `0.609`，开启率 `35.3%`，$\psi_{\text{med}}=16.61^\circ$，$\Delta_{\text{med}}=0.224$）：$\alpha=0.5$ 时中位转角 **`1.72°`（P90 `3.09°`）**，$\alpha=1.0$ 时 **`3.43°`（P90 `6.18°`）**。  
> - **待 GPU 空闲补测**：逐 token 级 $\psi = \angle(\hat{h}_{\text{tok}}, u_-)$ 更大而 $\Delta_{\text{tok}}$ 更小，待当前 GPU 队列空闲后用 1 批缓存 rollout 跑 1 次只读前向，实测逐 token 级 $\kappa_{\text{LDA}}$、$\psi_{\text{med}}$、$\Delta_{\text{med}}$ 并锁定 $\alpha$（预期初值在 `0.2–0.5`）。

---

## 5. 样本分流（SRPO）混合优势与稳健归一化

1. **组均值计算**：对每道题 $q$ 的全部 4 条 rollout，用第 3 节二值奖励算组均值 $\bar{r}_q = \frac{1}{4}\sum_{i=1}^4 r_i$（`invalid` 以 $r_i=0$ 参与计算）。
2. **统一逐 token 优势（Dr.GRPO + V6 Neg OPD）**：
   - 采用 Dr.GRPO 无 $\operatorname{std}$ 除法形式（避免组内方差小时放大异常梯度），并复用原有 CompassOPD 文本片段对齐：
   $$A_{i,t}^{\text{V6.1}} = \begin{cases} \lambda_{\text{grpo}}\,(1 - \bar{r}_q), & i \in S^+ \text{（全对题 } \bar{r}_q = 1 \text{ 自动归零，不浪费更新）} \\ \overline{\log \pi_{T'}}_{b(t)} - \overline{\log \pi_{S,\mathrm{old}}}_{b(t)}, & i \in S^- \\ 0, & i \in \text{invalid（完全 mask，不进损失）} \end{cases}$$
   - 注：$S^+$ 轨迹在更新时完全不依赖教师打分（可跳过或仅保留原教师打分作离线监控），零跨家族风格干扰；实测 Step-0 上 $\lambda_{\text{grpo}}=1.0$ 时 $S^+$ GRPO 与 $S^-$ OPD 梯度范数比为 `0.143 : 0.824`（`1 : 5.78`），因此推荐 $\lambda_{\text{grpo}} \in [1.5, 3.0]$（提供约 `25%–50%` 相对 OPD 的稳健正向锚定，而非原先拍脑袋估算的 `0.15–0.30`）。
3. **分母下限保护损失**：
   令 $\mathcal{V} = \mathcal{V}_{S^+} \cup \mathcal{V}_{S^-}$ 为所有非零优势位置（已排除全对题 $S^+$、全部 `invalid` 及重复后缀掩码位置），分母设置固定参考下限 $N_{\text{ref}}$（建议 `40,000` token，约正常批次有效 token 数的 30%–40%）：
   $$\mathcal{L}_{\text{V6.1}} = -\frac{1}{\max(|\mathcal{V}|,\; N_{\text{ref}})} \sum_{t \in \mathcal{V}} \operatorname{stopgrad}\!\bigl(A_{i(t), t}^{\text{V6.1}}\bigr) \log \pi_\theta(y_t \mid x, y_{<t}).$$
   - 当某批有效 token 极少（如仅剩 1 条 1,459 tok 错答）时，有效步长自动按 $|\mathcal{V}| / N_{\text{ref}}$ 缩放，彻底消灭单条绑架与梯度尖峰。
   - 可选稳定性护栏：按需叠加轻量的 PPO-clip（如 $\epsilon = 0.2$）或相对初始学生参考策略的轻量 KL 正则项 $\beta_{\text{kl}}\,\mathbb{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{S,0})$。

---

## 6. 全部边界与特殊情况处理总表

将 **SV 方向/注入层** 与 **学生更新层** 解耦后，所有极端批次均有确定性兜底行为：

### 6.1 SV 方向与注入层边界

| 批内配对情况 | 队列状态 | 注入策略 |
|---|---|---|
| **有同题配对（$|\mathcal{M}_k| \ge 1$）** | 新配对入队（上限 $W=32$），重置 $t_{\text{stale}}=0$ | 用队列全部 $N_{\text{buf}}$ 题算 $(u_+, u_-)$ 与 $\kappa_{\text{LDA}}$；若 $N_{\text{buf}} \ge M_{\min}$（默认 `4`）则按 $s_{\text{conf}}$ 注入 $S^-$ |
| **有 $S^+$、$S^-$ 但无同题配对；或只有 $S^-$ 无 $S^+$（$|\mathcal{M}_k|=0$）** | $N_{\text{buf}} \ge M_{\min}$ 且 $t_{\text{stale}} \le 8$ | $t_{\text{stale}} \leftarrow t_{\text{stale}} + 1$，**复用历史队列方向与 $\kappa_{\text{LDA}}$**，转角按 $\gamma^{t_{\text{stale}}}$ 衰减后注入 $S^-$ |
| **冷启队列样本不足（$N_{\text{buf}} < M_{\min}$）或陈旧超限（$t_{\text{stale}} > 8$）** | 不满足注入门槛 | 令 $t = 0$，**平滑回退到未注入原教师打分**，不强行用单题高噪方向注入 |
| **正误不可分（$\Delta\mu_m \le 10^{-8}$、$\sigma_{\text{pool}}^2 \le 10^{-12}$ 或 $\|u_+ - u_-\| < 10^{-8}$）** | 几何退化 | 令 $t = 0$，回退原教师打分并记录 `sv_degenerated` 日志事件 |

### 6.2 学生更新层边界

| 本批 128 条样本构成 | $S^+$（GRPO 侧） | $S^-$（Steered OPD 侧） | 整步更新决策 |
|---|---|---|---|
| **① 正常批（既有 $S^+$ 又有 $S^-$）** | 混合题与“$S^+$+`invalid`”题的 $S^+$ 得正优势 | 全部 $S^-$ 走 Spherical Steered OPD | 合并更新，分母 $\max(|\mathcal{V}|, N_{\text{ref}})$ |
| **② 无 $S^-$，只有 $S^+$ 和 `invalid`**（如原第 61 步） | 凡存在“同题含 $S^+$ 与 `invalid`”，$S^+$ 照常拿正优势 | 无 | **不再被迫跳过**；正常做 GRPO 正答与收尾锚定更新（受 $N_{\text{ref}}$ 限幅） |
| **③ 无 $S^+$，只有 $S^-$ 和 `invalid`**（如原第 63 步） | 无 | 复用队列方向（或回退原教师）做 OPD | 受 $N_{\text{ref}}$ 限幅防梯度爆炸；若总有效 $|\mathcal{V}| < N_{\min}$（可选 `4,000` tok）则**跳过本步或累积梯度至下一批再 step** |
| **④ 全批 100% 是 $S^+$（全对）** | 所有题 $1-\bar{r}_q = 0$ | 无 | 跳过本步更新（学生已全部答对，无需更新） |
| **⑤ 全批 100% 是 `invalid`** | 无 | 无（除非开启干净前缀回收开关） | 若 $|\mathcal{V}|=0$ 则跳过本步更新并触发退化告警日志 |

---

## 7. 核心消融说明、离线推测实验与对照矩阵

### 7.1 核心消融问题：会不会仅靠 `GRPO + OPD`（无 SV 注入）效果就已经很好了？

V6.1 严格沿用原论文 *Spherical Steering*（`arXiv:2602.08169`，$\beta = 0$），SV 注入**只作用在正常错答 $S^-$ 中满足 $\Delta = p_{S^+} - p_{S^-} > 0$ 的 token 上**（叠加轨迹筛选与单侧死区后，全批实际被注入的 token 占比可能仅约 `10%–20%`）。

因此，V6.1 最核心的消融风险是：**效果增益会不会主要来自「$S^+$ 走 Dr.GRPO + $S^-$ 走 OPD」的分流框架（G2），而 SV 注入（G3 相对 G2）因为覆盖比例低、扰动小，实际净贡献微乎其微？**

为此，**`G3（V6.1 主方案）` vs `G2（无注入 GRPO + OPD）`** 为本项目最高优先级必做消融——只有 G3 稳定优于 G2，才能把增益归因于 L35 球面引导，而不是单独的 GRPO+OPD 分流。

---

### 7.2 开训前 3 项零训练离线实验（提前推测 SV 相对无注入 `G2` 到底有多大影响）

无需训练学生，直接利用仓库已有缓存（[student_rollouts.pt](../outputs/step_6_summary/dapo_v1/v6_cs_opd_tau_calib32/student_rollouts.pt)、[28 个数学分叉](../outputs/step_6_summary/dapo_v1/sphvmf_forks/decisions.csv)、[受控风格对照](../outputs/step_6_summary/dapo_v1/style_holdout/protocol.md)）即可在开训前提前判断 SV 注入是否“太少、太弱”：

1. **离线实验 1 · $S^-$ 逐 token 覆盖率与教师打分偏移量（`G3` vs `G2`，以原版 V6 作标尺）**
   - **做法**：在缓存批上用冻结教师做 1 次只读前向，按原论文公式（$W=32$ 队列 + 1D-LDA $\kappa$，$\beta=0$）扫 $\alpha \in \{0.2, 0.35, 0.5, 0.8\}$，统计：
     - 逐 token 实际触发率（及在全批所有有效更新位置 $\mathcal{V}_{S^+} \cup \mathcal{V}_{S^-}$ 中的占比）；
     - 实际转角分布（中位 / P90）与相对无注入 `G2` 的平均打分改变量 $\mathbb{E}\bigl[|\log \pi_{T'} - \log \pi_T|\bigr]$、相对原始优势占比 $|\Delta \log \pi_T| / |A_{\text{raw}}|$。
   - **判据**：以已知 24 步有效（`+3.22 pp`）的原版 V6（`+1.4 r_k`）的 $|\Delta \log \pi_T|$ 作标尺；若 `G3` 在 $S^-$ 上的打分偏移远小于原版 V6（如不足其 1/3），即可提前预判当前 $\alpha$ 下 SV 影响过小。
2. **离线实验 2 · 28 个数学分叉点与风格排版对照（`G3` vs `G2`）**
   - **做法**：在 [decisions.csv](../outputs/step_6_summary/dapo_v1/sphvmf_forks/decisions.csv) 的 28 个真实出错分叉上统计有多少个触发了 $\Delta > 0$，并对比 `G3` 相对无注入 `G2` 对“正确续写 − 错误续写”对数概率分差的变化；同步在 [style_holdout](../outputs/step_6_summary/dapo_v1/style_holdout/protocol.md) 上检查无关排版位置的 $|A_b|$ 是否被压低。
3. **离线实验 3 · 同批 1-step 梯度差异检测（`G3` vs `G2`，不更新参数，最直接判据）**
   - **做法**：在同一批 128 条轨迹与相同 $\lambda_{\text{grpo}}$ 下，仅做 1 次前向 + 反向传播（不更新权重），直接计算 `G3` 与无注入 `G2` 的学生参数梯度余弦相似度 $\cos(g_{\text{G3}}, g_{\text{G2}})$ 及相对梯度差 $\|g_{\text{G3}} - g_{\text{G2}}\| / \|g_{\text{G2}}\|$（同时单列仅 $S^-$ 分支的梯度差，并校准 $S^+$ GRPO 与 $S^-$ OPD 的梯度量级比）。
   > **离线快速实验实测结论（2026-12-15，Step-0 裸学生 + 冻结教师 L35，详见 [teacher_diag.json](../outputs/step_6_summary/dapo_v1/v61_offline_diag/teacher_diag.json) 与 [grad_diag.json](../outputs/step_6_summary/dapo_v1/v61_offline_diag/grad_diag.json)）**：  
> 1. **逐 token 真实几何**：在 `student_rollouts.pt`（11 混合题、63 条 $S^-$ 共 `171,080` token）上，真实逐 token 1D-LDA **$\kappa_{\text{LDA}} = 131.99$**、$d'_{\text{tok}} = 0.349$，逐 token 到 $u_-$ 夹角中位数 **$\psi_{\text{med}} = 52.16^\circ$**，$S^-$ 总体开启率 **`37.62%`**（前/中/后三段分别为 `48.06% / 35.72% / 29.09%`）；32 个真实数学分叉点中有 **`21/32`（65.6%）** 触发 $\Delta > 0$。  
> 2. **回答“SV 注入是否太少/太弱”**：以已知 24 步涨 `+3.22 pp` 的 `OldV6_add5pct` 为标尺（平均打分偏移 `0.00916` nat、$S^-$ 相对梯度差 `5.68%`），原论文 `G3_proto` 在 $\alpha = 0.20\text{–}0.35$ 时偏弱（梯度差 `1.7%–2.2%`），在 **$\alpha = 0.50$** 时达 `0.00541` nat / 梯度差 `2.55%`（分叉分差偏移 `-0.25` 与旧版 `-0.15` 接近、零翻转），在 **$\alpha = 0.80$** 时打分偏移追平至旧版 **`89%`**（`0.00810` nat、梯度差 `3.93%`），**$\alpha = 1.00$** 时超旧版至 **`111%`**（梯度差 `4.92%`，但分叉分差衰减扩至 `-0.49`）。建议训练优先试 **$\alpha = 0.50$**（保守安全档）或 **$\alpha = 0.80$**（与旧版 V6 等强度档），不建议超过 `0.80`。  
> 3. **重大意外发现（校准 $\lambda_{\text{grpo}}$）**：实测 $\lambda_{\text{grpo}}=1.0$ 时 $S^+$ Dr.GRPO 梯度范数仅 `0.1428`，而 $S^-$ OPD 梯度范数高达 `0.8244`（相差 **5.78 倍**），且两路梯度余弦为 **`-0.35`**（证实纯 Wrong-only 确实存在把模型推离正答分布的漂移分量）。若按原猜测设 $\lambda_{\text{grpo}} = 0.15\text{–}0.25$，GRPO 梯度不到 OPD 的 4%；现修正为 **$\lambda_{\text{grpo}} = 1.5\text{–}3.0$**（以 2.0 为默认起点，约占 OPD 梯度范数的 35%）。

---

### 7.3 公平消融对照矩阵

| 组别 | $S^+$ 更新 | $S^-$ 更新 | 教师 L35 注入 | 检验目的 |
|---|---|---|---|---|
| **G0 · Vanilla OPD** | 原教师 OPD | 原教师 OPD | 无 | 无标签纯 OPD 基准（同 8K 训练上限） |
| **G1 · Pure Dr.GRPO** | Dr.GRPO 正优势 | Dr.GRPO 负优势（`invalid` mask） | 无 | 纯 RLVR 基准（控制相同验证器信息量） |
| **G2 · GRPO + OPD（无注入，必做主消融）** | Dr.GRPO 正优势 | 原教师 OPD | 无 | **检验仅靠 GRPO+OPD 分流本身能达到多高，作为验证 SV 净收益的直接标尺** |
| **G3 · V6.1 主方案** | **Dr.GRPO 正优势** | **Spherical Steered OPD** | **原论文 `proto-SLERP`（$W=32$ 队列 + 1D-LDA $\kappa$，$\beta=0$）** | **核心对照 G3 vs G2：检验原论文 Spherical Steering 的独立净增益** |
| **G4 · 训练上限单变量（可选）** | 同 G0 或 G3 | 同 G0 或 G3 | 同对应组 | 固定 16K 评测，单变量对比训练 `8K` vs `16K` |

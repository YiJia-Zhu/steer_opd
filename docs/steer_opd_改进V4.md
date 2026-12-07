# Steer-OPD 改进方案 V4：基于 ESC 精确变分的“保能力、只纠风格”动态转向

> **定位（2026-12-07）**：本稿承接 [steer_opd_改进V3.md](steer_opd_改进V3.md) 的全部离线与 2-step 16K 实测复盘，针对 V3 暴露出的根本瓶颈——**均匀 `S - T` SV 混杂了能力差且全位置注入扰动关键推理 token**——从 **ESC（Entropy-Shape Correlation）的精确数学变分**出发，提出一套统一、简洁、零外挂模型的新一代方案：**Capability-Preserving ESC-Aligned Steer-OPD（V4）**。

---

## 一、从 V3 实证到 V4 核心洞察：为什么“继续调层位和 `α`”遇到了天花板？

在 V3 中，我们已通过 10+ 组 16K 2-step 实测建立了一条极其清晰的实证链（完整数据见 [steer_opd_改进V3.md](steer_opd_改进V3.md) §3）：
- **V3 成果**：`L35 · Prefix-512 · Slerp (α=0.03 / 0.05)` 在 `AIME2025 avg@4` 上连续正面击败 `Vanilla`（`36.67% / 35.83%` vs `34.17%`），学生熵 `H16` 逆转塌缩，SV 读取仅 `1.54s`，且刚测完的教师独立 `MATH-100` 证实 `α=0.03/0.05` 下教师解题仍保持 `97.0%`（vs 未注入 `96.0%`）。
- **V3 瓶颈（暴露出两个结构性死穴）**：
  1. **方向混杂死穴**：当前提取的 $v_{\text{raw}} = \mathbb{E}[\bar{h}_T(y_S^+) - \bar{h}_T(y_T^+)]$ 实质上是两项之和：
     $$v_{\text{raw}} \;=\; \underbrace{\Delta_{\text{style}}(\text{Qwen3} - \text{Qwen3.5})}_{\text{希望消除的跨家族风格差}} \;+\; \underbrace{\Delta_{\text{cap}}(4\text{B} - 35\text{B})}_{\text{绝不该拉近的“把 35B 往 4B 降智”方向}}$$
     因此一旦把 `α` 略微加大（`0.10` → AIME 掉至 `30.83%`，`MATH-100` 随 `α` 单调跌 `90% → 89% → 88% → 87% → 83%`）或扩展到多层（`FullAttn-3 α=0.03` → `32.50%`，`Late-4 α=0.02` → `29.17%`），$\Delta_{\text{cap}}$ 就会反噬教师的高阶推理监督。
  2. **全位置一刀切死穴**：现有注入使用 `gates = [True] * N`，把同一向量同等强加在**低熵表层风格词**和**高熵关键推理分叉 token** 上——相当于在学生最需要 35B 原生强推理指导的决策点上强行旋转了教师表示。

> **为什么不能直接用“只保留关键 token 的 OPD（Key-Token Filtering）”替代 Steer-OPD？**  
> 当学生用 `Qwen3` 风格写了前 500 个 token $y_{<t}$ 后，冻结的 `Qwen3.5` 教师是在**分布外（OOD）风格前缀**下预测第 $t$ 个关键推理 token 的——即便事后把前 80% 的风格词从 loss 里删掉，关键推理 token 上的教师条件分布 $p_T(\cdot \mid x, y_{<t})$ 本身已经被前缀风格摩擦污染，且丢失了 80% 的密集监督。**理想解法不是丢掉风格 token，而是在教师内部只纠正风格摩擦、同时绝对保护关键推理 token 不受扰动。**

---

## 二、ESC 的精确数学证明：如何从一阶原理拉升 ESC 而不伤推理？

### 2.1 符号与定义
对一条学生生成轨迹 $y = (y_1, \dots, y_M)$（在共享文本对齐单元上记索引 $t=1,\dots,M$），记学生与受控教师在位置 $t$ 的下一 token 分布为 $p_S(\cdot\mid t)$ 与 $p_T(\cdot\mid t; v)$，条件香农熵分别为：
$$H_S(t) = -\sum_{w\in\mathcal{V}} p_S(w\mid t)\log p_S(w\mid t), \qquad H_T(t; v) = -\sum_{w\in\mathcal{V}} p_T(w\mid t; v)\log p_T(w\mid t; v)$$
令均值与标准差为 $\bar{H}_S, \sigma_S$ 与 $\bar{H}_T, \sigma_T$，定义标准化熵形态曲线（z-scored entropy profile）：
$$\tilde{H}_S(t) = \frac{H_S(t) - \bar{H}_S}{\sigma_S}, \qquad \tilde{H}_T(t) = \frac{H_T(t) - \bar{H}_T}{\sigma_T}$$
**ESC（Entropy-Shape Correlation）** 即两条条件熵曲线的 Pearson 相关系数：
$$r(v) \;\equiv\; \mathrm{ESC}\big(S, T(v)\big) \;=\; \frac{1}{M}\sum_{t=1}^{M} \tilde{H}_S(t)\,\tilde{H}_T(t)$$
物理含义（呼应 *Rethinking OPD* 与 *Beyond the 80/20 Rule*）：数学推理的真实结构表现为“**稀疏高熵分叉尖峰（推理决策点）+ 大片低熵平谷（确定性执行/格式词）**”；高 ESC 意味着师生在“哪里需要谨慎分支、哪里属于常规执行”的置信度几何结构上高度一致。

---

### 2.2 引理 1（ESC 对教师逐位置熵的精确变分）

**命题（Lemma 1）**：将 $r$ 视为向量 $H_T = (H_T(1),\dots,H_T(M))^\top$ 的光滑函数，其在位置 $t$ 的精确偏导为：
$$\frac{\partial r}{\partial H_T(t)} \;=\; \frac{1}{M\,\sigma_T}\underbrace{\Big(\tilde{H}_S(t) - r\,\tilde{H}_T(t)\Big)}_{\equiv\; e_t\text{（熵形态残差）}}$$

**证明**：令去中心化向量 $x_t = H_S(t)-\bar{H}_S$、$y_t = H_T(t)-\bar{H}_T$，记 $S_{xy}=\sum_t x_t y_t$、$S_{xx}=M\sigma_S^2$、$S_{yy}=M\sigma_T^2$，则 $r = S_{xy} / \sqrt{S_{xx} S_{yy}}$。由于 $\sum_{s=1}^M x_s = 0$ 且 $\sum_{s=1}^M y_s = 0$，有：
$$\frac{\partial S_{xy}}{\partial H_T(t)} = x_t - \frac{1}{M}\sum_{s=1}^M x_s = x_t, \qquad \frac{\partial S_{yy}}{\partial H_T(t)} = 2y_t - \frac{2}{M}\sum_{s=1}^M y_s = 2y_t$$
由商的求导法则：
$$\frac{\partial r}{\partial H_T(t)} = \frac{x_t}{\sqrt{S_{xx} S_{yy}}} - \frac{S_{xy}}{\sqrt{S_{xx}}}\cdot\frac{2y_t}{2\,S_{yy}^{3/2}} = \frac{1}{M\sigma_T}\!\left(\frac{x_t}{\sigma_S} - r\,\frac{y_t}{\sigma_T}\right) = \frac{e_t}{M\sigma_T} \qquad \blacksquare$$

**两条直接推论（精确解释了为什么传统均匀 `S - T` 拉不动 ESC 还伤能力）**：
1. **平移不变性（零均值残差）**：
   $$\sum_{t=1}^{M} e_t = \sum_{t=1}^M \tilde{H}_S(t) - r\sum_{t=1}^M \tilde{H}_T(t) = 0$$
   因此，**任何近似均匀的教师熵抬升 $\delta H_T(t) \equiv c > 0$ 对 ESC 的一阶净贡献恒等于 $0$**（$\delta r = \frac{c}{M\sigma_T}\sum_t e_t = 0$），却实打实地把所有关键推理 token 一起软化了！
2. **伸缩不变性（与原熵形态正交）**：
   $$\sum_{t=1}^{M} e_t\,\tilde{H}_T(t) = \sum_{t=1}^M \tilde{H}_S(t)\tilde{H}_T(t) - r\sum_{t=1}^M \tilde{H}_T(t)^2 = Mr - Mr = 0$$
   因此，**全局温度缩放式的同比例抬熵 $\delta H_T(t) \propto H_T(t)$ 对 ESC 的一阶净贡献也恒等于 $0$**。唯一能真正提高 ESC 的，是**随位置选择性改变熵形态、与残差 $e_t$ 同号的非均匀重塑**！

---

### 2.3 引理 2（隐状态 SV 扰动诱导的精确条件熵一阶变化）

**命题（Lemma 2）**：在教师第 $\ell$ 层位置 $t$ 施加小扰动 $\delta h_t = \alpha_t v$，记 logits 雅可比 $J_t = \frac{\partial z_t}{\partial h_t^{(\ell)}} \in \mathbb{R}^{|\mathcal{V}|\times d}$（在末层 $\ell = L-1$ 处，$J_t = W_{\text{head}}\,D_{\text{RMS}}(h_t)$ 具有闭式表达），则教师条件熵的一阶精确变化为：
$$\delta H_T(t) \;=\; \alpha_t\,\langle \nabla_{h_t} H_T(t),\; v\rangle \;=\; -\alpha_t\,\mathrm{Cov}_{w\sim p_T(\cdot\mid t)}\!\Big(\log p_T(w\mid t),\; (J_t v)_w\Big)$$
其中隐藏层熵梯度为 $\nabla_{h_t} H_T(t) = -J_t^\top\big(p_T(\cdot\mid t)\odot(\log p_T(\cdot\mid t) + H_T(t)\mathbf{1})\big)$。

**证明**：对 $p_w = e^{z_w}/\sum_u e^{z_u}$，利用 $\frac{\partial p_w}{\partial z_j} = p_w(\delta_{wj} - p_j)$：
$$\frac{\partial H_T}{\partial z_j} = -\sum_{w\in\mathcal{V}} p_w(\delta_{wj} - p_j)(1 + \log p_w) = -p_j(1 + \log p_j) + p_j\underbrace{\sum_w p_w(1+\log p_w)}_{=\;1 - H_T} = -p_j\big(\log p_j + H_T\big)$$
注意到 $\mathbb{E}_{p_T}[\log p_T] = -H_T$，故 $\log p_T(w) + H_T = \log p_T(w) - \mathbb{E}_{p_T}[\log p_T]$ 为零均值随机变量。乘以 $\delta z_t = \alpha_t J_t v$ 并对 $j$ 求和即得：
$$\delta H_T(t) = -\alpha_t \sum_{w\in\mathcal{V}} p_T(w\mid t)\big(\log p_T(w\mid t) - \mathbb{E}[\log p_T]\big)(J_t v)_w = -\alpha_t\,\mathrm{Cov}_{w\sim p_T(\cdot\mid t)}\!\Big(\log p_T(w\mid t),\; (J_t v)_w\Big) \qquad \blacksquare$$

> **物理直觉检验（符号完全自洽）**：若 $v$ 在位置 $t$ 抬高教师高概率主流词（$\log p_T > -H_T$）的 logit、压低尾词 logit，则 $\mathrm{Cov}(\log p_T, J_t v) > 0 \implies \delta H_T(t) < 0$（**锐化/压熵**）；反之若抬高尾词、压低主流词，则 $\mathrm{Cov} < 0 \implies \delta H_T(t) > 0$（**软化/抬熵**）。

---

### 2.4 定理 1（门控 SV 下的精确 ESC 上升定理与符号冲突揭示）

合并引理 1 与引理 2，对带逐位置门控 $\alpha_t = \alpha\cdot g_t$（$g_t \in \{0, 1\}$）的 Steering Vector $v$，ESC 的精确一阶增量满足：
$$\boxed{\delta\,\mathrm{ESC}(v, g) \;=\; \frac{\alpha}{M\,\sigma_T}\sum_{t=1}^{M} g_t\,\underbrace{\big(\tilde{H}_S(t) - r\,\tilde{H}_T(t)\big)}_{e_t}\,\langle \nabla_{h_t} H_T(t),\; v\rangle \;=\; -\frac{\alpha}{M\,\sigma_T}\sum_{t=1}^{M} g_t\,e_t\,\mathrm{Cov}_{p_T(\cdot|t)}\!\big(\log p_T,\; J_t v\big)}$$

从定理 1 直接读出**跨家族 OPD 降 ESC 的机制与两类 token 的符号冲突**：
1. **低熵风格/执行谷 $\mathcal{L} = \{t: H_S(t) \le \tau_S\}$（约占 80%）**：学生高度笃定（$\tilde{H}_S(t) \ll 0$），但跨家族风格摩擦使教师在这些位置产生**假高熵尖峰**（$\tilde{H}_T(t) \gg 0$），导致 **$e_t \ll 0$**。要提高 ESC，必须让这些位置满足 **$\delta H_T(t) < 0$（消除教师假高熵，而不是抬熵！）**。
2. **高熵关键推理分叉位 $\mathcal{H} = \{t: H_S(t) > \tau_S\}$（Top ~20%）**：学生真正不确定（$\tilde{H}_S(t) \gg 0$），此时常出现 **$e_t > 0$**（与 $\mathcal{L}$ **符号相反**！），且这些位置承载核心数学决策，绝不能被降智扰动。
3. **结论**：对全序列用同一个 $v$ 做均匀注入（$g_t \equiv 1$），在 $\mathcal{L}$ 和 $\mathcal{H}$ 上会产生**一阶梯度对冲**，同时伤害 $\mathcal{H}$ 的推理能力；只有把**提取纯化**与**低熵选择性门控**配对，才能让 $g_t e_t \delta H_T(t) > 0$ 同向叠加且零伤推理！

---

## 三、V4 统一方案设计：`Capability-Preserving ESC-Aligned Steer-OPD`

```mermaid
flowchart LR
    R["学生单次 rollout（免费得到每 token 条件熵 H_S(t)）"] --> Split{"按 H_S(t) 划分位置"}
    Split -->|"低熵风格/执行位 L (约 80%)"| L1["提取纯风格/摩擦 SV (零能力混杂)"]
    Split -->|"高熵关键推理位 H (Top 20%)"| H1["gate_t = False (alpha_t = 0)"]
    L1 --> Inj["EasySteer build_spec 逐 token 门控注入"]
    H1 --> Inj
    Inj --> T["冻结教师单前向打分：低熵位消除跨家族摩擦 + KV 适配，高熵关键位保留 100% 原生 35B 推理"]
    T --> Loss["标准传统 OPD Loss: A_t = log p_T(y_t) - log p_S(y_t)"]
```

方案保持极致简洁——**仍然只用传统 OPD loss、零 `0.8B` 在线打分、零 `S0` 锚点、零 Verifier**，仅在 SV 的**提取侧**与**注入侧**做两处正交升级：

### 3.1 提取侧升级：两条严格去能力化的 SV 构造（离线先同台 PK）

#### 路线 V4-A（最纯粹、免教师参考）：`ESC-Aligned Friction SV`（同轨迹风格摩擦对比）
完全不需要预先生成教师参考回答，也不存在任何长度差或能力差：
- 仅在当前学生轨迹的**低学生熵风格位 $\mathcal{L} = \{t : H_S(t) \le \tau_S\}$** 内（天然剔除全部关键推理分叉 token），按教师是否“听懂”分成两组：
  - **风格一致组 $\mathcal{A}$**：$t \in \mathcal{L}$ 且 $H_T(t) \le \tau_T^{\text{low}}$（教师已处于自身分布内）；
  - **假高熵摩擦组 $\mathcal{F}$**：$t \in \mathcal{L}$ 且 $H_T(t) \ge \tau_T^{\text{high}}$（精确对应定理 1 中拉低 ESC 的 $e_t \ll 0$ 假高熵尖峰！）。
- 定义动态方向（配 EMA $\beta=0.85$）：
  $$v_{\text{ESC}}^{(k)} \;=\; \mathrm{unit}\!\Big(\mathbb{E}_{t\in\mathcal{A}}[h_T(t)] \;-\; \mathbb{E}_{t\in\mathcal{F}}[h_T(t)]\Big)$$
- **理论性质**：把假高熵风格摩擦位拉向教师自身的低熵分布内流形 $\mathcal{A}$，在 $e_t < 0$ 的位置**精准实现 $\delta H_T(t) < 0$**——既由定理 1 保证单调推高 ESC，又**不软化反而去噪锐化**教师监督，且 100% 免疫 `4B vs 35B` 能力差混杂。

#### 路线 V4-B（几何去混杂对照）：`Capability-Orthogonalized Style SV`（$v_{\text{style}} \perp v_{\text{cap}}$）
在 V3 已验证有效的 `Prefix-512` 动态方向 $v_{\text{raw}}^{(k)} = \bar{h}_T^{(512)}(y_S^+) - \bar{h}_T^{(512)}(y_T^+)$ 基础上，通过一行 Gram-Schmidt 投影剔除纯能力轴 $v_{\text{cap}}$：
$$v_{\text{style}}^{(k)} \;=\; \mathrm{unit}\!\left(v_{\text{raw}}^{(k)} - \frac{\langle v_{\text{raw}}^{(k)},\, v_{\text{cap}}\rangle}{\|v_{\text{cap}}\|_2^2}\,v_{\text{cap}}\right)$$
其中纯能力轴 $v_{\text{cap}}$ 可取：
1. **无外部模型版**：同学生内部“做对 − 做错”方向 $v_{\text{cap}}^{\text{stu}} = \mathbb{E}[\bar{h}_T(y_S^+) - \bar{h}_T(y_S^-)]$；
2. **离线一次预缓存同族版**：用 `Qwen3.5-35B` vs `Qwen3.5-0.8B` 离线一次提取纯同族能力轴 $v_{\text{cap}}^{\text{fam}} = \mathbb{E}[\bar{h}_T(y_{35\text{B}}) - \bar{h}_T(y_{0.8\text{B}})]$（100% 零跨家族风格差，存为单个 2048 维向量，**训练期零 `0.8B` 显存和打分开销**）。

#### 理论对照上界（仅离线诊断用）：`L39 Closed-Form ESC-Ascent Direction`
利用引理 2 在末层 `L39` 用 `lm_head.weight` 与 Top-16 概率在 **0.05 秒内无反传解析计算** 最速上升方向：
$$v^*_{\text{ESC}} \;=\; \mathrm{unit}\!\left(\sum_{t\in\mathcal{L}} e_t\,\nabla_{h_t} H_T(t)\right)$$
用以量化 ESC 的一阶理论天花板，并检验 $v_{\text{ESC}}$、$v_{\text{style}}\perp v_{\text{cap}}$ 与理论最速方向的几何余弦对齐度。

---

### 3.2 注入侧升级：`Low-$H_S$ Entropy-Gated Injection`（只纠风格、绝对保推理）

- **零额外计算**：学生在正常 vLLM rollout 时已自动输出每个 token 的 Top-16 logprob，直接得到逐 token 条件熵 $H_S(t)$；
- **零新算子开发**：现有 [easysteer_static.py](../src/steer_opd/easysteer_static.py) 的 `build_spec(row, gates, vectors, ...)` **原生支持逐 token 布尔掩码 `gates`**（只需把硬编码的 `[True] * N` 替换为通过对齐映射后的 `gate_t = (H_S(t) <= τ_S)`，例如保留学生熵后 80% 位置注入、**放行 Top-20% 高熵关键推理分叉位 `gate_t = False`**）；
- **KV 级联优势**：因为低熵风格前缀 $s < t$ 已在 `L35` 完成了风格纠偏，当教师推进到高熵关键推理位 $t \in \mathcal{H}$ 时，其上文 KV 表征已经完成风格适应，同时在 $t$ 位置本身 `gate_t = False` 施加**零直接扰动**，兼得“语境去摩擦”与“100% 原生 35B 推理决策”。

---

## 四、V4 验证路线（先离线验真，过门槛后再快测实训）

为彻底告别盲目搜参，所有 V4 候选必须按顺序通过以下两道低成本关口：

### 关口 1：3 分钟离线科学验真（479 条 S0-v2 轨迹，单次 EasySteer 加载）
同屏对比 `Vanilla`、`V3 均匀 L35 Prefix-512`、`V4-A (ESC-Aligned Friction SV)`、`V4-B (v_style ⊥ v_cap)` 及 `L39 闭式理论对照`，每类各测 **全位置** vs **低熵门控（放行 Top-20% 高熵位）**，核心检验 4 项硬指标：
1. **几何诊断**：实测 $\cos(v_{\text{raw}}, v_{\text{cap}})$（量化现版 SV 究竟混入了多少能力降智分量）与 $\cos(v_{\text{ESC}}, v^*_{\text{ESC}})$；
2. **整体 `ESC`（主指标）**：验证是否明显突破 V3 单层 `0.8547`（中位）/ `0.8488`（均值）；
3. **分桶解耦度（V4 核心判据）**：
   - **低熵风格摩擦位（$e_t \ll 0$）**：教师假高熵 $H_T$ 与无效大负优势 `A < -1` 的压降幅度（越大越好）；
   - **Top-20% 高熵关键推理位**：教师分布 KL / Top-16 偏移量（**越接近 0 越保推理！**）；
4. **教师独立能力红线**：胜出方向必须通过 `MATH-100` 教师独立解题复核（与未注入基线 `96–97%` 持平不掉点）。

### 关口 2：2-step 16K 双基准快测（`MATH-100 + AIME2025 avg@4`）
- 仅挑选关口 1 全面胜出的 **1–2 个最优 V4 方案**，在完全相同的 `16K, 2-step, lr=1e-5, batch=32×4, seed=42` 协议下正面 PK `Vanilla (MATH 90% / AIME 34.17%)` 与 `V3 冠军 (MATH 89% / AIME 36.67%)`；
- 目标：**`ESC` 显著高于 Vanilla + `MATH-100 ≥ 90%` 且 `AIME2025 avg@4 > 36.67%` 双线超越**，随后再进入正式多步（`lr=1e-6`, Step 16/32）全量验证。

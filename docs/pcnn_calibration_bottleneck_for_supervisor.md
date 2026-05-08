# PCNN 漂移校准：当前瓶颈分析（供导师讨论）

**日期**：2026-04-24
**实验**：PCNN 50 窗 × 5 seeds × 5 方法，Nandi A100，已完成
**目标读者**：对 Bayesian filtering / 光子 NN 不熟悉，但能看懂基本线性代数

---

## 1. 前因：我们想解决什么问题？

**光子神经网络（PCNN）**用集成光学芯片的微环谐振器（micro-ring resonator, MRR）做矩阵乘法，理论上比 GPU 省电 100–1000 倍。但芯片上的微环参数（共 3136 个相位 $\theta_i$）会随时间**漂移**：热噪声、机械形变、激光波长抖动，每秒都在改变。

**后果**：一个训练好的 PCNN 分类器精度会随时间下降。我们的实验里：
- $w=0$（刚校准完）精度 = 86.5%（接近 oracle 88.4%）
- $w=50$ 漂移约 50 步后精度 = **12%（随机水平）**

**我们的任务**：在线跟踪漂移，从观测估计 $\theta_i$，持续校准分类器。目标是让精度长期接近 oracle。

**类比**：想象一台刚校准好的电子秤，但它的弹簧每分钟都在变长。你不能每分钟拆开重新校准，只能在外面放标准砝码（探针）观察读数，反推弹簧当前的长度（参数 $\theta$），然后在读数上做数学补偿。

---

## 2. 数学模型：状态空间表述

### 2.1 隐状态（latent state）

对每个微环 $i \in \{1, \ldots, d\}$，$d=3136$，隐状态 $z_i \in \mathbb{R}$ 是该环偏离"出厂标定"的**相位偏移**（radians）。整个芯片的状态向量：

$$
\mathbf{z}_w \in \mathbb{R}^{3136}, \quad w = 0, 1, 2, \ldots, 49
$$

$w$ 是"窗口"索引（可理解为时间步）。

### 2.2 漂移模型（过程方程）

每窗口随机游走：

$$
\mathbf{z}_w = \mathbf{z}_{w-1} + \boldsymbol{\epsilon}_w, \quad \boldsymbol{\epsilon}_w \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{step}}^2 \mathbf{I})
$$

**关键数值**：$\sigma_{\text{step}} = 0.03$ rad / 窗口。对应的累积漂移（到第 $w$ 窗）：

$$
\|\mathbf{z}_w - \mathbf{z}_0\| \sim \sqrt{w \cdot d} \cdot \sigma_{\text{step}}
$$

单维度累积 std：$\sigma_{\text{cum}}(w) = \sqrt{w} \cdot 0.03$。

| $w$ | $\sigma_{\text{cum}}$ (rad) | $\sigma_{\text{cum}} / (\pi/2)$ |
|---|---|---|
| 1 | 0.030 | 1.9% |
| 10 | 0.095 | 6.0% |
| **20** | **0.134** | **8.5%** |
| 50 | 0.212 | 13.5% |

$\pi/2$ 是 cos(·) 曲率"一象限"，作为非线性显著的参考尺度。

### 2.3 观测模型（测量方程）

给芯片一个测试输入光场 $\mathbf{x}$（一张 MNIST 图片），输出是探测器强度向量：

$$
\mathbf{y}_w = \mathbf{h}(\mathbf{z}_w; \mathbf{x}) + \boldsymbol{\eta}_w, \quad \boldsymbol{\eta}_w \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{obs}}^2 \mathbf{I})
$$

**关键点**：$\mathbf{h}(\cdot)$ **非线性**。每个微环的传输函数是 Lorentzian，对我们的工作点可以近似成：

$$
T_i(z_i) \approx \cos^2\left(\phi_0 + z_i\right) + \text{(detuning terms)}
$$

**这个 $\cos^2$ 是核心麻烦**。它在 $z_i=0$ 附近（刚校准完）局部接近线性，但漂移 $|z_i|$ 变大后曲率越来越显著。

$\sigma_{\text{obs}} = 0.01$ 是探测器噪声标准差。

### 2.4 目标

在每个窗口 $w$，给定历史观测 $\mathbf{y}_{1:w}$，估计后验：

$$
p(\mathbf{z}_w \mid \mathbf{y}_{1:w})
$$

然后用后验均值 $\hat{\mathbf{z}}_w$ 做校准（把分类器第一层的权重"反扭回去"，抵消漂移影响）。

---

## 3. 我们的解法：IEKF + sign-breaking

**Iterated Extended Kalman Filter (IEKF)**：把非线性的 $\mathbf{h}(\cdot)$ 在当前估计点 $\tilde{\mathbf{z}}$ 做一阶泰勒展开，当作线性问题处理：

$$
\mathbf{h}(\mathbf{z}) \approx \mathbf{h}(\tilde{\mathbf{z}}) + \mathbf{J}(\tilde{\mathbf{z}}) \cdot (\mathbf{z} - \tilde{\mathbf{z}})
$$

其中 $\mathbf{J} = \partial \mathbf{h} / \partial \mathbf{z}$ 是 Jacobian。线性化后做标准 Kalman 更新，再把更新后的 $\tilde{\mathbf{z}}$ 作为新的展开点重新线性化——如此迭代 3 次。

**Sign-breaking**：$\cos^2$ 是偶函数，所以 $z$ 和 $-z$ 给同样观测（identifiability 问题）。办法是在两个波长 $\lambda$ 和 $\lambda + \Delta\lambda$ 各观测一次，打破对称性。我们用 $\Delta\lambda = 0.5$ nm。

**效果**（5 seeds × 50 windows）：
- $w = 0$：cal = 87.2%（几乎重现 oracle 88.5%）
- $w = 9$：cal = 75.2%，uncal = 39.0% → **+36 pp**（最佳峰值）
- $w = 20$：cal 开始追不上 oracle 的下滑 → **问题开始**
- $w = 49$：cal = 15.2%，uncal = 12.6% → **仅 +2.6 pp**

（图示：`outputs/pcnn_pilot_hybrid/nandi_50w_fab/figs/fig5_champion_iekf_sign.png`）

---

## 4. 核心瓶颈：late-window collapse 的数学根因

### 4.1 线性化误差的 scaling

泰勒展开有高阶项：

$$
\mathbf{h}(\mathbf{z}_{\text{true}}) = \mathbf{h}(\tilde{\mathbf{z}}) + \mathbf{J} \Delta + \frac{1}{2} \Delta^\top \mathbf{H} \Delta + O(\|\Delta\|^3)
$$

其中 $\Delta = \mathbf{z}_{\text{true}} - \tilde{\mathbf{z}}$，$\mathbf{H}$ 是 Hessian。IEKF 丢掉二阶项，产生**线性化偏差**：

$$
\text{bias}(\hat{\mathbf{z}}_w) \sim \|\Delta\|^2 \cdot \kappa(\mathbf{h})
$$

$\kappa(\mathbf{h})$ 是 $\mathbf{h}$ 的局部曲率。对 $\cos^2(z)$：

$$
\frac{d^2}{dz^2} \cos^2(z) = -2\cos(2z) \quad \Rightarrow \quad \kappa \sim 2 \text{ (量级)}
$$

即 curvature 本身 $O(1)$，但乘上 $\|\Delta\|^2$ 就会爆炸。

### 4.2 信息累积 vs 偏差累积的竞争

**每窗口获得的信息**（Fisher information）：

$$
\mathbf{I}_{\text{obs}}(w) = \frac{1}{\sigma_{\text{obs}}^2} \mathbf{J}^\top \mathbf{J} \quad \text{(bounded, 与 } w \text{ 无关)}
$$

这是探针/观测设计决定的，有**上界**。我们的 memory 记录：single-window CRLB 在所有 $w$ 上都足够。

**每窗口的线性化偏差**（在 prior mean 附近展开，而 prior mean = posterior mean of $w-1$）：

$$
\|\Delta_w\|^2 \sim \underbrace{\text{cumulative drift}^2}_{\sim \sigma_{\text{step}}^2 \cdot w \cdot d} + \underbrace{\text{previous bias}^2}_{\text{accumulates}}
$$

**关键对比**：

| 量 | scaling | 在 $w=49$ 的量级 |
|---|---|---|
| 观测信息 / 窗 | $O(1)$ | 常数 |
| 线性化偏差 / 窗 | $O(\sigma_{\text{step}}^2 \cdot w)$ | $0.03^2 \cdot 49 \approx 0.044$ |
| 估计误差（稳态） | $\sim \text{bias}/I$ | 增长 |

**结论**：偏差**线性**增长 $w$，信息**不增长**。早期（$w$ 小时）信息压过偏差，后期反过来。交叉点在我们的数据里约 $w \approx 20$。

### 4.3 简化的一维直觉模型

把问题浓缩成一维：

$$
z_w = z_{w-1} + \epsilon_w, \quad y_w = \sin(z_w) + \eta_w
$$

- 初始 $z_0 = 0$：$\sin(z) \approx z$，EKF 完美工作
- 漂移累积 $|z_w| > 0.5$ 后：$\sin(z) \neq z$，曲率 $|\sin''(z)| = |\sin(z)|$ 变大
- 如果 $\sin(z_w) \approx \sin(z_w + \pi) = -\sin(z_w + \pi)$，EKF 可能锁到错误的 mode

实际 PCNN 是 3136 维、$\cos^2$ 而非 $\sin$、多探针多波长，但机制相同。

---

## 5. 可用杠杆（下一步待讨论）

| 方案 | 攻击的机制 | 代价 | 预期 |
|---|---|---|---|
| **A. 加 IEKF 迭代**（`iekf_iter 3→8`） | 让 $\tilde{\mathbf{z}}$ 更接近 $\mathbf{z}_{\text{true}}$，缩小 $\|\Delta\|$ | 单 seed 多 ~1 min | 有效上界：线性化完全收敛也无法消除 $\kappa \cdot \|\mathbf{z}_{\text{true}} - \mathbf{z}_{\text{prior}}\|^2$ 那一项 |
| **B. 多 $\Delta\lambda$ 探针** | 增加单窗 Fisher 信息，减小 $\|\Delta\|$ 的同时探针曲率 $\kappa$ 被"平均掉" | 观测成本 3×，代码改动 | memory 显示多探针对单窗 rank 无助；但在 late window 的高曲率区可能帮助 |
| **C. Unscented Kalman (UKF)** | 用 sigma points 做**非线性传播**，不依赖泰勒展开 | 代码改动较大 | 理论上消除 $O(\|\Delta\|^2)$ 偏差，但计算 $O(d)$ → $O(d)$ sigma points 在 $d=3136$ 下昂贵 |
| **D. 粒子滤波 / 变分 non-Gaussian posterior** | 完全抛弃高斯假设 | 非常大 | 最通用，但当前 paper scope 过大 |

**推荐验证顺序**：
1. **先试 A**：零代码改动，1 seed × 30w 本地验证（~5 min）
2. **若 A 不够**：实现 B 的多波长堆叠（代码改动 ~50 行）
3. **C/D** 放入 Discussion future work

---

## 6. 与 Nature paper 叙述的关系

本工作的 §2.3 声称"physics-informed Bayesian calibration 架构通用"。Clements/Reck/MRR/PCNN 四种架构都在 fab prior 下得到有效校准。PCNN 是四者中**非线性最强**（$\cos^2$ vs Clements 的线性 unitary）的一个，late-window collapse 是其特有的算法限制。

**论文定位**：
- **当前主张**：IEKF+sign-breaking 是 PCNN 的 best-known 方法，在前 20 窗恢复 ~80% oracle-gap
- **边界**：late windows 的性能下降是**已知**限制，归因于 cos 非线性的线性化误差
- **Discussion / future work**：UKF / 粒子滤波作为超出本文范围的扩展

---

## 7. 讨论要点（建议问导师）

1. 是否应该用 A 方案尝试把稳定窗口从 20 推到 30+？
2. Paper 该把 **"late-window degradation"** 作为**已发现的限制明确承认**，还是隐藏在补充材料里？
3. UKF/particle filter 是否值得在 Discussion 里点名？
4. 是否需要在**理论贡献**部分写一段 "linearization error vs Fisher information competition" 的 scaling 分析（§4.2）？

---

## 附：复现信息

- 运行目录：`outputs/pcnn_pilot_hybrid/nandi_50w_fab/`
- 主实验：`main/{baseline,kalman-pool,adaptive-probes,sign-breaking,iekf-sign}/seed{0..4}/*.json`
- 先验消融：`ablation/{fab,weak,no_prior}/seed{0..2}/*.json`
- 可视化：`figs/fig[1-5]_*.png`
- 代码入口：`experiments/pcnn_pilot/smoke_50w_methods.py`
- 先验来源：`fabricated_prior/n_eff/mrr_prior_samples.npz` → `phi_rad` 列，$\sigma_\theta = 0.183$ rad

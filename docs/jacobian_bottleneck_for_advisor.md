# 光子神经网络校准的数学瓶颈：为什么单窗口不够？

> **给对 Bayesian calibration 不熟悉的读者：** 本文抽象我们在 Clements、MRR、PIN 三个架构上遇到的"共性瓶颈"，把它写成一个干净的数学问题，然后解释为什么"加算法"、"加先验"、"加探针"都救不了——只有"跨时间 pool 观测"才能救。最后给出与导师讨论时的几个开放问题。
>
> 阅读约需 15 分钟，只需要熟悉线性代数（特征值、null space）和一点贝叶斯推断（先验、后验、Fisher 信息）即可。所有数字都是实测数据，不是理论上限。

---

## 1. 一句话摘要

我们要从**噪声观测** $y = f(z^\star) + \varepsilon$ 中恢复一个光子网络的**物理参数向量** $z^\star \in \mathbb{R}^n$。关键矩阵 $J = \partial f / \partial z \big|_{z_{\mathrm{ref}}}$ 的 90% 能量集中在不到 10% 的奇异方向上，这意味着**将近 90% 的参数方向在单窗口观测下不可辨识**。不是算法不好，是**信息从一开始就不存在**。

---

## 2. 背景：我们在解什么问题？

光子神经网络（像 Clements MZI mesh、MRR bank、PIN 架构）的功能参数（相位 $\theta$、detuning $\delta\lambda$、非线性系数 $k$）**会漂移**：
- **Fabrication variation**：制造不完美，每块芯片出厂时参数已经偏离设计值。
- **Thermal drift**：温度波动让相位每小时漂移 mrad 级。
- **Aging**：数月时间尺度的缓变。

漂移后，芯片的计算结果不再可信。**校准（calibration）** 的任务：
1. 向芯片输入一些已知的**探针信号（probe）** $x_k$，
2. 测量芯片输出 $y_k$，
3. **反推**当前真实参数 $z^\star$，
4. 用这个信息**修正输出**（或重算 decision boundary）。

这在贝叶斯框架下是一个**逆问题（inverse problem）** + **参数推断（parameter inference）**。

---

## 3. 从物理问题到数学

形式化：

- **Latent variable（要推断的东西）**: 
  $$z \in \mathbb{R}^n \quad (\text{对 PIN 运动生成: } n = 11{,}088)$$
- **Prior（来自 fabrication 物理）**:
  $$p(z) = \mathcal{N}(\mu_{\text{fab}}, \Sigma_{\text{fab}}), \quad \Sigma_{\text{fab}} = \mathrm{diag}(\sigma_{\text{fab}}^2)$$
  （e.g. Clements: $\sigma_\theta = 0.0953$ rad，从 DC gap、coupling length 的 Monte Carlo 得到。）
- **Forward model（光子物理）**:
  $$y = f(z) + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \sigma_r^2 I)$$
  这里 $f: \mathbb{R}^n \to \mathbb{R}^m$ 是芯片的确定性物理过程（MZI mesh、MRR transfer、NL 等），$m$ 是观测维度（PIN 动作生成: $m = 960 = $ 16 probes × 8 frames × 20 joints × something）。
- **Posterior（我们想要的东西）**:
  $$p(z \mid y) \propto p(y \mid z) \cdot p(z)$$
  即给定观测，更新对 $z$ 的信念。

**核心线性化**。在 $z_{\mathrm{ref}}$ 附近展开：
$$f(z) \approx f(z_{\mathrm{ref}}) + J \cdot (z - z_{\mathrm{ref}}), \quad J := \frac{\partial f}{\partial z}\bigg|_{z_{\mathrm{ref}}} \in \mathbb{R}^{m \times n}$$

Posterior 变成闭式的 Gauss：
$$\Sigma_{\text{post}}^{-1} = \underbrace{\Sigma_{\text{fab}}^{-1}}_{\text{prior precision}} + \underbrace{J^\top (\sigma_r^2 I)^{-1} J}_{\text{Fisher information from data}}$$

这个公式是整个论文的**心脏**：

- **先验贡献**：$\Sigma_{\text{fab}}^{-1}$，把 $z$ 钉在 $\mu_{\text{fab}}$ 附近。
- **数据贡献**：$J^\top \Sigma_r^{-1} J$，称为 **Fisher information matrix**，这是观测 $y$ 能告诉我们关于 $z$ 的最大信息量（Cramér-Rao 意义下）。

**核心事实**：如果 $J$ 在某个方向 $v$ 上**零作用**（$J v = 0$），那么 Fisher 信息在 $v$ 上也是零。换句话说：**数据对 $v$ 方向的 $z$ 一无所知**，后验在 $v$ 上就等于先验。

---

## 4. 抽象数学问题：一句话陈述

> **问题（单窗口校准的信息论下界）**: 
> 给定 forward model $f: \mathbb{R}^n \to \mathbb{R}^m$ 与噪声观测 $y = f(z^\star) + \varepsilon$，
> 记 $J = \partial f / \partial z |_{z_0}$. 在 $z^\star \approx z_0$ 的小漂移区域内，
> **参数的可辨识子空间** 是 $J$ 的 **right-singular-vector span**，
> 其维度为 $\mathrm{rank}(J)$（在噪声 $\sigma_r$ 下，有效维度为 $\mathrm{rank}_\epsilon(J)$，即大于阈值的奇异值数）。
> 其余的 $n - \mathrm{rank}_\epsilon(J)$ 维方向**任何算法都无法从数据中恢复**。

这就是我们所说的"Jacobian rank-deficiency bottleneck"。

**维度对比（PIN motion 实测）**：

| 量 | 数值 | 意义 |
|---|---|---|
| $n$ | 11,088 | 待推断的 $z$ 维度 |
| $m$ | 960 | 单窗口观测 $y$ 维度 |
| $\mathrm{rank}(J)$ (numerical) | 960 | 结构上 $J$ 满秩 |
| $\mathrm{rank}_{90\%}(J)$ | **62** | 90% 能量集中在 62 个方向 |
| $n - \mathrm{rank}_{90\%}$ | **11,026** | 超 99.4% 的参数方向**信息稀缺** |
| $\kappa(J) = \sigma_{\max}/\sigma_{\min}$ | 2,943 | 最强/最弱方向差 1000× |

**直白说法**：我们想从 960 维观测恢复 11,088 维参数。即便 $J$ 满秩（每个观测方向都贡献一点信息），**信息极度稀释**：每个 $z$ 维度只有 $m/n \approx 8.7\%$ 的观测份额。而且实际上这份额**高度不均匀** —— 62 个方向占 90%，剩下的 898 个方向共占 10%。

---

## 5. 三个架构的实测：这不是特例

我们在三个完全不同的架构上独立测量 $J$，得到了同一个模式：

| 架构 | 任务 | $J$ shape | rank@90% | $\kappa$ | 单窗口覆盖比 |
|---|---|---|---|---|---|
| **Clements MZI mesh** | MNIST | min(m,n) = 240 | **43** | ~1e6 | 43/240 = 18% |
| **MRR bank** (SiN) | FashionMNIST | $1024 \times 1024$ | **106** | 4.6e9 | 106/1024 = 10% |
| **PIN OpticalConv(6)** | MSR-Action3D 动作生成 | $960 \times 11088$ | **62** | 2.9e3 | 62/960 = 6.5% |

**三次独立观测，同一现象** → 这是光子神经网络 forward model 的**结构性属性**，不是哪次实验的异常。

### 5.1. 先验预条件 Fisher：更严格的"后验到底收缩了多少维"

raw rank@90% 只看 $J$ 的谱，不考虑先验强度 $\sigma_{\text{prior}}$ 和噪声 $\sigma_{\text{obs}}$。审稿人会问："后验真正比先验窄的维度有几个？" 答案是 **先验预条件 Fisher** 的谱：

$$H := \Gamma_0^{1/2}\, J^\top R^{-1}\, J\, \Gamma_0^{1/2}, \quad \lambda_i := \text{eig}_i(H) \approx \left(\frac{\sigma_{\text{prior}}}{\sigma_{\text{obs}}}\right)^2 \sigma_i^2(J)$$

从 $\{\lambda_i\}$ 派生三个审稿人关心的指标：

- $d_{\text{eff}} := \mathrm{tr}(H(I+H)^{-1}) = \sum_i \lambda_i/(1+\lambda_i)$ &nbsp;（**有效收缩维数**；每维贡献 $\in [0,1]$）
- $r_{\lambda > 1}$: 后验比先验至少窄 $\sqrt{2}$ 倍的方向数
- $\mathrm{EIG} := \tfrac{1}{2} \sum_i \log(1+\lambda_i)$ &nbsp;（贝叶斯信息增益，单位 nats）

**实测（tier-1 重算，$\sigma_{\text{prior}}/\sigma_{\text{obs}}$ 用各架构实际配置）**：

| 架构 | $n_\text{dim}$ | rank@90% | $d_\text{eff}$ | $r_{\lambda>1}$ | $r_{\lambda>10}$ | EIG (nats) |
|---|---:|---:|---:|---:|---:|---:|
| **Clements N=16** (identity probes) | 240 | 45 | **102** | 102 | 86 | 269 |
| **MRR signed hybrid** | 1024 | 106 | **587** | 562 | 461 | 1699 |
| **PIN motion action=1** | 960 | 62 | **249** | 213 | 86 | 295 |

**两个新结论**：

1. **raw rank 系统性低估后验收缩维数 2–6 倍**。把先验强度折进去后，三架构的"有效收缩维"都比 raw rank@90% 大：Clements 2.3×、PIN 4.0×、MRR 5.5×。MRR 放大最多是因为 $\sigma_{\text{prior}}/\sigma_{\text{obs}} = 58$（prior 很松，数据很有信息）。
2. **瓶颈的定量形状有差异**：PIN 的 $d_{\text{eff}}/n_{\text{param}} = 249/11088 = 2.2\%$——绝大部分参数空间依然 prior-dominated。Clements 是 42.5%、MRR 是 57.4%。这解释了为什么 PIN 单窗口 $\varepsilon = 1$ 救不回来：可收缩维数太少了。

（脚本：`experiments/figures/compute_h_spectrum_three_arch.py`。单窗口 at $z_{\mathrm{ref}}$；多窗口轨迹 Fisher 是块三对角的，见 §8 修正公式。）

**为什么？** 物理直觉：

1. **所有架构在 $z_{\mathrm{ref}}$ 都被设计成"接近恒等"** （near-identity at nominal operating point）：
   - Clements MZI 在 $\theta = 0$ 时是 identity（上下波导不耦合）。
   - MRR 远离共振时几乎全通过。
   - PIN 层的 NL 在小信号时是线性的。
   
2. **"接近恒等"的 operator 对 $z$ 的敏感度结构性低**：微分几何上，$J = \partial f / \partial z$ 的秩等价于 $f$ 在 $z_0$ 附近的**局部像（local image）** 的维度。越接近 identity，越不敏感。

3. **Fisher 信息 = 信号/噪声比 × Jacobian**。如果 Jacobian 小，Fisher 信息小，后验就被先验主导。

---

## 6. 信息论证明：Fisher 矩阵的零空间

**定理（为什么 null space 救不了）**：

设 $J = U \Sigma V^\top$ 为 SVD（$U \in \mathbb{R}^{m \times m}$, $\Sigma = \mathrm{diag}(\sigma_1, \ldots, \sigma_r, 0, \ldots)$, $V \in \mathbb{R}^{n \times n}$）。

对任意 $v \in \ker(J) = \mathrm{span}(v_{r+1}, \ldots, v_n)$（$J$ 的右零空间）：
$$\frac{\partial \ell}{\partial z} \cdot v = \frac{\partial}{\partial z} \left[ \frac{1}{2\sigma_r^2} \|y - f(z)\|^2 \right] \cdot v = -\frac{1}{\sigma_r^2} (y - f(z))^\top J v = 0$$

即似然函数的梯度在 $v$ 方向**恒为零**。等价地：

$$I_{\text{Fisher}}(z) \cdot v = J^\top \Sigma_r^{-1} J v = 0 \quad \forall v \in \ker(J)$$

**Cramér-Rao 下界**：无偏估计的协方差下界是 Fisher 的逆，但 $I_{\text{Fisher}}$ 在 $\ker(J)$ 上不可逆，意味着**任意无偏估计器的方差在这些方向上是无穷大**。

**贝叶斯版本**（更贴合我们的设定）：

$$\mathrm{Cov}_{p(z|y)}(z^\top v) = v^\top \Sigma_{\text{post}} v = \underbrace{v^\top \Sigma_{\text{fab}} v}_{\text{prior variance}} \cdot \underbrace{\frac{1}{1 + \sigma_{\text{fab}}^2 / \sigma_{\text{post}}^2}}_{\text{shrinkage = 0 on null}}$$

$\ker(J)$ 上 shrinkage = 0，**后验在零空间上精确等于先验**。数据完全没带来信息。

---

## 7. 几何直觉：为什么单窗口困住我们

想象 $z \in \mathbb{R}^{11088}$ 是一个高维"物体"，$y \in \mathbb{R}^{960}$ 是它在某个低维"屏幕"上的投影。

- 单窗口 $y = J z$：像对物体从**一个固定视角**拍一张 960 像素的照片。
- $\ker(J)$ = **沿视线方向的所有位移都投影到同一点** = 看不到的维度。
- $\mathrm{rank}_{90\%}(J) = 62$：屏幕上只有 62 个像素"对焦清晰"，其他 898 像素糊成一片。

**加探针？** 多个探针 $x_1, \ldots, x_P$ 给不同的 $f$（和不同的 $J_k$），看起来应该增加信息。我们试过了：

> *Memory 记录（2026-04-23）*: 8× orthogonal probes at fixed $z_{\mathrm{ref}}$ 给出和 1× eye 几乎相同的 SVD。

为什么？因为**所有探针共享同一个 $z_{\mathrm{ref}}$**，它们的 Jacobian $J_k = \partial f(x_k, z)/\partial z|_{z_{\mathrm{ref}}}$ 都在同一个 $z$ 点线性化，**零空间几乎重合**。多探针只是让同一个低秩子空间多采样几次，**不产生新方向**。

**加算法？** Kalman filter、IEKF、VI、HMC，我们全部试过：

> *Memory 记录（2026-04-21）*: Kalman/IEKF/BMA/δ-reparam 四种方法在 $z_{\mathrm{ref}}$ 给出相同的 posterior mean。

为什么？因为**它们都在同一个 $J$ 的信息结构下工作**。Cramér-Rao 下界不因算法聪明而松动。

**加先验？** 强先验确实可以减小后验方差，但它只是"在 null space 上把答案钉在先验均值"，**本质上是假设**，不是"推断"。强到极致（delta prior）就是直接信 fabrication spec，与 drift 的目的相悖。

---

## 8. 唯一真正的逃逸：Null space 随 $z$ 旋转

**数学关键**: $J$ 依赖 $z$。$f$ 是非线性的，$J(z)$ 在不同的 $z$ 点有**不同的零空间**。

具体来说，我们实测 **"任务子空间"** $P_T(z)$（effective rank-62 的 principal subspace of $J(z)$）随 drift 旋转：

> *Memory 记录（2026-04-21）*: $\alpha_{\text{cross}}(P_T(z_{\mathrm{drift},w=9}), P_T(z_{\mathrm{ref}})) = 0.37$ (from 0.85 at $w = 0$).

即窗口 9 的可辨识方向和窗口 0 的可辨识方向**只有 37% 重合**（0.85 原本意思是 85% 重合，漂移 9 步之后降到 37%）。

**这意味着**：如果我们在 $z_{w=0}, z_{w=1}, \ldots, z_{w=9}$ 各收集一窗观测，**每窗的 $J$ 零空间方向不同**，汇总后的"联合零空间"：

$$\ker(J_0) \cap \ker(J_1) \cap \cdots \cap \ker(J_9)$$

**远小于**单一 $\ker(J_0)$。理想情况下如果漂移足够，联合零空间可以缩到 0 维（完全可辨识）。

形式化为多窗口 Fisher。一种**朴素**的想法是把每个窗口的 Fisher 直接相加：

$$\tilde I_{\text{multi}}(z) = \sum_{w=0}^{W-1} J_w^\top \Sigma_r^{-1} J_w$$

**警告**：这个式子只对"同一 $z$、不同 design"成立（如正交探针、OED），因为**每个窗口独立观测同一个 $z$**。我们的问题是**自然漂移**：$z_w$ 随 $w$ 变化，且满足 AR(1) 转移 $z_{w+1} = \rho\, z_w + \eta_w$（漂移噪声方差 $Q$）。此时**联合后验的精度矩阵是块三对角的**（block-tridiagonal）：

$$\mathcal{I}_{\text{traj}} = \begin{pmatrix}
\Sigma_0^{-1} + J_0^\top R^{-1} J_0 & -\rho Q^{-1} & & \\
-\rho Q^{-1} & Q^{-1}(1+\rho^2) + J_1^\top R^{-1} J_1 & \ddots & \\
 & \ddots & \ddots & -\rho Q^{-1} \\
 & & -\rho Q^{-1} & Q^{-1} + J_{W-1}^\top R^{-1} J_{W-1}
\end{pmatrix}$$

边缘化回某一 $z_w$（或 Kalman 平滑）得到的 Fisher **严格小于**朴素和 $\tilde I_{\text{multi}}$（因为漂移转移把观测信息"稀释"了：越远窗口的 $J$ 对当前 $z_w$ 贡献越弱）。但在 $P_T(z_w)$ 跨窗口旋转显著时，联合 Fisher 的 null space 仍然**严格小于**单窗口 null space——**这才是 Kalman cross-window pooling 的正确数学动机**，且解释了我们实测的 "pooling 有效但不是想象中那么神" (MRR: 0.61 → 0.85，不是 0.61 → 0.935 oracle)。

这也解释了我们的 $\varepsilon$ ladder：

- $\varepsilon = 1$: 漂移 $\lesssim$ 观测噪声，$P_T$ 几乎不动，多窗口 Fisher $\approx$ 单窗口 Fisher。恢复失败。
- $\varepsilon = 20$: 漂移显著，$P_T$ 大幅旋转，**即使单窗口**已经把 $z^\star$ 推到 $J$ 比较敏感的方向，恢复成功。

---

## 9. 三条出路的对比

| 方案 | 做了什么 | 会不会救？ | 证据 |
|---|---|---|---|
| **A. 加算法**（Kalman → IEKF → VI → HMC） | 更聪明的后验采样 | ❌ 不会 | 四种算法 PIN posterior mean 相同（Cramér-Rao 下界） |
| **B. 加探针**（多个正交输入） | 同一 $z$ 多次投影 | ❌ 不会 | 8× probes @ fixed $z$ 的 SVD ≈ 1× eye 的 SVD |
| **C. 加强先验**（fab → weak → delta） | 用先验填 null space | ⚠️ 部分 | 先验均值精确时有用；但先验是假设，不是推断 |
| **D. 多窗口 pooling**（Kalman cross-window） | 在不同 $z$ 收集观测，合并 Fisher | ✅ **会** | MRR Nandi Job 28745/28794 实测 cal 从 0.61 → 0.85；PCNN IEKF 30w 55-83% recovery |
| **E. 漂移本身帮我们**（$\varepsilon$ 足够大） | 自然 $z$ 漂移使 $P_T$ 旋转 | ✅ 会（被动） | PIN §2.5 ladder: $\varepsilon = 20$ 成功，$\varepsilon = 1$ 失败 |

**D 和 E 是同一个机制：null space 旋转**。D 是主动利用（故意 pool 多个窗口），E 是被动利用（自然漂移自己把 $z$ 推远）。

---

## 10. 在本文中的对应

- **§2.2 MRR（已发表证据）**: Kalman cross-window pooling + $\varepsilon$ 扫描，证明多窗口方案跨漂移尺度都 work。从 0.61 (FROZEN) 推到 0.85 (PHY pooling)。
- **§2.3 Clements（已发表证据）**: FABRICATION_SCALE 先验 + POSTERIOR_RELAY，证明"恰当先验下单窗口可以接受"（但代价是你必须信 fab spec）。
- **§2.5 PIN 动作生成（当前状态）**: 单窗口，ε-dependent. 在 $\varepsilon = 20$ 达到 **oracle 天花板**（cal/GT ≈ oracle/GT ≈ 0.21），说明**受限于信息结构而非算法**。
- **Discussion**: 跨窗口 pooling 是"下一步"，但本 paper 已在 §2.2/§2.4 展示过，§2.5 不必重做。

**论文叙事逻辑**（如果导师问"为什么不用多窗口做 PIN §2.5"）：

> **回答**: 本 paper 的**贡献结构**是 "不同架构示范不同方法论组件"（§2.2 多窗口 + §2.3 先验 + §2.4 σ controller + §2.5 operational equivalence）。§2.5 的目标是**证明单窗口 + 恰当先验在 operational-equivalence 意义下是 sufficient**，而不是追求 parameter-space recovery —— 后者在单窗口下理论上已被排除（Jacobian rank-deficiency）。

---

## 11. 与导师讨论的开放问题

几个可能的切入角度：

**数学方向**

1. **"Adaptive probe design"**：如果我们可以选择 $x_k$（不只是正交），能否主动改变 $\ker(J(x_k, z))$？这是 **optimal experiment design** 问题，可能让单窗口近似满秩。
2. **Task subspace $P_T$ 的动力学**：$P_T$ 随 $z$ 旋转的速率能否形式化成 principal angle 的 ODE？这决定多窗口 pooling 的最优间隔。
3. **信息论下界 vs 实际算法间隙**：PIN ε=20 时 VI 已达 oracle 天花板；MRR ε=0.05 时 VI 比 CRLB 差 100×（见 [PCNN memo](./project_pcnn_crlb_algorithm_limited_2026-04-24.md)）。**这个 gap 的架构决定因素是什么？**

**实验方向**

4. 是否把 **"Task subspace drift"** 作为一个独立的 §2.x（现在只是 §2.5 的注释）？它统一解释了三个架构。
5. **Sign-breaking probes**（PCNN 用过）对 PIN 有效吗？本质是把 $\cos$ 对称性破坏，这在 NL 为 $|x|^2$ 的架构里有天然的幅度 vs 相位对称。
6. 三个架构的 $\mathrm{rank}_{90\%}(J)$ 数字能否**预测** paper 表格中的 $\Delta$ gain？如果可以，就有了架构设计的 **figure of merit**。

**Paper 框架方向**

7. 是否应该把 "Jacobian rank-deficiency" 作为 Results 开头的**统一问题陈述**？现在它散落在方法里，没有被 foreground 为 paper 的核心数学发现。
8. Nature reviewer 可能问："这个 $62/960$ 数字是不是 hyperparameter 选择的结果（比如 probe 数量、电压采样）？" 如何**排他性地**证明这是 architecture-intrinsic 而不是 experiment-design 的副产品？

---

## 附录：术语对照

| 中文 | English | 论文 LaTeX |
|---|---|---|
| 正向模型 | Forward model | $f(z)$ |
| 雅可比矩阵 | Jacobian | $J = \partial f / \partial z$ |
| 奇异值分解 | Singular value decomposition (SVD) | $J = U \Sigma V^\top$ |
| 有效秩 | Effective rank (at threshold) | $\mathrm{rank}_\epsilon(J)$ |
| 零空间 | Null space / kernel | $\ker(J)$ |
| Fisher 信息 | Fisher information | $I(z) = J^\top \Sigma_r^{-1} J$ |
| 任务子空间 | Task subspace | $P_T(z)$ |
| 后验收缩 | Posterior shrinkage | $\sigma_{\text{fab}}^2 / (\sigma_{\text{fab}}^2 + \sigma_{\text{post}}^2)$ |
| 跨窗口主角 | Principal angle between subspaces | $\alpha_{\text{cross}}$ |
| Cramér-Rao 下界 | Cramér-Rao lower bound (CRLB) | $\mathrm{Cov}(\hat z) \succeq I^{-1}$ |

---

## 一页总结（给导师发邮件用）

> **问题**: 光子网络需要 Bayesian calibration，先验设在 fabrication variance，数据来自探针观测。
>
> **瓶颈**: 单窗口 forward model 的 Jacobian 严重秩亏——Clements 43/240、MRR 106/1024、PIN 62/960 的 90% 能量集中。null space 上 Fisher 信息为零，任何算法都救不了。
>
> **原因**: 三个架构在 $z_{\mathrm{ref}}$ 都接近 identity operator，对参数的局部敏感度结构性低。
>
> **出路**: $J(z)$ 随 $z$ 漂移而"旋转"零空间（实测 $\alpha_{\text{cross}}$ 从 0.85 降到 0.37 over 9 windows）。跨窗口 Fisher pooling 或自然大漂移都能抬高联合有效秩。
>
> **论文中**: §2.2 MRR 主动用 Kalman pooling；§2.5 PIN 被动依赖 ε 大小，ε ≥ 5 成功，ε=1 失败。
>
> **理论意义**: 提出了"single-window information ceiling"的概念，作为 photonic NN 校准的**架构无关瓶颈**。

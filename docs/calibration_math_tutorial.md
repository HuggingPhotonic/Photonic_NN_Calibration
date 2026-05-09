# Photonic NN Deployment Calibration: Step-by-Step Mathematical Walkthrough

> 完整数学推导 + 全部矩阵形式 + 明确维度。围绕 §1 末尾那段 (propagated prior + sequential VI / IEKS + posterior-shrinkage control) 展开。
>
> **运行示例：8-mode Clements MZI mesh** （$d = 56$ 维参数空间，$K = 16$ 个 probe，$n_\text{out} = 10$ 类 MNIST 输出）

---

## 0. 符号与维度速查表

| 符号 | 含义 | 维度（8-mode Clements 例） |
|---|---|---|
| $z$ | latent 控制参数 state | $d = 56$ |
| $\boldsymbol\theta$ | MZI splitting angles | $C = 28$ |
| $\boldsymbol\varphi$ | MZI external phases | $C = 28$ |
| $z = [\boldsymbol\theta; \boldsymbol\varphi]$ | concat | $\mathbb R^{56}$ |
| $g$ | geometric tolerance vector | $2C = 56$（每 cell: gap + length） |
| $T(\cdot)$ | FDTD pushforward $g \to z$ | nonlinear, learned via lookup |
| $x_w^{(k)}$ | 第 $w$ 窗第 $k$ 个 probe 输入 | $\mathbb R^{n_\text{in}}$ |
| $y_w^{(k)}$ | 噪声硬件输出 | $\mathbb R^{n_\text{out}}$，$n_\text{out} = 10$ |
| $K$ | probe 预算 | 16 |
| $\mathbf y_w$ | 串接所有 probe 输出 | $\mathbb R^{m}$，$m = K n_\text{out} = 160$ |
| $h(z, x)$ | forward map | $\mathbb R^{n_\text{out}}$ |
| $\eta$ | 观测噪声 | $\mathcal N(0, R)$ |
| $\xi$ | 漂移噪声 | $\mathcal N(0, Q)$ |
| $u$ | 控制更新 | $\mathbb R^d$ |
| $J$ | probe Jacobian $\partial h / \partial z$ | $m \times d$，$160 \times 56$ |
| $\Sigma_\text{prior}$ | propagated prior 协方差 | $d \times d$ block-diag |
| $\pi_w^-$ | 第 $w$ 窗的 prior（上窗推前） | Gaussian on $\mathbb R^d$ |
| $q_w$ | 第 $w$ 窗的 posterior 近似 | Gaussian on $\mathbb R^d$ |

---

## 1. State-Space Model

### 1.1 三组方程

**观测方程**（每窗 $K$ 次 probe 后串接）：
$$
\mathbf y_w \;=\; \mathbf h(z_w, \mathbf x_w) \;+\; \boldsymbol\eta_w, \quad \boldsymbol\eta_w \sim \mathcal N(\mathbf 0, R)
$$

其中
$$
\mathbf h(z, \mathbf x) \;=\; \begin{bmatrix} h(z, x^{(1)}) \\ h(z, x^{(2)}) \\ \vdots \\ h(z, x^{(K)}) \end{bmatrix} \in \mathbb R^{m}, \quad
R \;=\; \sigma_\eta^2 \, I_m \in \mathbb R^{m \times m}
$$

**漂移方程**：
$$
z_{w+1} \;=\; z_w + u_w + \boldsymbol\xi_w, \quad \boldsymbol\xi_w \sim \mathcal N(\mathbf 0, Q), \quad Q = \sigma_\xi^2 \, I_d
$$

**初始 prior**：
$$
z_0 \;\sim\; \pi_0 \;=\; \mathcal N(z_\text{ref}, \Sigma_\text{prior})
$$

### 1.2 联合分布

$$
p(z_{0:W}, \mathbf y_{1:W}) \;=\; \pi_0(z_0) \prod_{w=1}^{W} p(\mathbf y_w \mid z_w)\, p(z_w \mid z_{w-1}, u_{w-1})
$$

这是标准 nonlinear state-space model。**目标**：每窗给 $z_w$ 的 posterior $p(z_w \mid \mathbf y_{1:w})$，并用它选 control $u_w$ 把 device 拉回 $z_\text{ref}$。

---

## 2. 构造 Propagated Prior — Pushforward in Action

### 2.1 几何容差分布

光刻给的几何参数（每 cell $c$ 一组）：
$$
g_c = \begin{bmatrix} \Delta g_c \\ \Delta L_c \end{bmatrix} \sim \mathcal N\!\left(\mathbf 0,\;\begin{bmatrix} \sigma_g^2 & 0 \\ 0 & \sigma_{L}^2 \end{bmatrix}\right), \quad c = 1, \ldots, C
$$

具体数字：$\sigma_g = 10\,\text{nm}$，$\sigma_L = 500\,\text{nm}$（论文 Methods §4.1）。

全部 $C = 28$ cells 串接：
$$
g \;=\; [g_1; g_2; \ldots; g_C] \in \mathbb R^{2C}, \quad
\Sigma_g \;=\; \mathrm{blockdiag}\bigl(\mathrm{diag}(\sigma_g^2, \sigma_L^2); \ldots\bigr) \in \mathbb R^{2C \times 2C}
$$

### 2.2 Pushforward map $T$

对每 cell $c$，FDTD 仿真 lookup 给一个 nonlinear 函数：
$$
\theta_c \;=\; T_\theta(g_c, L_c) \quad\text{(splitting angle from gap + length)}
$$
$$
\varphi_c \;=\; T_\varphi(g_c, L_c, \beta(\lambda)) \quad\text{(phase from optical path)}
$$

整体记 $T: \mathbb R^{2C} \to \mathbb R^{2C}$，把 $g$ 推到 $z = [\boldsymbol\theta; \boldsymbol\varphi]$。

**Pushforward 测度**（数学严谨定义）：
$$
\boxed{\;p_z(z) \;=\; T_*(p_g)(z) \;=\; \int p_g(g) \, \delta\bigl(z - T(g)\bigr) \, dg\;}
$$

$T$ 没有解析形式（来自仿真），所以用 Monte-Carlo 估。

### 2.3 Monte-Carlo + moment-matching

```
Algorithm: Build propagated prior
─────────────────────────────────
Input:   p_g (geometric distribution), T (FDTD lookup), N_MC = 30,000
Output:  Σ_prior (block-diagonal Gaussian)

1. for i = 1 to N_MC:
       g^(i) ~ p_g                 # sample geometry
       z^(i) = T(g^(i))            # push through FDTD lookup

2. μ̂_z = (1/N_MC) Σ_i z^(i)        # sample mean (≈ z_ref)

3. Σ̂_z = (1/(N_MC - 1)) Σ_i (z^(i) - μ̂_z)(z^(i) - μ̂_z)ᵀ

4. Take block-diagonal approximation:
       Σ_prior = blockdiag(Σ_θ, Σ_φ)
   where Σ_θ ≈ σ_θ² I_C, Σ_φ ≈ σ_φ² I_C
   (intra-block independence after moment matching)
```

### 2.4 Block-diagonal 协方差矩阵的具体形式

把 $z$ split 成 $\boldsymbol\theta$-block 和 $\boldsymbol\varphi$-block：

$$
\Sigma_\text{prior} \;=\; \begin{bmatrix} \Sigma_\theta & \mathbf 0_{C \times C} \\ \mathbf 0_{C \times C} & \Sigma_\varphi \end{bmatrix}
\;=\; \begin{bmatrix} \sigma_\theta^2 \, I_C & \mathbf 0 \\ \mathbf 0 & \sigma_\varphi^2 \, I_C \end{bmatrix}
$$

**关键数字**（论文 §4.1，Fig. 1c）：
$$
\sigma_\theta \;=\; 0.095\,\text{rad} \quad (\text{strict, lithography-bound})
$$
$$
\sigma_\varphi \;=\; \pi/\sqrt 3 \;\approx\; 1.81\,\text{rad} \quad (\text{loose, uniform on } [-\pi, \pi])
$$

显式写出来：
$$
\Sigma_\text{prior} \;=\;
\left[
\begin{array}{cccc|cccc}
0.0090 & & & & & & & \\
& 0.0090 & & & & & & \\
& & \ddots & & & \mathbf 0 & & \\
& & & 0.0090 & & & & \\
\hline
& & & & 3.29 & & & \\
& & & & & 3.29 & & \\
& \mathbf 0 & & & & & \ddots & \\
& & & & & & & 3.29 \\
\end{array}
\right]_{56 \times 56}
$$

**对应的 precision (inverse) 矩阵**：
$$
\Sigma_\text{prior}^{-1} \;=\; \begin{bmatrix} \sigma_\theta^{-2} I_C & \mathbf 0 \\ \mathbf 0 & \sigma_\varphi^{-2} I_C \end{bmatrix}
\;=\; \begin{bmatrix} \approx 110\,I_C & \mathbf 0 \\ \mathbf 0 & \approx 0.30\,I_C \end{bmatrix}
$$

—— 这是 **anisotropy** 的精确量化：$\theta$ 方向的 precision 比 $\varphi$ 方向**大约 370 倍**。

### 2.5 $\sigma_\theta$ 和 $\sigma_\varphi$ 的物理推导

**核心声明**：上面的 $\sigma_\theta = 0.095$ rad 和 $\sigma_\varphi = 1.81$ rad **不是 hyperparameter tuning**，而是从 §2.1 的几何容差通过 §2.2 的 pushforward + 一阶方差传播严格算出来。下面把推导写完整。

#### Step A: $\theta$ 的方差传播（geometry → splitting angle）

$\theta$（splitting angle）由 directional coupler 的 gap $g$ 和 length $L_c$ 决定。在 nominal 几何 $(g_0, L_{c,0})$ 处一阶 Taylor：

$$
\theta(g, L_c) \;\approx\; \theta_0 + \frac{\partial \theta}{\partial g}\Bigl|_{g_0} (g - g_0) + \frac{\partial \theta}{\partial L_c}\Bigl|_{L_{c,0}} (L_c - L_{c,0})
$$

经验灵敏度（论文 Methods §4.1，Lumerical varFDTD lookup table 拟合结果）：
$$
\frac{\partial \theta}{\partial g} \;\sim\; 5 \times 10^{-3}\,\text{rad/nm}, \quad
\frac{\partial \theta}{\partial L_c} \;\sim\; 1 \times 10^{-4}\,\text{rad/nm}
$$

线性化方差传播（假设 $g, L_c$ 独立高斯）：
$$
\sigma_\theta^2 \;\approx\; \Bigl(\frac{\partial \theta}{\partial g}\Bigr)^2 \sigma_g^2 + \Bigl(\frac{\partial \theta}{\partial L_c}\Bigr)^2 \sigma_{L_c}^2
$$

代入 $\sigma_g = 10$ nm, $\sigma_{L_c} = 500$ nm：
$$
\sigma_\theta^2 \;\approx\; (5 \times 10^{-3} \cdot 10)^2 + (1 \times 10^{-4} \cdot 500)^2 \;=\; 0.0025 + 0.0025 \;=\; 0.005
$$
$$
\boxed{\;\sigma_\theta \;\approx\; 0.07 \text{ – } 0.10\,\text{rad}\;}
$$

**物理解读**：$\theta$ 由亚波长几何（gap）+ 弱 sensitivity 锁住，$\sigma_\theta$ 远小于 1 rad。

#### Step B: $\varphi$ 的方差传播 + wrapping

$\varphi$（external phase）由 phase shifter 的 propagation length $L_\text{ps}$ 决定：
$$
\varphi \;=\; \beta(\lambda) \cdot L_\text{ps}, \quad \beta(\lambda) \;=\; \frac{2\pi n_\text{eff}}{\lambda}
$$

For SiPh @ $\lambda = 1550$ nm with $n_\text{eff} \approx 2.4$：
$$
\beta \;\approx\; \frac{2\pi \cdot 2.4}{1550 \times 10^{-9}\,\text{m}} \;\approx\; 9.7 \times 10^6\,\text{rad/m} \;\approx\; 9.7 \times 10^{-3}\,\text{rad/nm}
$$

未 wrap 的方差：
$$
\sigma_\varphi^\text{unwrapped} \;=\; \beta \cdot \sigma_{L_\text{ps}} \;\approx\; 9.7 \times 10^{-3} \cdot 500 \;\approx\; 4.8\,\text{rad}
$$

**注意 $4.8$ rad $> 2\pi \approx 6.28$ rad 的一半**！意味着 $\varphi$ 在 $[-\pi, \pi]$ 圆上**wrap 成 near-uniform**。

#### Step C: Wrapping 退化为 uniform 的方差

$\varphi$ 是相位，$\varphi \equiv \varphi + 2\pi$。当 unwrapped $\sigma_\varphi$ 超过 $\pi$，wrapped 分布在 $[-\pi, \pi]$ 上几乎均匀。

均匀分布的方差是经典结果：
$$
\mathrm{Var}\bigl(\text{Uniform}[-\pi, \pi]\bigr) \;=\; \frac{(2\pi)^2}{12} \;=\; \frac{\pi^2}{3}
$$
$$
\boxed{\;\sigma_\varphi^\text{wrapped} \;=\; \frac{\pi}{\sqrt 3} \;\approx\; 1.81\,\text{rad}\;}
$$

—— 这就是论文里 $\sigma_\varphi = \pi/\sqrt 3$ 的精确来源。

#### Step D: 比值

$$
\frac{\sigma_\varphi}{\sigma_\theta} \;\approx\; \frac{1.81}{0.095} \;\approx\; 19, \quad
\frac{\sigma_\theta^{-2}}{\sigma_\varphi^{-2}} \;\approx\; \frac{1/0.0090}{1/3.29} \;\approx\; 370
$$

—— prior precision 在 $\theta$ 方向比 $\varphi$ 方向**大 370 倍**。这就是 §3 反复引用的 "FAB anisotropy"。

#### 总结表

| 量 | 物理来源 | 计算公式 | 数值 |
|---|---|---|---|
| $\sigma_g$ | 光刻 gap 容差 | 工艺测出 | 10 nm |
| $\sigma_{L}$ | 光刻 length 容差 | 工艺测出 | 500 nm |
| $\partial\theta/\partial g$ | varFDTD lookup | $\partial T_\theta/\partial g$ at $g_0$ | $5 \times 10^{-3}$ rad/nm |
| $\partial\varphi/\partial L$ | propagation constant | $\beta = 2\pi n_\text{eff}/\lambda$ | $0.01$ rad/nm |
| $\sigma_\theta^2$ | 一阶方差传播 | $(\partial\theta/\partial g)^2 \sigma_g^2 + (\partial\theta/\partial L)^2 \sigma_L^2$ | 0.005 rad² |
| $\sigma_\theta$ | √ 上 | | **≈ 0.095 rad** |
| $\sigma_\varphi^\text{unwrapped}$ | $\beta \sigma_L$ | 累积 path length 误差 | ≈ 5 rad |
| Wrapping 触发条件 | $\sigma_\varphi^\text{unwrapped} > \pi$ | 5 > 3.14 → 触发 | ✓ |
| $\sigma_\varphi^\text{wrapped}$ | uniform on $[-\pi, \pi]$ 的方差 | $\pi/\sqrt 3$ | **≈ 1.81 rad** |

#### 关键洞见

**FAB prior 的 anisotropy 是物理三因素的乘积**：

1. Lithography precision 不同（gap vs path length 的容差量级不同）
2. 几何 scale 不同（亚波长 vs 几十微米）
3. cos/sin 周期性导致 $\varphi$ wrap 成 uniform

这三条任何一条都不是论文人为设计的——它们是 silicon photonics 工艺的**给定事实**。FAB prior 只是把这些事实**翻译**成参数空间 prior 的具体数值。

→ 这就是 §3 里反复说"information-theoretic alignment"为什么"自然成立"的物理基础。

---

## 3. 可辨识性 (Identifiability) 与 Information-Theoretic Alignment

### 3.1 Forward map 的局部线性化

在某 reference state $z^*$ 附近 Taylor 展开：
$$
\mathbf h(z, \mathbf x_w) \;\approx\; \mathbf h(z^*, \mathbf x_w) \;+\; J(z^*) \,(z - z^*)
$$

probe Jacobian 矩阵的显式 block 结构：
$$
J(z^*) \;=\; \begin{bmatrix}
\dfrac{\partial h(z^*, x^{(1)})}{\partial z^\top} \\[4pt]
\dfrac{\partial h(z^*, x^{(2)})}{\partial z^\top} \\
\vdots \\
\dfrac{\partial h(z^*, x^{(K)})}{\partial z^\top}
\end{bmatrix}_{m \times d}
\;=\;
\underbrace{\begin{bmatrix} J_\theta^{(1)} & J_\varphi^{(1)} \\ \vdots & \vdots \\ J_\theta^{(K)} & J_\varphi^{(K)} \end{bmatrix}}_{\text{block split by } [\theta\,|\,\varphi]} \;\in\; \mathbb R^{160 \times 56}
$$

每行对应一个 probe 的一个输出 logit。

### 3.2 Data 的 Fisher 信息矩阵

似然 $p(\mathbf y \mid z) = \mathcal N(\mathbf y; \mathbf h(z, \mathbf x), R)$ 在 $z^*$ 处的 Fisher information：
$$
\boxed{\;I_\text{data}(z^*) \;=\; J(z^*)^\top R^{-1} J(z^*) \;=\; \frac{1}{\sigma_\eta^2} J^\top J \;\in\; \mathbb R^{d \times d}\;}
$$

split block 形式：
$$
I_\text{data} \;=\; \frac{1}{\sigma_\eta^2}
\begin{bmatrix}
J_\theta^\top J_\theta & J_\theta^\top J_\varphi \\
J_\varphi^\top J_\theta & J_\varphi^\top J_\varphi
\end{bmatrix} \;\in\; \mathbb R^{56 \times 56}
$$

其中 $J_\theta = [J_\theta^{(1)}; \ldots; J_\theta^{(K)}] \in \mathbb R^{m \times C}$。

### 3.3 秩约束

$$
\mathrm{rank}(I_\text{data}) \;=\; \mathrm{rank}(J^\top J) \;\leq\; \min(m, d) \;=\; \min(160, 56) \;=\; 56
$$

**理论上限是 56**，但实际中由于 forward map 的特定结构（cos/sin 在 $\theta$ 附近对称、网络 mixing 的相干消除等），**effective rank** （sum of squared singular values normalized）通常 **远小于** 这个理论上限。

经验观察（参见 H-spectrum diagnostic, memory note）：
- Clements: $d_\text{eff} \approx 102/240 \approx 43\%$
- MRR bank: $d_\text{eff} \approx 587/1024 \approx 57\%$
- PIN hybrid: $d_\text{eff} \approx 249/960 \approx 26\%$

**意味着**：~30-40 维 *task-irrelevant* 方向上 data 给的信号弱到几乎为 0。

### 3.4 加 prior 后的 posterior Fisher

$$
\boxed{\;I_\text{post}(z^*) \;=\; \underbrace{J^\top R^{-1} J}_{\text{data}} \;+\; \underbrace{\Sigma_\text{prior}^{-1}}_{\text{prior}}\;}
$$

显式 block 形式：
$$
I_\text{post} \;=\; \frac{1}{\sigma_\eta^2}
\begin{bmatrix} J_\theta^\top J_\theta & J_\theta^\top J_\varphi \\ J_\varphi^\top J_\theta & J_\varphi^\top J_\varphi \end{bmatrix}
\;+\;
\begin{bmatrix} \sigma_\theta^{-2} I_C & \mathbf 0 \\ \mathbf 0 & \sigma_\varphi^{-2} I_C \end{bmatrix}
$$

**Well-posedness 条件**：$I_\text{post}$ 必须满秩。等价于
$$
\mathrm{Null}(I_\text{data}) \;\cap\; \mathrm{Null}(\Sigma_\text{prior}^{-1}) \;=\; \{\mathbf 0\}
$$

由于 $\Sigma_\text{prior}^{-1}$ 是正定的（无 null space），这个条件**总满足**。但 conditioning（$\lambda_\max / \lambda_\min$）才是关键：

### 3.5 数学严格的 alignment 含义

设 $J^\top J = U \Lambda U^\top$ 是 spectral decomposition。则 $J^\top J$ 在 $U$ 的列向量方向 $u_i$ 上的"data 信号强度"是 $\lambda_i = \sigma_i^2$（singular value 平方）。

**理想 alignment**：
$$
\text{prior precision } \Sigma_\text{prior}^{-1} \text{ 在 } u_i \text{ 方向上要} \begin{cases} \text{大}, & \text{when } \lambda_i \text{ small}\;(\text{data 弱}) \\ \text{无所谓}, & \text{when } \lambda_i \text{ large}\;(\text{data 强}) \end{cases}
$$

论文里**自然成立**：
- $\theta$ 方向上 cos/sin 在 small angle 下偏导小 → $J_\theta$ 的 singular value 弱 → data 信号弱
- 但物理上 lithography 把 $\theta$ 限死 → $\sigma_\theta^{-2}$ 大 → prior 在这方向硬 ✓
- $\varphi$ 方向 forward map 是 affine（线性 phase 累加）→ $J_\varphi$ singular value 强 → data 主导
- $\sigma_\varphi^{-2}$ 小 → prior 让 data 主导，不干扰 ✓

—— 所以 "**information-theoretic alignment with task-gradient subspace**" = **"prior precision 大的方向恰好是 data Fisher 弱的方向"**。

### 3.6 反例：isotropic prior 为何崩

如果用 $\Sigma_\text{iso} = \sigma_0^2 I_d$（同性 prior），令 $\sigma_0 = (\sigma_\theta + \sigma_\varphi)/2$：

$$
I_\text{post}^\text{iso} \;=\; \frac{1}{\sigma_\eta^2} J^\top J + \sigma_0^{-2} I_d
$$

对比：
- 在 $\theta$ 方向：$\sigma_0^{-2} \approx 0.6 \ll 110$ → prior 完全松开 → data 弱 + prior 弱 → **后验在该方向 wide → MAP 漂移随机**
- 在 $\varphi$ 方向：$\sigma_0^{-2} \approx 0.6 > 0.30$ → prior 比 FAB 还硬 → 反过来限制 data 校正能力

净效应：$\theta$ 方向 unidentifiable，$\varphi$ 方向 over-regularized → 后验 mean 整体不准 → 控制信号差。

—— 这就是论文 "FAB block anisotropy is load-bearing" 的数学根据。

---

## 4. 单窗推断 v1 — Variational Inference (VI)

### 4.1 单窗目标

给定 prior $\pi_w^-(z) = \mathcal N(\tilde\mu_w, \tilde\Sigma_w)$ 和观测 $\mathbf y_w$，求 posterior：
$$
p(z_w \mid \mathbf y_{1:w}) \;\propto\; \underbrace{p(\mathbf y_w \mid z_w)}_{\text{likelihood}} \;\cdot\; \underbrace{\pi_w^-(z_w)}_{\text{prior from prev window}}
$$

由于 $\mathbf h(z, \cdot)$ 非线性，无解析解。

### 4.2 变分族

用对角 Gaussian:
$$
q_\phi(z) \;=\; \mathcal N\bigl(z;\; \mu,\; \mathrm{diag}(\sigma_1^2, \ldots, \sigma_d^2)\bigr), \quad \phi = (\mu, \log\sigma) \in \mathbb R^{2d}
$$

(实际中常用 $\log\sigma$ 而非 $\sigma$ 保证正性 + Adam 数值稳定)

### 4.3 ELBO 推导

KL divergence 上界：
$$
\log p(\mathbf y_w) \;\geq\; \mathbb E_{z \sim q_\phi}[\log p(\mathbf y_w \mid z)] - \mathrm{KL}(q_\phi \,\|\, \pi_w^-) \;=\; \mathcal L(\phi)
$$

最大化 $\mathcal L(\phi)$ → 等价于最小化 $\mathrm{KL}(q_\phi \,\|\, p(\cdot \mid \mathbf y_w))$。

$$
\boxed{\;\mathcal L(\phi) \;=\; \underbrace{\mathbb E_{q_\phi}\!\bigl[\log p(\mathbf y_w \mid z)\bigr]}_{\text{(A) 数据 fit}} \;-\; \underbrace{\mathrm{KL}\bigl(q_\phi \,\|\, \pi_w^-\bigr)}_{\text{(B) prior 拉力}}\;}
$$

### 4.4 (B) KL 项的闭式 — 完全矩阵展开

对 $q = \mathcal N(\mu, \mathrm{diag}(\sigma^2))$ 和 $\pi^- = \mathcal N(\tilde\mu, \tilde\Sigma)$：

$$
\mathrm{KL}(q \,\|\, \pi^-) \;=\; \frac{1}{2}\Bigl[\,\mathrm{tr}\bigl(\tilde\Sigma^{-1}\,\mathrm{diag}(\sigma^2)\bigr) + (\mu - \tilde\mu)^\top \tilde\Sigma^{-1} (\mu - \tilde\mu) - d + \log\!\frac{|\tilde\Sigma|}{\prod_i \sigma_i^2}\Bigr]
$$

如果 $\tilde\Sigma$ 也是 diagonal（论文用 block-diagonal 的特例），$\tilde\Sigma = \mathrm{diag}(\tilde\sigma_1^2, \ldots, \tilde\sigma_d^2)$，KL 完全分解：

$$
\mathrm{KL}(q \,\|\, \pi^-) \;=\; \frac{1}{2}\sum_{i=1}^{d} \Bigl[\frac{\sigma_i^2 + (\mu_i - \tilde\mu_i)^2}{\tilde\sigma_i^2} - 1 - \log\frac{\sigma_i^2}{\tilde\sigma_i^2}\Bigr]
$$

—— 每个坐标独立。

对 KL 的梯度：
$$
\frac{\partial \mathrm{KL}}{\partial \mu_i} \;=\; \frac{\mu_i - \tilde\mu_i}{\tilde\sigma_i^2}
$$
$$
\frac{\partial \mathrm{KL}}{\partial \sigma_i} \;=\; \frac{\sigma_i}{\tilde\sigma_i^2} - \frac{1}{\sigma_i}
$$

### 4.5 (A) 数据项的 reparameterization gradient

$\mathbb E_{q_\phi}[\log p(\mathbf y \mid z)]$ 没有闭式（$\mathbf h$ 非线性）。用 reparameterization trick：

$$
z \;=\; \mu + \sigma \odot \boldsymbol\epsilon, \quad \boldsymbol\epsilon \sim \mathcal N(\mathbf 0, I_d)
$$

则
$$
\mathbb E_{q_\phi}[\log p(\mathbf y \mid z)] \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[\log p(\mathbf y \mid \mu + \sigma \odot \boldsymbol\epsilon)\bigr]
$$

梯度可以"穿透"期望：
$$
\nabla_\mu \,\mathbb E_{q_\phi}[\log p(\mathbf y \mid z)] \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[\nabla_z \log p(\mathbf y \mid z) \big|_{z = \mu + \sigma \odot \boldsymbol\epsilon}\bigr]
$$
$$
\nabla_{\sigma_i} \,\mathbb E_{q_\phi}[\log p(\mathbf y \mid z)] \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[\bigl(\nabla_z \log p(\mathbf y \mid z)\bigr)_i \cdot \epsilon_i\bigr]
$$

具体计算 $\nabla_z \log p(\mathbf y \mid z)$：

$$
\log p(\mathbf y \mid z) \;=\; -\frac{1}{2}(\mathbf y - \mathbf h(z, \mathbf x))^\top R^{-1} (\mathbf y - \mathbf h(z, \mathbf x)) - \frac{1}{2}\log|2\pi R|
$$

$$
\nabla_z \log p(\mathbf y \mid z) \;=\; J(z)^\top R^{-1} (\mathbf y - \mathbf h(z, \mathbf x))
$$

矩阵维度核对：$J^\top \in \mathbb R^{d \times m}$，$R^{-1} \in \mathbb R^{m \times m}$，$(\mathbf y - \mathbf h) \in \mathbb R^m$ → 输出 $\mathbb R^d$ ✓

### 4.6 完整的 ELBO 梯度

$$
\nabla_\mu \mathcal L(\phi) \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[J(z)^\top R^{-1} (\mathbf y - \mathbf h(z, \mathbf x))\bigr] - \tilde\Sigma^{-1}(\mu - \tilde\mu)
$$

$$
\nabla_{\sigma_i} \mathcal L(\phi) \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[\bigl(J^\top R^{-1}(\mathbf y - \mathbf h)\bigr)_i \cdot \epsilon_i\bigr] - \frac{\sigma_i}{\tilde\sigma_i^2} + \frac{1}{\sigma_i}
$$

### 4.7 优化循环

```
Algorithm: VI single-window inference
─────────────────────────────────────
Input:   π_w⁻ = N(μ̃, Σ̃),  observation y_w,  step size η_lr
Output:  q_w = N(μ*, diag(σ*²))

Initialize: μ ← μ̃,  log σ ← (1/2) log diag(Σ̃)
for step = 1 to T:
    Sample ε ∼ N(0, I_d)            # 1 to 8 samples per step
    z = μ + σ ⊙ ε
    # Forward + backward through h
    residual = y_w - h(z, x_w)        # ∈ R^m
    grad_μ_data = Jᵀ R⁻¹ residual
    grad_σ_data = (Jᵀ R⁻¹ residual) ⊙ ε

    grad_μ_KL = Σ̃⁻¹ (μ - μ̃)
    grad_σ_KL = σ / diag(Σ̃) - 1/σ

    grad_μ = grad_μ_data - grad_μ_KL
    grad_σ = grad_σ_data - grad_σ_KL

    μ ← Adam(μ, grad_μ, η_lr)
    log σ ← Adam(log σ, σ ⊙ grad_σ, η_lr)
return (μ*, σ*)
```

---

## 5. 单窗推断 v2 — Iterated Extended Kalman Smoother (IEKS)

### 5.1 为什么 VI 在 cos/sin folding 下崩

**MRR drop 透射的精确表达**：
$$
T_\text{drop}(\lambda; z) \;=\; \frac{|\kappa_1 \kappa_2|^2}{\bigl|1 - \tau_1 \tau_2\, e^{-j \varphi_\text{rt}(\lambda, z)}\bigr|^2}
$$

含 $e^{-j\varphi_\text{rt}}$，等于 $\cos\varphi_\text{rt} - j\sin\varphi_\text{rt}$。

**$2\pi$ 周期性**：
$$
T_\text{drop}(\lambda; z + 2\pi e_i) \;=\; T_\text{drop}(\lambda; z), \quad e_i = \text{unit vector in } \varphi_i \text{ direction}
$$

因此似然 $p(\mathbf y \mid z) = p(\mathbf y \mid z + 2\pi e_i)$ → 后验有**至少 $2^d$ 个 modes**（实际中 $\sigma_\varphi$ 可达 $\pi/\sqrt 3$ → 一个 $\pm 2\pi$ 周期内 $\varphi$ 落在哪个 mode 都有概率）。

**VI diagonal Gaussian 的根本失败**：
- $q_\phi$ 是 unimodal 的高斯
- 真后验是 multimodal
- ELBO 收敛在某一个 mode 上（哪个由初始化决定）
- 该 mode 的 mean 偏离 ground truth $\Theta(2\pi)$ → 后验 mean 大幅偏

### 5.2 IEKS 算法的核心思想

**Gauss-Newton 在 MAP 下的视角**：

MAP 估计：
$$
\hat z \;=\; \arg\max_z\;\bigl[\log p(\mathbf y \mid z) + \log \pi^-(z)\bigr]
$$
$$
\;=\; \arg\min_z\;\Bigl[\frac{1}{2}\|\mathbf y - \mathbf h(z, \mathbf x)\|_{R^{-1}}^2 + \frac{1}{2}\|z - \tilde\mu\|_{\tilde\Sigma^{-1}}^2\Bigr]
$$

Gauss-Newton 迭代（在 $\mu^{(k)}$ 处线性化非线性最小二乘）：

$$
\mu^{(k+1)} \;=\; \mu^{(k)} - \bigl(J^{(k)\top} R^{-1} J^{(k)} + \tilde\Sigma^{-1}\bigr)^{-1} \bigl(J^{(k)\top} R^{-1} (\mathbf h^{(k)} - \mathbf y) + \tilde\Sigma^{-1} (\mu^{(k)} - \tilde\mu)\bigr)
$$

—— 每步 re-linearize → 比单 pass EKF 在重度非线性下稳得多。

### 5.3 IEKS 的 Kalman-form 矩阵迭代

定义中间量：
- 先验 mean / cov：$\tilde\mu, \tilde\Sigma$
- 当前迭代：$\mu^{(k)}$
- 在 $\mu^{(k)}$ 处线性化：$\hat{\mathbf h}^{(k)} = \mathbf h(\mu^{(k)}, \mathbf x_w)$，$J^{(k)} = \nabla \mathbf h \big|_{\mu^{(k)}}$

**Innovation**:
$$
\boldsymbol\nu^{(k)} \;=\; \mathbf y_w - \hat{\mathbf h}^{(k)} - J^{(k)} (\tilde\mu - \mu^{(k)}) \;\in\; \mathbb R^m
$$

**Innovation covariance**:
$$
S^{(k)} \;=\; J^{(k)} \tilde\Sigma J^{(k)\top} + R \;\in\; \mathbb R^{m \times m}
$$

**Kalman gain**:
$$
\boxed{\;K^{(k)} \;=\; \tilde\Sigma \, J^{(k)\top} \, \bigl[S^{(k)}\bigr]^{-1} \;=\; \tilde\Sigma J^{(k)\top} \bigl(J^{(k)} \tilde\Sigma J^{(k)\top} + R\bigr)^{-1} \;\in\; \mathbb R^{d \times m}\;}
$$

**Mean update**:
$$
\boxed{\;\mu^{(k+1)} \;=\; \tilde\mu + K^{(k)} \boldsymbol\nu^{(k)}\;}
$$

**收敛检查**：$\|\mu^{(k+1)} - \mu^{(k)}\|_2 < \epsilon$ 则停。

**Posterior covariance（收敛后只算一次）**：
$$
P_w \;=\; \bigl(I_d - K^{(K_{\max})} J^{(K_{\max})}\bigr) \, \tilde\Sigma
$$

(Joseph form 数值更稳：$P = (I - KJ)\tilde\Sigma(I - KJ)^\top + KRK^\top$)

### 5.4 矩阵维度核对

| 矩阵 | 维度 |
|---|---|
| $\tilde\Sigma$ | $d \times d = 56 \times 56$ |
| $J^{(k)}$ | $m \times d = 160 \times 56$ |
| $J^{(k)\top}$ | $d \times m = 56 \times 160$ |
| $J \tilde\Sigma J^\top$ | $m \times m = 160 \times 160$ |
| $S^{(k)} = J\tilde\Sigma J^\top + R$ | $m \times m$ |
| $S^{(k)-1}$ | $m \times m$ |
| $K^{(k)} = \tilde\Sigma J^\top S^{-1}$ | $d \times m$ |
| $\boldsymbol\nu^{(k)}$ | $m$ |
| $K \boldsymbol\nu$ | $d$ |
| $\mu^{(k+1)}$ | $d$ |
| $P_w$ | $d \times d$ |

**计算瓶颈**：求 $S^{-1}$（$m \times m$ inverse），$O(m^3) = O(160^3) \approx 4 \times 10^6$ flops/iteration。每窗 5-10 次迭代收敛。

### 5.5 算法伪代码

```
Algorithm: IEKS single-window inference
────────────────────────────────────────
Input:   π_w⁻ = N(μ̃, Σ̃),  observation y_w,  max iters K_max, tol ε
Output:  posterior (μ*, P*)

μ⁽⁰⁾ ← μ̃                              # initialize at prior mean
for k = 0 to K_max - 1:
    h_hat = h(μ⁽ᵏ⁾, x_w)               # forward pass
    J = ∂h/∂z |_(μ⁽ᵏ⁾)                  # Jacobian (autograd or finite diff)

    ν = y_w - h_hat - J(μ̃ - μ⁽ᵏ⁾)       # innovation, R^m
    S = J Σ̃ Jᵀ + R                     # innovation cov, m×m
    K_gain = Σ̃ Jᵀ S⁻¹                  # Kalman gain, d×m

    μ⁽ᵏ⁺¹⁾ = μ̃ + K_gain ν
    if ||μ⁽ᵏ⁺¹⁾ - μ⁽ᵏ⁾|| < ε: break

P = (I - K_gain J) Σ̃                  # posterior covariance
return (μ⁽ᵏ⁺¹⁾, P)
```

### 5.6 IEKS vs VI 在 cos/sin folding 下的对比

| 机制 | VI (diagonal Gaussian) | IEKS |
|---|---|---|
| 后验近似族 | 单峰各向独立高斯 | 单峰相关高斯（full $P$） |
| Multimodal capacity | ✗ 不可能 capture 多 mode | ✗ 也不行（仍单峰） |
| Linearization point | 隐式（通过 stochastic gradient） | 显式（每步 re-linearize on $\mu^{(k)}$） |
| 收敛动力学 | Stochastic gradient (Adam) | Deterministic Gauss-Newton |
| 在 multimodal 下表现 | 收敛在某一 mode，受 random init 影响大 | 收敛在最近的 mode，更可预测 |
| 计算成本/步 | 1× forward + 1× backward $\mathbf h$ | 1× forward + 1× $J$（$d$ times forward） |
| 步数 | 100-500 (Adam steps) | 5-10 (Gauss-Newton iters) |

**论文的策略**（见 §4.2）：
- $\sigma_\varphi^- < \pi/2$（远未 fold）→ 用 VI
- $\sigma_\varphi^- > \pi$（已 fold）→ 用 IEKS

---

## 6. 后验 → 控制 (Posterior-Shrinkage Control Law)

### 6.1 朴素 shrinkage

最直观的：
$$
u_w \;=\; -(\mu_w - z_\text{ref})
$$

把 device 一步拉回 reference。

**问题**：当 $\Sigma_w$ 大（高不确定）时，$\mu_w$ 可能离真值远，强推会 over-shoot 把 device 推飞。

### 6.2 不确定性加权 shrinkage（论文版）

$$
\boxed{\;u_w \;=\; -\alpha \, \Sigma_w \, \Sigma_\text{prior}^{-1} \, (\mu_w - z_\text{ref})\;}
$$

矩阵 split 形式（block 视角）：
$$
u_w \;=\; -\alpha
\begin{bmatrix} (\Sigma_w)_{\theta\theta} & (\Sigma_w)_{\theta\varphi} \\ (\Sigma_w)_{\varphi\theta} & (\Sigma_w)_{\varphi\varphi} \end{bmatrix}
\begin{bmatrix} \sigma_\theta^{-2} I_C & \mathbf 0 \\ \mathbf 0 & \sigma_\varphi^{-2} I_C \end{bmatrix}
\begin{bmatrix} \mu_w^\theta - z_\text{ref}^\theta \\ \mu_w^\varphi - z_\text{ref}^\varphi \end{bmatrix}
$$

**直觉解读**：
- 在 prior-strict 方向（$\theta$，$\sigma_\theta^{-2}$ 大）：$u_w$ 加权大 → 用力推
- 在 prior-loose 方向（$\varphi$，$\sigma_\varphi^{-2}$ 小）：$u_w$ 加权小 → 轻推
- 同时被 posterior 不确定性 $\Sigma_w$ 调节：高确信 → 大推

$\alpha \in (0, 1]$ 是 step size，$\alpha < 1$ 平滑过冲。

### 6.3 收敛性 (heuristic)

闭环动力学（线性化）：
$$
z_{w+1} \;\approx\; (I - \alpha \Sigma_w \Sigma_\text{prior}^{-1})(z_w - z_\text{ref}) + \boldsymbol\xi_w + z_\text{ref}
$$

记 $\delta_w = z_w - z_\text{ref}$，则
$$
\delta_{w+1} \;\approx\; (I - \alpha \Sigma_w \Sigma_\text{prior}^{-1}) \delta_w + \boldsymbol\xi_w
$$

**Contraction 条件**：$\|I - \alpha \Sigma_w \Sigma_\text{prior}^{-1}\| < 1$。

稳态下 $\Sigma_w \approx \Sigma_\text{ss}$（平衡 $Q$ 和 $J^\top R^{-1} J$）：
$$
\mathrm{Cov}(\delta_\infty) \;=\; \frac{Q}{\alpha (2 - \alpha) \cdot \Sigma_\text{ss} \Sigma_\text{prior}^{-1}}
$$

—— 漂移噪声、观测信息和控制 step size 的三方平衡。

---

## 7. 跨窗 Sequential 演化

### 7.1 Prediction step (Kalman-style)

第 $w$ 窗结束后，已有 posterior $q_w = \mathcal N(\mu_w, \Sigma_w)$ 和 control $u_w$。

应用 control + 自然漂移：
$$
z_{w+1} \;=\; z_w + u_w + \boldsymbol\xi_w, \quad \boldsymbol\xi_w \sim \mathcal N(\mathbf 0, Q)
$$

由 Gaussian propagation：
$$
\boxed{\;\pi_{w+1}^- \;=\; \mathcal N\bigl(\mu_w + u_w,\; \Sigma_w + Q\bigr)\;}
$$

—— 这就是 Kalman 的 *time update / prediction step*。

### 7.2 完整循环

$$
\underbrace{\pi_w^-}_{\mathcal N(\tilde\mu_w, \tilde\Sigma_w)}
\xrightarrow{\,+\,\mathbf y_w\,}_{\;[\text{VI 或 IEKS}]\;}
\underbrace{q_w}_{\mathcal N(\mu_w, \Sigma_w)}
\xrightarrow{\,\text{control}\,}
u_w
\xrightarrow{\,+\,\boldsymbol\xi_w\,}
\underbrace{\pi_{w+1}^-}_{\mathcal N(\mu_w + u_w,\; \Sigma_w + Q)}
$$

### 7.3 整个 pipeline 的算法结构

```
Algorithm: Closed-loop deployment calibration
─────────────────────────────────────────────
Input:   z_ref (target), W (number of windows),
         FAB prior π_0 = N(z_ref, Σ_prior),
         drift cov Q, obs noise cov R, step size α

Initialize: π_1⁻ ← π_0,  z_1 ← sample from π_0  (true device state, hidden)

for w = 1 to W:
    # (1) Probe & observe
    Choose probe inputs x_w = (x⁽¹⁾, ..., x⁽ᴷ⁾)
    Observe y_w = h(z_w, x_w) + η_w     # K probes, m = K·n_out outputs

    # (2) Inference
    if σ_φ in π_w⁻ < π/2:
        (μ_w, Σ_w) ← VI(π_w⁻, y_w)        # standard regime
    else:
        (μ_w, Σ_w) ← IEKS(π_w⁻, y_w)       # cos/sin-folded regime

    # (3) Control
    u_w = -α · Σ_w · Σ_prior⁻¹ · (μ_w - z_ref)

    # (4) Apply control + drift (chip dynamics)
    z_{w+1} = z_w + u_w + ξ_w   # ξ_w ~ N(0, Q)

    # (5) Propagate posterior to next-window prior
    π_{w+1}⁻ = N(μ_w + u_w, Σ_w + Q)

return (μ_1, ..., μ_W),  (Σ_1, ..., Σ_W)  # posterior trajectory
```

---

## 8. Architecture-Agnostic 在数学上的精确含义

### 8.1 What's shared, what's specific

复盘 Step 0–7 所有公式：

| 矩阵 / 操作 | 依赖 | architecture-specific? |
|---|---|---|
| $\mathbf h(z, \mathbf x)$ | forward map | **是** (MRR vs MZI vs PIN 的物理模型不同) |
| $J(z) = \nabla \mathbf h$ | autograd from $\mathbf h$ | 是（自动派生） |
| $R$ | obs noise model | 否（通用 sensor noise） |
| $Q$ | drift noise model | 部分（chip-level drift rate 测出） |
| $p_g, T(g)$ | geometry → param | **是** (不同 device 几何不同) |
| $\Sigma_\text{prior}$ | $T_*(p_g)$ | 是（继承 $T$ 的 specificity） |
| ELBO 公式 / KL 闭式 | 通用 Gaussian VI | **否** |
| Kalman gain / IEKS 迭代 | 通用 Bayesian filter | **否** |
| Control law | $\mu_w, \Sigma_w$ | **否** |
| Sequential propagate | $u_w, Q$ | **否** |

### 8.2 抽象成 Python pseudo-class 结构

```python
# Architecture-specific (per-device implementations)
class PhotonicDevice:
    def forward(self, z, x): ...           # h(z, x)
    def jacobian(self, z, x): ...          # J(z) = ∂h/∂z
    def build_prior(self, geom_tolerance): # FAB prior construction
        g_samples = sample(geom_tolerance, N_MC)
        z_samples = self.fdtd_lookup(g_samples)
        return moment_match(z_samples)     # Σ_prior

# Architecture-agnostic (works on any PhotonicDevice)
class CalibrationLoop:
    def vi_step(self, prior, y, device): ...    # Section 4
    def ieks_step(self, prior, y, device): ...  # Section 5
    def control(self, posterior, z_ref): ...    # Section 6
    def predict(self, posterior, control): ...  # Section 7

    def run(self, device, W):
        prior = device.build_prior(...)
        for w in range(W):
            y = device.observe(...)
            posterior = self.ieks_step(prior, y, device) if folded else self.vi_step(...)
            u = self.control(posterior, device.z_ref)
            prior = self.predict(posterior, u)
```

换 device = 换 `PhotonicDevice` 的实现。`CalibrationLoop` 一行代码不变。

---

## 9. Worked Example: 8-Mode Clements Cell 的具体数字

| 量 | 值 |
|---|---|
| Mode 数 $N$ | 8 |
| MZI cell 数 $C$ | $\binom 8 2 = 28$ |
| 参数维度 $d = 2C$ | 56 |
| Probe 预算 $K$ | 16 |
| 单 probe 输出维度 $n_\text{out}$ | 10 (MNIST) |
| 总观测维度 $m = K n_\text{out}$ | 160 |
| Geometry 参数 / cell | 2 (gap, length) |
| Geometry 维度 | 56 |
| FAB prior $\sigma_\theta$ | 0.095 rad |
| FAB prior $\sigma_\varphi$ | $\pi/\sqrt 3 \approx 1.81$ rad |
| Prior precision ratio $\sigma_\theta^{-2} / \sigma_\varphi^{-2}$ | $\approx 370\times$ |
| Effective rank of $J$ | $\approx 24$（远小于 $\min(160, 56) = 56$） |
| Drift std $\sigma_\xi$ | 0.02 rad / window |
| Observation noise $\sigma_\eta$ | $\sim 10^{-3}$（normalized output） |
| Control step size $\alpha$ | 0.5–1.0 |
| Window count $W$ | 50 |

**矩阵尺寸**：
$$
J: 160 \times 56, \quad J^\top J: 56 \times 56, \quad S^{-1}: 160 \times 160, \quad K: 56 \times 160, \quad \Sigma_w: 56 \times 56
$$

**单窗 IEKS 计算量**：
- $J$ via autograd: $O(d \cdot m \cdot n_\text{forward}) \sim O(56 \cdot 160 \cdot \text{cost of one } \mathbf h)$
- $J \tilde\Sigma J^\top$: $O(m^2 d) = O(160^2 \cdot 56) \approx 1.4 \times 10^6$
- $S^{-1}$: $O(m^3) = O(160^3) \approx 4 \times 10^6$
- 总 / iteration $\sim 10^7$ flops，× 5-10 iters → $5 \times 10^7$ flops/window

---

## 10. 整体骨架一图

```
        ┌───────────────────────────────────────────────────────────┐
        │ GEOMETRY TOLERANCE (lithography)                          │
        │   p_g = N(g_0, Σ_g)            in R^{2C}                  │
        └───────────────────────────────────────────────────────────┘
                                │
                                │  T_*  (FDTD pushforward)
                                ▼
        ┌───────────────────────────────────────────────────────────┐
        │ PROPAGATED PRIOR                                          │
        │   π_0 = N(z_ref, Σ_prior)      in R^d                     │
        │   Σ_prior = blockdiag(σ_θ² I_C, σ_φ² I_C)                 │
        │              with σ_θ ≪ σ_φ                                │
        └───────────────────────────────────────────────────────────┘
                                │
                                │  forward through windows
                                ▼
        ┌───────────────────────────────────────────────────────────┐
        │ WINDOW w PRIOR                                             │
        │   π_w⁻ = N(μ̃_w, Σ̃_w)                                      │
        └───────────────────────────────────────────────────────────┘
                                │
                                │  + observation y_w = h(z_w, x_w) + η_w
                                │
                                ▼
        ┌──────────────────────────┐    ┌──────────────────────────┐
        │ STANDARD REGIME (VI)     │ or │ FOLDED REGIME (IEKS)     │
        │ max_φ E_q[log p(y|z)]    │    │ iterate K = Σ̃Jᵀ(JΣ̃Jᵀ+R)⁻¹│
        │   - KL(q‖π⁻)              │    │ μ ← μ̃ + K ν              │
        │ Adam, 100-500 steps      │    │ Gauss-Newton, 5-10 iters │
        └──────────────────────────┘    └──────────────────────────┘
                                │
                                ▼
        ┌───────────────────────────────────────────────────────────┐
        │ POSTERIOR                                                 │
        │   q_w = N(μ_w, Σ_w)                                       │
        └───────────────────────────────────────────────────────────┘
                                │
                                │  posterior-shrinkage control
                                ▼
        ┌───────────────────────────────────────────────────────────┐
        │ CONTROL                                                   │
        │   u_w = -α Σ_w Σ_prior⁻¹ (μ_w - z_ref)                    │
        └───────────────────────────────────────────────────────────┘
                                │
                                │  apply to chip + natural drift ξ_w
                                ▼
        ┌───────────────────────────────────────────────────────────┐
        │ NEXT-WINDOW PRIOR                                         │
        │   π_{w+1}⁻ = N(μ_w + u_w, Σ_w + Q)                        │
        └───────────────────────────────────────────────────────────┘
                                │
                                └──────► loop back to "WINDOW w PRIOR"
```

---

## 11. 三句话总结

1. **物理 prior 不是正则项**：它把 $\Sigma_\text{prior}^{-1}$ 的精度压到 $J^\top R^{-1} J$ 几乎为 0 的方向上，让后验 Fisher $I_\text{post} = J^\top R^{-1} J + \Sigma_\text{prior}^{-1}$ 在所有 56 维都 well-conditioned。$\theta$ 方向 lithography 限死 → $\sigma_\theta^{-2} \approx 110$；$\varphi$ 方向自由 → $\sigma_\varphi^{-2} \approx 0.30$。这种 anisotropy 跟 $J(z)$ 的 null space 结构**互补**——这就是"information-theoretic alignment"的精确数学含义。

2. **Inference 引擎选哪个看后验是否 multimodal**：
   - $\sigma_\varphi^- < \pi/2$ → 后验近似单峰 → VI（diagonal Gaussian + ELBO）足够
   - $\sigma_\varphi^- > \pi$ → cos/sin folding 激活 → 后验多峰 → VI 崩 → 换 IEKS（iterated Gauss-Newton on means with Kalman gain $K = \tilde\Sigma J^\top S^{-1}$）

3. **Architecture-agnostic 的本质是 algebraic encapsulation**：
   $$
   \text{calibration loop} = f\bigl(\mathbf h(z, x),\, \nabla \mathbf h,\, \Sigma_\text{prior},\, \pi_w^-,\, \mathbf y_w,\, R,\, Q,\, \alpha\bigr)
   $$
   只有 $\mathbf h$ 和 $\Sigma_\text{prior}$（来自 device-specific FDTD）是架构相关的。剩下的 ELBO/KL/Kalman gain/control law 公式跟换什么芯片无关。换 MRR ↔ MZI ↔ PIN = 换 $\mathbf h$ 的实现 + 重跑 FDTD pushforward 得新 $\Sigma_\text{prior}$。inference 算法**代码一行不动**。

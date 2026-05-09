# 数学版前置知识回顾

> 想看懂 [`calibration_math_tutorial.md`](./calibration_math_tutorial.md) 但部分概念已经生疏？这份文档把所有用到的数学基础按"现学现忘也能跟上"的难度过一遍。
>
> **预设知识**：本科线性代数（矩阵乘法、转置、求逆）+ 微积分（偏导数、Taylor 展开）+ 基础概率（随机变量、期望）。除此之外的，本文逐一回顾。
>
> **每节结构**：核心定义 → 关键公式 → 直觉 → 在数学版的哪一节用到。

---

## 目录

1. [Notation 约定](#1-notation-约定)
2. [向量、矩阵、维度速查](#2-向量-矩阵-维度速查)
3. [Block 矩阵代数](#3-block-矩阵代数)
4. [多元高斯分布](#4-多元高斯分布-multivariate-gaussian)
5. [条件高斯](#5-条件高斯)
6. [Jacobian 与线性化](#6-jacobian-与线性化)
7. [矩阵的秩与零空间](#7-矩阵的秩与零空间)
8. [SVD（奇异值分解）](#8-svd-奇异值分解)
9. [Pushforward 测度（变量变换）](#9-pushforward-测度-变量变换)
10. [贝叶斯定理与后验](#10-贝叶斯定理与后验)
11. [Fisher 信息矩阵](#11-fisher-信息矩阵)
12. [最大似然 (ML) 与最大后验 (MAP)](#12-最大似然-ml-与最大后验-map)
13. [KL 散度](#13-kl-散度)
14. [Variational Inference 与 ELBO](#14-variational-inference-与-elbo)
15. [Reparameterization Trick](#15-reparameterization-trick)
16. [Newton / Gauss-Newton 方法](#16-newton--gauss-newton-方法)
17. [Kalman Filter 基础](#17-kalman-filter-基础)
18. [Extended Kalman Filter (EKF) 与 Iterated EKF (IEKF)](#18-extended-kalman-filter-与-iterated-ekf)
19. [Stochastic Gradient (Adam 大致原理)](#19-stochastic-gradient-与-adam)
20. [自检题目](#20-自检题目)

---

## 1. Notation 约定

数学版里用的符号习惯：

| 符号 | 含义 |
|---|---|
| $a$ | 标量 (scalar) |
| $\mathbf a$ 或 $a$（粗体或斜体） | 向量 (vector) — 默认列向量 |
| $A$ | 矩阵 (matrix)，大写斜体或正体 |
| $A^\top$ | 转置 |
| $A^{-1}$ | 求逆 |
| $\|\mathbf a\|_2 = \sqrt{\mathbf a^\top \mathbf a}$ | $L^2$ 范数 |
| $\|\mathbf a\|_M^2 = \mathbf a^\top M \mathbf a$ | Mahalanobis 范数（$M$ 是正定矩阵） |
| $\mathbf a \odot \mathbf b$ | 元素逐项乘积 (Hadamard product) |
| $\mathrm{diag}(\sigma_1^2, \ldots, \sigma_d^2)$ | 主对角线为 $\sigma_i^2$ 的对角矩阵 |
| $I_d$ | $d \times d$ 单位矩阵 |
| $\mathcal N(\boldsymbol\mu, \Sigma)$ | 高斯分布，均值 $\boldsymbol\mu$、协方差 $\Sigma$ |
| $\mathbb E[\cdot]$, $\mathrm{Var}[\cdot]$ | 期望、方差 |
| $\mathrm{tr}(A)$ | 迹（对角元素之和） |
| $|A|$ 或 $\det A$ | 行列式 |
| $\nabla_z f$ | $f$ 对 $z$ 的梯度（向量） |

---

## 2. 向量、矩阵、维度速查

### 维度匹配规则

矩阵乘法 $A B$ 要求 $A$ 的列数 = $B$ 的行数：
$$
\underbrace{A}_{m \times d} \cdot \underbrace{B}_{d \times n} \;=\; \underbrace{C}_{m \times n}
$$

转置不改变内容，只翻转行列：$(A^\top)_{ij} = A_{ji}$，所以 $A \in \mathbb R^{m \times d} \Rightarrow A^\top \in \mathbb R^{d \times m}$。

### 内积与外积

向量内积（"点积"）：
$$
\mathbf a^\top \mathbf b \;=\; \sum_i a_i b_i \;\in\; \mathbb R \quad\text{（标量）}
$$

向量外积：
$$
\mathbf a \mathbf b^\top \;\in\; \mathbb R^{d \times d} \quad\text{（矩阵）}
$$

### 二次型 (quadratic form)

$$
\mathbf x^\top M \mathbf x \;\in\; \mathbb R \quad\text{对正定 } M, \text{ 这个值 } \geq 0
$$

**几何意义**：度量 $\mathbf x$ 在矩阵 $M$ 定义的"几何"下的"长度"平方。$M = I$ → 普通欧氏距离平方；$M = \Sigma^{-1}$ → Mahalanobis 距离平方（"按方差加权的距离"）。

**用在数学版**：似然函数里 $\|\mathbf y - \mathbf h(z)\|_{R^{-1}}^2 = (\mathbf y - \mathbf h)^\top R^{-1} (\mathbf y - \mathbf h)$ —— 观测残差按噪声协方差加权。

---

## 3. Block 矩阵代数

把矩阵切成块。例：
$$
A \;=\; \begin{bmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{bmatrix}, \quad A_{ij} \text{ 是子矩阵}
$$

### Block 矩阵乘法

$$
\begin{bmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{bmatrix}
\begin{bmatrix} B_{11} & B_{12} \\ B_{21} & B_{22} \end{bmatrix}
\;=\;
\begin{bmatrix} A_{11}B_{11} + A_{12}B_{21} & A_{11}B_{12} + A_{12}B_{22} \\ A_{21}B_{11} + A_{22}B_{21} & A_{21}B_{12} + A_{22}B_{22} \end{bmatrix}
$$

—— 跟标量矩阵乘法**形式上完全一样**，只要每对相乘的子块维度兼容。

### Block-diagonal 矩阵

$$
A \;=\; \mathrm{blockdiag}(A_1, A_2) \;=\; \begin{bmatrix} A_1 & \mathbf 0 \\ \mathbf 0 & A_2 \end{bmatrix}
$$

性质：
$$
A^{-1} \;=\; \begin{bmatrix} A_1^{-1} & \mathbf 0 \\ \mathbf 0 & A_2^{-1} \end{bmatrix}, \quad \det A = \det A_1 \cdot \det A_2
$$

—— 块独立 → 求逆/行列式只看每块。

**用在数学版**：FAB prior $\Sigma_\text{prior} = \mathrm{blockdiag}(\sigma_\theta^2 I_C, \sigma_\varphi^2 I_C)$ → 推断时各 block 几乎独立处理，省计算。

---

## 4. 多元高斯分布 (Multivariate Gaussian)

### 定义

$d$ 维向量 $\mathbf z$ 服从均值 $\boldsymbol\mu$、协方差 $\Sigma$ 的高斯：
$$
p(\mathbf z) \;=\; \mathcal N(\mathbf z;\, \boldsymbol\mu, \Sigma) \;=\; \frac{1}{(2\pi)^{d/2} |\Sigma|^{1/2}} \exp\!\left(-\frac{1}{2}(\mathbf z - \boldsymbol\mu)^\top \Sigma^{-1}(\mathbf z - \boldsymbol\mu)\right)
$$

### 关键性质

1. **均值与协方差**：$\mathbb E[\mathbf z] = \boldsymbol\mu$, $\mathrm{Cov}(\mathbf z) = \Sigma$
2. **线性变换仍是高斯**：$\mathbf y = A\mathbf z + \mathbf b \Rightarrow \mathbf y \sim \mathcal N(A\boldsymbol\mu + \mathbf b,\, A\Sigma A^\top)$
3. **边际分布是高斯**：从 joint 中"积掉"几个分量，剩下的还是高斯
4. **$d=1$ 退化为标量高斯**：$p(z) = \frac{1}{\sigma\sqrt{2\pi}} \exp(-\frac{(z-\mu)^2}{2\sigma^2})$

### Precision 矩阵

定义 precision = covariance 的逆：$\Lambda = \Sigma^{-1}$。

精度大 = 方差小 = 对该方向"很确信"。

**直觉**：$(\mathbf z - \boldsymbol\mu)^\top \Lambda (\mathbf z - \boldsymbol\mu)$ 是"按 precision 加权的距离平方"——$\Lambda$ 大的方向，偏离 $\boldsymbol\mu$ 一点点都 cost 很大。

**用在数学版**：$\Sigma_\text{prior}^{-1}$（prior precision）出现在 §3 的 Fisher 信息分解 $I_\text{post} = J^\top R^{-1} J + \Sigma_\text{prior}^{-1}$。

### 等高线 = 椭球

$d=2$ 高斯的等高线（等概率密度的点集）是**椭圆**：
- 椭圆中心 = $\boldsymbol\mu$
- 主轴方向 = $\Sigma$ 的特征向量
- 半轴长度 $\propto \sqrt{\lambda_i}$（特征值平方根）

更高维就是椭球。$\Sigma = \sigma^2 I$ → 圆形（各方向同性）；$\Sigma$ 非各向同性 → 椭圆有方向性。

---

## 5. 条件高斯 (Conditional Gaussian)

### 联合高斯的条件分布

设 $(\mathbf z, \mathbf y)$ 联合高斯：
$$
\begin{bmatrix} \mathbf z \\ \mathbf y \end{bmatrix} \sim \mathcal N\!\left(\begin{bmatrix} \boldsymbol\mu_z \\ \boldsymbol\mu_y \end{bmatrix},\; \begin{bmatrix} \Sigma_{zz} & \Sigma_{zy} \\ \Sigma_{yz} & \Sigma_{yy} \end{bmatrix}\right)
$$

那么 $\mathbf z \mid \mathbf y$ 也是高斯：
$$
\boxed{\;\mathbf z \mid \mathbf y \;\sim\; \mathcal N\Bigl(\boldsymbol\mu_z + \Sigma_{zy}\Sigma_{yy}^{-1}(\mathbf y - \boldsymbol\mu_y),\; \Sigma_{zz} - \Sigma_{zy}\Sigma_{yy}^{-1}\Sigma_{yz}\Bigr)\;}
$$

—— 这是 Kalman update 的根源。

### 线性高斯模型的后验

如果 prior $\mathbf z \sim \mathcal N(\tilde{\boldsymbol\mu}, \tilde\Sigma)$，likelihood $\mathbf y \mid \mathbf z \sim \mathcal N(J\mathbf z, R)$（线性 forward + 高斯噪声），后验为：
$$
\mathbf z \mid \mathbf y \sim \mathcal N(\boldsymbol\mu_\text{post}, \Sigma_\text{post})
$$
其中
$$
\Sigma_\text{post}^{-1} \;=\; \tilde\Sigma^{-1} + J^\top R^{-1} J \quad\text{(precision 相加)}
$$
$$
\boldsymbol\mu_\text{post} \;=\; \Sigma_\text{post} \bigl(\tilde\Sigma^{-1}\tilde{\boldsymbol\mu} + J^\top R^{-1} \mathbf y\bigr)
$$

**精确等价的 Kalman gain 形式**：
$$
K \;=\; \tilde\Sigma J^\top (J\tilde\Sigma J^\top + R)^{-1}
$$
$$
\boldsymbol\mu_\text{post} \;=\; \tilde{\boldsymbol\mu} + K(\mathbf y - J\tilde{\boldsymbol\mu}), \quad \Sigma_\text{post} \;=\; (I - KJ)\tilde\Sigma
$$

—— 这是 **数学版 §5 IEKS 用的精确公式**。

**核心直觉**：
- Prior 给一个"猜测 $\tilde{\boldsymbol\mu}$ + 不确定性 $\tilde\Sigma$"
- 观测带来"修正信号 $\mathbf y - J\tilde{\boldsymbol\mu}$"（observed - predicted）
- Kalman gain $K$ 决定"信修正多少"——观测越准（$R$ 小） + prior 越糊（$\tilde\Sigma$ 大）→ $K$ 越大 → 信观测更多

---

## 6. Jacobian 与线性化

### Jacobian 矩阵

对向量函数 $\mathbf h: \mathbb R^d \to \mathbb R^m$，Jacobian 是所有偏导组成的 $m \times d$ 矩阵：
$$
J(\mathbf z) \;=\; \frac{\partial \mathbf h}{\partial \mathbf z^\top} \;=\; \begin{bmatrix} \frac{\partial h_1}{\partial z_1} & \cdots & \frac{\partial h_1}{\partial z_d} \\ \vdots & & \vdots \\ \frac{\partial h_m}{\partial z_1} & \cdots & \frac{\partial h_m}{\partial z_d} \end{bmatrix}
$$

第 $i$ 行 = 第 $i$ 个输出的梯度 (转置).

### 一阶 Taylor 展开

在 $\mathbf z^*$ 附近：
$$
\boxed{\;\mathbf h(\mathbf z) \;\approx\; \mathbf h(\mathbf z^*) + J(\mathbf z^*)(\mathbf z - \mathbf z^*)\;}
$$

—— 把非线性 $\mathbf h$ 在 $\mathbf z^*$ 附近**当线性**用。

### 链式法则

复合函数 $\mathbf h(\mathbf z) = \mathbf f(\mathbf g(\mathbf z))$：
$$
J_h \;=\; J_f \cdot J_g
$$

—— 跟标量求导一样，只是矩阵乘法。

**用在数学版**：§3.1 把 forward $\mathbf h$ 在 $\mathbf z^*$ 线性化得 $J(\mathbf z^*)$，从而能写 Fisher 矩阵；§5.3 IEKS 每步重新算 $J(\boldsymbol\mu^{(k)})$。

---

## 7. 矩阵的秩与零空间 (Rank & Null Space)

### 秩 (rank)

$A \in \mathbb R^{m \times d}$ 的 rank = 线性无关行（或列）的最大数 = $A$ 的列空间维度。

性质：$\mathrm{rank}(A) \leq \min(m, d)$。

### 零空间 (null space, kernel)

$$
\mathrm{Null}(A) \;=\; \{\mathbf x \in \mathbb R^d : A\mathbf x = \mathbf 0\}
$$

是 $\mathbb R^d$ 的子空间，维度 $= d - \mathrm{rank}(A)$（rank-nullity 定理）。

### 几何意义

$A\mathbf x = \mathbf 0$ 意味着 $\mathbf x$ 在 $A$ 的 null space 里 → **$A$ 看不到 $\mathbf x$**：
$$
\mathbf x_1 - \mathbf x_2 \in \mathrm{Null}(A) \;\Longrightarrow\; A\mathbf x_1 = A\mathbf x_2
$$

观测端无法区分 $\mathbf x_1$ 和 $\mathbf x_2$！

**用在数学版**：§3 的核心论点——probe Jacobian $J \in \mathbb R^{m \times d}$，$m < d$ 时 $\mathrm{Null}(J)$ 非平凡。在 null space 里走多远观测端都不变 → unidentifiable。物理 prior 必须**填这个 null space**。

---

## 8. SVD (奇异值分解)

### 定义

任何矩阵 $A \in \mathbb R^{m \times d}$ 可分解为：
$$
\boxed{\;A \;=\; U \Sigma V^\top\;}
$$
其中：
- $U \in \mathbb R^{m \times m}$ 正交（$U^\top U = I_m$），列称为 *left singular vectors*
- $\Sigma \in \mathbb R^{m \times d}$ 对角（除对角外均 0），对角元 $\sigma_1 \geq \sigma_2 \geq \cdots \geq 0$ 称为 *singular values*
- $V \in \mathbb R^{d \times d}$ 正交，列称为 *right singular vectors*

### 几何意义

$A\mathbf v_i = \sigma_i \mathbf u_i$ —— $A$ 把 $V$ 的第 $i$ 列拉伸 $\sigma_i$ 倍变成 $U$ 的第 $i$ 列。

- $\sigma_i$ **大** → $V$ 的第 $i$ 列是 $A$ 的"强方向"（输入小变化 → 输出大变化）
- $\sigma_i$ **小或 0** → $V$ 的第 $i$ 列是 $A$ 的"弱/盲方向"

**对应关系**：
- $\mathrm{rank}(A) = $ 非零 $\sigma_i$ 的个数
- $\mathrm{Null}(A) = $ 对应 $\sigma_i = 0$ 的 $V$ 列向量张成的子空间

### Spectral decomposition (对称矩阵的 SVD)

如果 $A$ 对称半正定（如 $A = J^\top J$），SVD 退化为 spectral decomposition：
$$
A \;=\; V \Lambda V^\top, \quad \Lambda = \mathrm{diag}(\lambda_1, \ldots, \lambda_d), \;\; \lambda_i = \sigma_i^2 \geq 0
$$

—— $V$ 的列是 $A$ 的特征向量，$\lambda_i$ 是特征值（= $\sigma_i^2$）。

**用在数学版**：§3.5 用 $J^\top J$ 的 spectral decomposition 找出"data 强方向"vs"data 弱方向"，然后看 prior precision 是否在弱方向上"硬"。

### 看一眼小例子

$$
A = \begin{bmatrix} 3 & 0 \\ 0 & 0.1 \end{bmatrix}
$$
SVD：$U = V = I$，$\Sigma = \mathrm{diag}(3, 0.1)$。

$\sigma_1 = 3$ 大 → 第一坐标方向上 $A$ 强（输入 1 → 输出 3）
$\sigma_2 = 0.1$ 小 → 第二坐标方向上 $A$ 弱（输入 1 → 输出 0.1）

如果 $A$ 是 probe Jacobian，**要靠 prior 在第二维"强约束"才能定位**。

---

## 9. Pushforward 测度 (变量变换)

### 概念

设 $\mathbf z = T(\mathbf g)$（$T$ 是确定性映射），$\mathbf g$ 服从分布 $p_g$。则 $\mathbf z$ 自动获得"诱导分布"，叫 pushforward：
$$
p_z \;=\; T_*(p_g), \quad p_z(\mathbf z) \;=\; \int p_g(\mathbf g) \, \delta(\mathbf z - T(\mathbf g)) \, d\mathbf g
$$

如果 $T$ 可微且可逆：
$$
p_z(\mathbf z) \;=\; p_g(T^{-1}(\mathbf z)) \cdot |\det J_{T^{-1}}|
$$

### 直觉

把 $\mathbf g$ 看作"原始随机性"，$T$ 是"机器"，$\mathbf z = T(\mathbf g)$ 是"输出"。"$\mathbf z$ 的分布"就是把 $\mathbf g$ 的概率质量沿 $T$ "推"过去。

**示例**：$g \sim \mathcal N(0, 1)$，$z = 2g + 3$（线性 $T$）→ $z \sim \mathcal N(3, 4)$。

### Monte-Carlo 估 pushforward

如果 $T$ 没有解析形式（如 FDTD lookup table），用：
1. 抽 $N$ 个 $g^{(i)} \sim p_g$
2. 算 $z^{(i)} = T(g^{(i)})$
3. 用 $\{z^{(i)}\}$ 的样本均值/协方差估 $p_z$ 的 moment

**用在数学版**：§2 把光刻容差 $p_g$ 推前到 controller parameter prior $p_z$，得到 FAB prior。

### Worked example: $\theta$ 和 $\varphi$ 的方差传播（论文里的 FAB prior 推导）

**输入**：几何容差 $g \sim \mathcal N(0, \sigma_g^2)$ with $\sigma_g = 10$ nm, $L \sim \mathcal N(0, \sigma_L^2)$ with $\sigma_L = 500$ nm，独立。

#### 例 1: $\theta = T_\theta(g, L_c)$ —— gap → splitting angle

$T_\theta$ 是 Lumerical varFDTD lookup table 给的非线性映射。在 nominal $(g_0, L_{c,0})$ 附近一阶 Taylor：
$$
\theta - \theta_0 \;\approx\; \frac{\partial T_\theta}{\partial g}\Bigl|_{g_0}(g - g_0) + \frac{\partial T_\theta}{\partial L_c}\Bigl|_{L_{c,0}}(L_c - L_{c,0})
$$

经验灵敏度：
$$
\frac{\partial T_\theta}{\partial g} \;\approx\; 5 \times 10^{-3}\,\text{rad/nm}, \quad
\frac{\partial T_\theta}{\partial L_c} \;\approx\; 1 \times 10^{-4}\,\text{rad/nm}
$$

**线性化方差传播**（独立高斯输入 → 输出仍近似高斯）：
$$
\sigma_\theta^2 \;\approx\; \Bigl(\frac{\partial T_\theta}{\partial g}\Bigr)^2 \sigma_g^2 + \Bigl(\frac{\partial T_\theta}{\partial L_c}\Bigr)^2 \sigma_L^2
$$
$$
= (0.005 \cdot 10)^2 + (0.0001 \cdot 500)^2 \;=\; 0.0025 + 0.0025 \;=\; 0.005
$$
$$
\sigma_\theta \;\approx\; 0.07\text{–}0.10\,\text{rad}
$$

—— **小于 1 rad，远小于 $2\pi$**。

#### 例 2: $\varphi = T_\varphi(L_\text{ps}) = \beta \cdot L_\text{ps}$ —— path length → phase

这次 $T_\varphi$ 本身是线性的：$\beta \approx 0.01$ rad/nm（silicon photonic @ 1550 nm）。

线性变换的精确方差传播（不需要近似）：
$$
\sigma_\varphi^\text{unwrapped} \;=\; |\beta| \cdot \sigma_L \;=\; 0.01 \cdot 500 \;=\; 5\,\text{rad}
$$

—— **大于 $2\pi \approx 6.28$ rad 的一半**，且远大于 $\pi$。

#### 例 3: Wrapping 退化 — pushforward 的非平凡部分

$\varphi$ 是相位变量，物理上 $\varphi \equiv \varphi + 2\pi$。当 unwrapped 标准差超过 $\pi$，$\varphi$ 在 $[-\pi, \pi]$ 上**几乎均匀分布**。

均匀分布在 $[-\pi, \pi]$ 上的方差（基础概率结果）：
$$
\mathrm{Var}\bigl(\text{Uniform}[-\pi, \pi]\bigr) \;=\; \frac{(2\pi)^2}{12} \;=\; \frac{\pi^2}{3}
$$

所以：
$$
\sigma_\varphi^\text{wrapped} \;=\; \frac{\pi}{\sqrt 3} \;\approx\; 1.81\,\text{rad}
$$

**这是 pushforward 在非线性 / 非可逆映射下的典型行为**：原始几何分布通过 mod $2\pi$ 后变成了完全不同形状的分布，而方差从 5 退化到 1.81。

#### 三步小结

| 步骤 | 公式 | 论文里的数值 |
|---|---|---|
| Geometry tolerance | $\sigma_g = 10$ nm, $\sigma_L = 500$ nm | (光刻测出) |
| $\sigma_\theta$ via Jacobian | $\sqrt{(\partial\theta/\partial g)^2 \sigma_g^2 + (\partial\theta/\partial L)^2 \sigma_L^2}$ | ≈ 0.095 rad |
| $\sigma_\varphi^\text{unwrapped}$ via 线性 $\beta$ | $\beta \sigma_L$ | ≈ 5 rad |
| $\sigma_\varphi^\text{wrapped}$ via uniform | $\pi/\sqrt 3$ (when unwrapped $> \pi$) | ≈ 1.81 rad |

—— 这就是 FAB prior 的 anisotropy $\sigma_\theta \ll \sigma_\varphi$ 完整推导链。**全部用本节方差传播 + uniform 分布方差两个工具即可推出**，没有任何 hyperparameter。

---

## 10. 贝叶斯定理与后验

### Bayes 公式

$$
\boxed{\;p(\mathbf z \mid \mathbf y) \;=\; \frac{p(\mathbf y \mid \mathbf z) \, p(\mathbf z)}{p(\mathbf y)} \;\propto\; p(\mathbf y \mid \mathbf z) \cdot p(\mathbf z)\;}
$$

- $p(\mathbf z)$: prior（观测前对 $\mathbf z$ 的信念）
- $p(\mathbf y \mid \mathbf z)$: likelihood（给定 $\mathbf z$，观测 $\mathbf y$ 的概率）
- $p(\mathbf z \mid \mathbf y)$: posterior（看到 $\mathbf y$ 后对 $\mathbf z$ 的更新信念）
- $p(\mathbf y)$ = $\int p(\mathbf y \mid \mathbf z) p(\mathbf z) d\mathbf z$: evidence（归一化常数）

### 简单例子：用一个观测更新对硬币偏向的信念

Prior: $p(\mathbf z = \text{biased}) = 0.5$
Likelihood: 偏置硬币正面概率 = 0.9，公正硬币 = 0.5
观测到 1 次正面：
$$
p(\text{biased} \mid H) \propto 0.9 \cdot 0.5 = 0.45
$$
$$
p(\text{fair} \mid H) \propto 0.5 \cdot 0.5 = 0.25
$$
归一化：$p(\text{biased} \mid H) = 0.45 / 0.7 \approx 0.64$

—— 一次正面把"偏置"信念从 0.5 提到 0.64。

**用在数学版**：§3 / §4 / §5 全都在算 posterior $p(\mathbf z_w \mid \mathbf y_{1:w})$。VI 和 IEKS 是两种近似算法，因为 calibration 里这个 posterior 没有解析形式。

---

## 11. Fisher 信息矩阵

### 定义

参数 $\mathbf z$ 的 Fisher information matrix：
$$
\boxed{\;I(\mathbf z) \;=\; \mathbb E\!\left[-\frac{\partial^2 \log p(\mathbf y \mid \mathbf z)}{\partial \mathbf z \, \partial \mathbf z^\top}\right]\;}
$$

—— log-likelihood 的负 Hessian 期望。$I(\mathbf z)$ 是 $d \times d$ 对称半正定矩阵。

### 对线性高斯模型的具体形式

$\mathbf y \mid \mathbf z \sim \mathcal N(J\mathbf z, R)$：
$$
\log p(\mathbf y \mid \mathbf z) \;=\; -\frac{1}{2}(\mathbf y - J\mathbf z)^\top R^{-1}(\mathbf y - J\mathbf z) + \text{const}
$$
$$
\frac{\partial^2 \log p}{\partial \mathbf z \partial \mathbf z^\top} \;=\; -J^\top R^{-1} J
$$
$$
\boxed{\;I_\text{data}(\mathbf z) \;=\; J^\top R^{-1} J\;}
$$

### 物理意义

$I(\mathbf z)$ 度量"观测对 $\mathbf z$ 携带的信息量"：
- $I$ 大 → log-likelihood 在 $\mathbf z$ 附近很尖锐 → 数据强烈约束 $\mathbf z$
- $I = 0$ 在某方向 → 该方向上 likelihood 完全 flat → 数据零信息

### Cramér-Rao 下界 (顺带提一下)

无偏估计量 $\hat{\mathbf z}$ 的协方差至少是 $I^{-1}$：
$$
\mathrm{Cov}(\hat{\mathbf z}) \;\succeq\; I(\mathbf z)^{-1}
$$

—— Fisher 信息的逆是"最佳估计精度的极限"。

### 加 prior 之后

后验的 Fisher（也叫 information matrix）：
$$
I_\text{post} \;=\; I_\text{data} + \Sigma_\text{prior}^{-1}
$$

—— **数据信息 + prior 信息 = 后验信息**。

**用在数学版**：§3.2-3.4 推 $I_\text{post}$ 的 block 结构、§3.5 论证 prior 信息和数据信息要 spanning 互补。

---

## 12. 最大似然 (ML) 与最大后验 (MAP)

### Maximum Likelihood (ML)

$$
\hat{\mathbf z}_\text{ML} \;=\; \arg\max_{\mathbf z} \; p(\mathbf y \mid \mathbf z)
$$

—— "选让观测最可能发生的参数"。完全不用 prior。

### Maximum A Posteriori (MAP)

$$
\hat{\mathbf z}_\text{MAP} \;=\; \arg\max_{\mathbf z} \; p(\mathbf z \mid \mathbf y) \;=\; \arg\max_{\mathbf z}\; p(\mathbf y \mid \mathbf z) \, p(\mathbf z)
$$

—— "选让后验最大的参数"。等于 ML 加上 prior 项。

### 取 log 简化

通常优化 $\log p$ 而不是 $p$：
$$
\hat{\mathbf z}_\text{MAP} \;=\; \arg\min_{\mathbf z} \;\bigl[-\log p(\mathbf y \mid \mathbf z) - \log p(\mathbf z)\bigr]
$$

对线性高斯模型：
$$
\hat{\mathbf z}_\text{MAP} \;=\; \arg\min_{\mathbf z} \;\frac{1}{2}\|\mathbf y - J\mathbf z\|_{R^{-1}}^2 + \frac{1}{2}\|\mathbf z - \tilde{\boldsymbol\mu}\|_{\tilde\Sigma^{-1}}^2
$$

—— 加权最小二乘 + 加权正则项。**形式上等同于 ridge regression**。

**用在数学版**：§5.2 把 MAP 表达式当 IEKS 的优化目标，用 Gauss-Newton 求。

---

## 13. KL 散度 (Kullback-Leibler Divergence)

### 定义

两个分布 $q, p$ 的 KL：
$$
\mathrm{KL}(q \,\|\, p) \;=\; \int q(\mathbf z) \log \frac{q(\mathbf z)}{p(\mathbf z)} d\mathbf z \;=\; \mathbb E_{q}\!\left[\log \frac{q(\mathbf z)}{p(\mathbf z)}\right]
$$

性质：
- $\mathrm{KL}(q \,\|\, p) \geq 0$，等号成立当且仅当 $q = p$
- **不对称**：$\mathrm{KL}(q \,\|\, p) \neq \mathrm{KL}(p \,\|\, q)$（不是距离）

### 直觉

$\mathrm{KL}(q \,\|\, p)$ = "用 $p$ 的语言去描述实际服从 $q$ 的事件，多出来的 bits"。

- $q$ 落在 $p$ 几乎为 0 的地方 → 比值 $q/p$ 很大 → KL 很大
- $q$ 严格在 $p$ 的 support 内 → KL 较小

### 两个高斯之间的 KL（闭式！）

$q = \mathcal N(\boldsymbol\mu_1, \Sigma_1)$, $p = \mathcal N(\boldsymbol\mu_2, \Sigma_2)$:
$$
\boxed{\;\mathrm{KL}(q \,\|\, p) \;=\; \frac{1}{2}\Bigl[\mathrm{tr}(\Sigma_2^{-1}\Sigma_1) + (\boldsymbol\mu_2 - \boldsymbol\mu_1)^\top \Sigma_2^{-1}(\boldsymbol\mu_2 - \boldsymbol\mu_1) - d + \log\frac{\det\Sigma_2}{\det\Sigma_1}\Bigr]\;}
$$

如果 $\Sigma_1, \Sigma_2$ 都是 diagonal，每个坐标独立：
$$
\mathrm{KL} \;=\; \frac{1}{2} \sum_{i=1}^d \left[\frac{\sigma_{1,i}^2 + (\mu_{1,i} - \mu_{2,i})^2}{\sigma_{2,i}^2} - 1 - \log\frac{\sigma_{1,i}^2}{\sigma_{2,i}^2}\right]
$$

**用在数学版**：§4.4 ELBO 的 KL 项就用上面这个公式。

---

## 14. Variational Inference 与 ELBO

### 问题动机

想要 posterior $p(\mathbf z \mid \mathbf y)$，但通常没有解析形式（因为 $p(\mathbf y) = \int p(\mathbf y, \mathbf z) d\mathbf z$ 算不出）。

### VI 的策略

引入一个**参数化的近似族** $q_\phi(\mathbf z)$（比如 diagonal Gaussian 用 $\phi = (\boldsymbol\mu, \boldsymbol\sigma)$），找最接近真后验的那个：
$$
\phi^* \;=\; \arg\min_\phi \;\mathrm{KL}\bigl(q_\phi \,\|\, p(\cdot \mid \mathbf y)\bigr)
$$

但这个 KL 仍含 $p(\mathbf y)$ 算不出。**解决方案**：等价地最大化 ELBO（Evidence Lower BOund）。

### ELBO 推导

从 $\log p(\mathbf y)$ 出发：
$$
\log p(\mathbf y) \;=\; \log \int p(\mathbf y, \mathbf z) d\mathbf z \;=\; \log \int q_\phi(\mathbf z) \cdot \frac{p(\mathbf y, \mathbf z)}{q_\phi(\mathbf z)} d\mathbf z
$$

用 Jensen 不等式（$\log$ 是凹函数，$\log \mathbb E[X] \geq \mathbb E[\log X]$）：
$$
\log p(\mathbf y) \;\geq\; \mathbb E_{q_\phi}\!\left[\log \frac{p(\mathbf y, \mathbf z)}{q_\phi(\mathbf z)}\right] \;=\; \mathcal L(\phi)
$$

把 $p(\mathbf y, \mathbf z) = p(\mathbf y \mid \mathbf z) p(\mathbf z)$ 拆开：
$$
\boxed{\;\mathcal L(\phi) \;=\; \mathbb E_{q_\phi}[\log p(\mathbf y \mid \mathbf z)] - \mathrm{KL}(q_\phi \,\|\, p(\mathbf z))\;}
$$

第一项 = "数据 fit"（observation likelihood 的期望）
第二项 = "prior 拉力"（KL 鼓励 $q$ 不偏离 prior 太远）

**最大化 ELBO ⟺ 最小化 KL(q || posterior)**。

### Bias 来源

VI 的 $q_\phi$ 是受限的（如 diagonal Gaussian），不能完美匹配真后验。所以 VI 给的是一个 **best-in-family approximation**，而不是真后验。

**用在数学版**：§4.3-4.6 完整展开 ELBO + 各项梯度。

---

## 15. Reparameterization Trick

### 问题

ELBO 里有 $\mathbb E_{q_\phi}[\log p(\mathbf y \mid \mathbf z)]$，要对 $\phi$ 求导。但 $\mathbf z \sim q_\phi$ 的分布跟 $\phi$ 有关，怎么直接求梯度？

### Trick

把 $\mathbf z = \boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon$，其中 $\boldsymbol\epsilon \sim \mathcal N(0, I)$ —— 把"分布 depend on $\phi$"挪到"确定性变换 depend on $\phi$"，**$\boldsymbol\epsilon$ 的分布跟 $\phi$ 无关**。

于是：
$$
\mathbb E_{q_\phi}[f(\mathbf z)] \;=\; \mathbb E_{\boldsymbol\epsilon \sim \mathcal N(0, I)}\bigl[f(\boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon)\bigr]
$$

梯度可"穿透"期望：
$$
\nabla_\phi \mathbb E_{q_\phi}[f(\mathbf z)] \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[\nabla_\phi f(\boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon)\bigr]
$$

### 实际计算

每次 VI 迭代：
1. Sample $\boldsymbol\epsilon \sim \mathcal N(0, I)$
2. $\mathbf z = \boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon$
3. 用 autograd 计算 $\nabla_\phi \log p(\mathbf y \mid \mathbf z)$（标准链式法则）

—— 一行 PyTorch 就实现。

**用在数学版**：§4.5 ELBO 的 data 项梯度就靠 reparameterization。

---

## 16. Newton / Gauss-Newton 方法

### Newton 法（标量）

求 $f'(z) = 0$（极小值点 $\hat z$）：
$$
z^{(k+1)} \;=\; z^{(k)} - \frac{f'(z^{(k)})}{f''(z^{(k)})}
$$

### Newton 法（向量）

求 $\nabla f(\mathbf z) = \mathbf 0$：
$$
\mathbf z^{(k+1)} \;=\; \mathbf z^{(k)} - \bigl[H(\mathbf z^{(k)})\bigr]^{-1} \nabla f(\mathbf z^{(k)})
$$
其中 $H = \nabla^2 f$ 是 Hessian 矩阵。

收敛**二次速率**（很快），但要算 Hessian（昂贵）。

### Gauss-Newton（针对最小二乘）

最小二乘问题：$f(\mathbf z) = \frac{1}{2}\|\mathbf r(\mathbf z)\|^2$，$\mathbf r$ 是 residual。

$$
\nabla f \;=\; J^\top \mathbf r, \quad H \;=\; J^\top J + \sum_i r_i \nabla^2 r_i
$$

**Gauss-Newton 近似**：扔掉第二项（在收敛附近 $r_i \approx 0$ 时合理）：
$$
H_\text{GN} \;=\; J^\top J
$$
$$
\mathbf z^{(k+1)} \;=\; \mathbf z^{(k)} - (J^\top J)^{-1} J^\top \mathbf r(\mathbf z^{(k)})
$$

—— 用 Jacobian 替代 Hessian，省一半工作量。

**用在数学版**：§5.2 IEKS 本质上是带 prior 的 Gauss-Newton。MAP 目标的 Hessian 用 $J^\top R^{-1} J + \tilde\Sigma^{-1}$ 近似。

---

## 17. Kalman Filter 基础

### 设定

线性 state-space model：
$$
\mathbf z_{t+1} \;=\; F\mathbf z_t + B\mathbf u_t + \boldsymbol\xi_t, \quad \boldsymbol\xi \sim \mathcal N(0, Q)
$$
$$
\mathbf y_t \;=\; H\mathbf z_t + \boldsymbol\eta_t, \quad \boldsymbol\eta \sim \mathcal N(0, R)
$$

### Kalman 算法 (两步循环)

**Prediction (time update)**：用上时刻 posterior 预测当前 prior。
$$
\tilde{\boldsymbol\mu}_t \;=\; F \boldsymbol\mu_{t-1} + B \mathbf u_{t-1}, \quad \tilde\Sigma_t \;=\; F \Sigma_{t-1} F^\top + Q
$$

**Update (measurement update)**：用观测修正 prior 得 posterior。
$$
S_t \;=\; H \tilde\Sigma_t H^\top + R \quad \text{(innovation cov)}
$$
$$
K_t \;=\; \tilde\Sigma_t H^\top S_t^{-1} \quad \text{(Kalman gain)}
$$
$$
\boldsymbol\mu_t \;=\; \tilde{\boldsymbol\mu}_t + K_t (\mathbf y_t - H\tilde{\boldsymbol\mu}_t)
$$
$$
\Sigma_t \;=\; (I - K_t H) \tilde\Sigma_t
$$

### 直觉

Kalman gain $K_t$ 是"信观测的程度"：
- $R$ 小（观测准）→ $K$ 大 → 信观测更多
- $R$ 大（观测糟）→ $K$ 小 → 守住 prior

**用在数学版**：§5 IEKS 就是 Kalman update 在非线性 forward 上的 iterated 版本。

---

## 18. Extended Kalman Filter 与 Iterated EKF

### 问题

如果 observation $\mathbf y = \mathbf h(\mathbf z) + \boldsymbol\eta$ **非线性**（如光子芯片的 cos/sin），Kalman 不适用。

### EKF (单 pass)

在 $\tilde{\boldsymbol\mu}_t$ 处线性化 $\mathbf h$：
$$
J_t \;=\; \frac{\partial \mathbf h}{\partial \mathbf z}\Big|_{\tilde{\boldsymbol\mu}_t}
$$

然后用 Kalman 公式（把 $H$ 换成 $J_t$）。

**问题**：如果 $\tilde{\boldsymbol\mu}_t$ 离真值远，线性化误差大。

### IEKF (Iterated EKF)

迭代 re-linearize：
1. $\boldsymbol\mu^{(0)} = \tilde{\boldsymbol\mu}_t$
2. 在 $\boldsymbol\mu^{(k)}$ 处线性化得 $J^{(k)}$
3. 用 Kalman 公式更新得 $\boldsymbol\mu^{(k+1)}$
4. 检查 $\|\boldsymbol\mu^{(k+1)} - \boldsymbol\mu^{(k)}\|$，否则回 2

**重点**：每步用**当前最佳 mean** 重新线性化，逐步把线性化点拉向真值。

**等价于**：在 MAP 目标上做 Gauss-Newton（参 §16）。

**用在数学版**：§5.3 完整 IEKS 算法。

---

## 19. Stochastic Gradient 与 Adam

### Stochastic Gradient Descent (SGD)

普通梯度下降：
$$
\phi^{(k+1)} \;=\; \phi^{(k)} - \eta \nabla \mathcal L(\phi^{(k)})
$$

如果 $\mathcal L = \mathbb E_\epsilon[\ell(\phi, \epsilon)]$（如 VI 的 ELBO），用单 sample 估梯度：
$$
\nabla \mathcal L \;\approx\; \nabla \ell(\phi, \epsilon^{(k)}), \quad \epsilon^{(k)} \sim \text{noise}
$$

### Adam

Adam = SGD + 自适应 step size + momentum。

每步：
$$
m^{(k)} \;=\; \beta_1 m^{(k-1)} + (1-\beta_1) g^{(k)} \quad\text{(梯度移动平均)}
$$
$$
v^{(k)} \;=\; \beta_2 v^{(k-1)} + (1-\beta_2) (g^{(k)})^2 \quad\text{(梯度平方移动平均)}
$$
$$
\phi^{(k+1)} \;=\; \phi^{(k)} - \eta \frac{m^{(k)}}{\sqrt{v^{(k)}} + \epsilon}
$$

直觉：每个坐标按"过去梯度平方"自动 normalize → 大梯度方向小步走、小梯度方向大步走。Robust to noisy stochastic gradient。

默认参数：$\beta_1 = 0.9, \beta_2 = 0.999, \eta \in [10^{-4}, 10^{-2}]$。

**用在数学版**：§4.7 VI 优化循环就是 Adam。

---

## 20. 自检题目

如果下面这些都能口头答对，你已经能跟着数学版走了：

1. 对 $\mathbf y = J\mathbf z + \boldsymbol\eta$（高斯 likelihood），$\mathbf z$ 的 posterior 协方差怎么写？
   *提示*：参 §5 conditional Gaussian 公式。

2. 为什么 probe Jacobian rank ≤ $\min(m, d)$？rank-deficient 在数据 identifiability 上意味着什么？
   *提示*：rank-nullity 定理；$\mathrm{Null}(J) \neq \{0\}$ 意味着观测端不可分。

3. SVD 怎么找 $A = U\Sigma V^\top$ 的"零空间方向"？
   *提示*：$V$ 的对应 $\sigma_i = 0$ 的列。

4. 两个 diagonal Gaussian 的 KL，为什么对角元素可拆分相加？
   *提示*：trace 的线性 + 对数的可加性；详见 §13。

5. ELBO 的两项各起什么作用？为什么最大化 ELBO 等价于最小化 KL(q || posterior)?
   *提示*：见 §14 推导。

6. Reparameterization trick 解决了什么？为什么 $\mathbf z = \boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon$ 让梯度可微？
   *提示*：把"分布 depend on φ"换成"确定性变换 depend on φ"。

7. Kalman gain $K = \tilde\Sigma J^\top (J\tilde\Sigma J^\top + R)^{-1}$ 在什么极限下变 0？变 $J^{-1}$？
   *提示*：$R \to \infty$（观测无用）→ $K \to 0$；$R \to 0$（观测完美）+ $J$ 方阵可逆 → $K \to J^{-1}$。

8. EKF 和 IEKF 的关键差异是什么？什么时候后者更好？
   *提示*：IEKF re-linearize 多次，在重度非线性下 linearization error 小很多。

9. Gauss-Newton 跟 Newton 的关系？为什么 Gauss-Newton 用 $J^\top J$ 替代 Hessian？
   *提示*：在最小二乘问题里，残差小时 Hessian ≈ $J^\top J$。

10. Pushforward 测度的两种计算方式（解析 vs Monte-Carlo）？什么时候必须用 Monte-Carlo？
    *提示*：$T$ 没有 closed form 时（如 FDTD lookup table）。

---

## 配套阅读

- 通俗版：[`calibration_intuitive_guide.md`](./calibration_intuitive_guide.md) — 不用任何数学，钢琴比喻全文贯穿
- 数学版：[`calibration_math_tutorial.md`](./calibration_math_tutorial.md) — 完整推导 + 矩阵形式 + 维度核对

---

## 延伸阅读（如果想深入某一块）

| 主题 | 推荐资源 |
|---|---|
| 多元高斯 / Bayes basics | Bishop, *Pattern Recognition and Machine Learning*, Ch 2 |
| SVD / 矩阵理论 | Strang, *Linear Algebra and Its Applications*, Ch 6-7 |
| Kalman filter | Särkkä, *Bayesian Filtering and Smoothing*, Ch 4-5 (free PDF online) |
| Variational Inference | Blei et al. 2017, *Variational Inference: A Review for Statisticians* |
| Bayesian inverse problems | Stuart 2010, *Inverse Problems: A Bayesian Perspective* |
| Information theory / KL | Cover & Thomas, *Elements of Information Theory*, Ch 2 |

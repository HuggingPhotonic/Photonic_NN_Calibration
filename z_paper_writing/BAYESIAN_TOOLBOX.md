# Bayesian Inference & Calibration — 可复用工具箱

本文是从 `_supp_body.tex` 的 S0 全推导中萃取出的**可记住、可套用**的结论集合。
按"工具 / 用法 / 何时使用 / 记忆口诀"组织。

---

## 1. 高斯共轭 — 最常用的一条

**Prior** × **Likelihood** = **Posterior**（在高斯情况下闭式可得）：

| 信息形式 (information form) | 矩形式 / Kalman form |
|---|---|
| $\Sigma_+^{-1} = \Sigma_0^{-1} + H^\top R^{-1} H$ | $\Sigma_+ = (I - KH)\,\Sigma_0$ |
| $b_+ = \Sigma_0^{-1}\mu_0 + H^\top R^{-1} y$ | $\mu_+ = \mu_0 + K\,(y - H\mu_0)$ |
| $\mu_+ = \Sigma_+\,b_+$ | $K = \Sigma_0 H^\top S^{-1}$, $\;S = H\Sigma_0 H^\top + R$ |

**口诀**：信息可加 (precision adds)，矩可乘 (moments multiply)。

**何时选哪种形式**：

```
d ≲ D （状态维 ≤ 观测维） → 信息形式（反 d×d 矩阵）
d ≫ D                  → Kalman 形式（反 D×D 矩阵，via Woodbury）
```

**一维特例（最常用）**：
$$
\mu_+ = w\,y + (1-w)\,\mu_0, \quad w = \frac{\sigma_0^2}{\sigma_0^2 + \sigma_\mathrm{lik}^2}
$$

口诀：先验越紧 (σ₀ 小) → w 越小 → 后验越倚先验。

---

## 2. Woodbury 矩阵反演恒等式

$$
\boxed{\;(A + U\,C\,V)^{-1} = A^{-1} - A^{-1}U\,(C^{-1} + V A^{-1} U)^{-1}\,V A^{-1}\;}
$$

**用途**：把 $d\!\times\!d$ 反演换成 $m\!\times\!m$ 反演，当 $m \ll d$ 时省 $\mathcal O(d^3/m^3)$ 倍。

**典型应用**：

1. **Kalman gain**：$(\Sigma^{-1} + H^\top R^{-1}H)^{-1}$ → $\Sigma - \Sigma H^\top S^{-1} H \Sigma$
2. **Sherman–Morrison**（rank-1 update）：$(A + uv^\top)^{-1} = A^{-1} - \tfrac{A^{-1}uv^\top A^{-1}}{1 + v^\top A^{-1} u}$
3. **GP 回归**：$(\sigma^2 I + \Phi\Phi^\top)^{-1}$ → 小核矩阵 $(\Phi^\top\Phi + \sigma^2 I)^{-1}$ + 一次乘
4. **Low-rank covariance updates** 通用

**记忆方式**："plus 变 minus，大矩阵换小矩阵"。

---

## 3. 高斯推导中常用的代数恒等式

| 恒等式 | 用途 |
|---|---|
| $(A^{-1} + B^{-1})^{-1} = A(A+B)^{-1}B = B(A+B)^{-1}A$ | 两高斯共轭后的协方差 |
| $\Sigma_0\,H^\top\,S^{-1} = (\Sigma_0^{-1} + H^\top R^{-1}H)^{-1}\,H^\top R^{-1}$ | Kalman gain ↔ info-form 之桥 |
| $\det(I + UV) = \det(I + VU)$ | marginal likelihood 化简 |
| $\mathrm{tr}(AB) = \mathrm{tr}(BA)$ | trace 重排 |

**Completing the square** 模板：
$$
-\tfrac12\,z^\top\Lambda z + z^\top b + c
\;=\; -\tfrac12\,(z - \Lambda^{-1}b)^\top\Lambda(z - \Lambda^{-1}b) + \mathrm{const}
$$
→ 立刻读出 $\mathcal N(\mu = \Lambda^{-1}b,\, \Sigma = \Lambda^{-1})$。

---

## 4. ELBO / Variational Inference

### 4.1 ELBO 来源（Jensen 下界 + KL 分解）

$$
\log p(y) \;=\; \mathcal L(q) \;+\; \mathrm{KL}\bigl(q\,\|\,p(\cdot|y)\bigr)
$$

$$
\mathcal L(q) \;=\; \mathbb E_q[\log p(y\mid z)] \;-\; \mathrm{KL}\bigl(q\,\|\,\pi\bigr)
$$

第一项 = data fit，第二项 = prior regulariser。

**口诀**：最大化 ELBO ⇔ 最小化对真后验的 KL。Gap 等于 KL。

### 4.2 Reparameterization trick

**何时有效**：$q(z;\phi)$ 是 location–scale family（Gaussian 等）。

把 stochasticity 推到无参分布：
$$
z = g(\phi, \varepsilon), \;\varepsilon \sim p(\varepsilon)\text{ (param-free)} \;\Rightarrow\; \nabla_\phi\,\mathbb E_q[f(z)] = \mathbb E_\varepsilon[\nabla_\phi f(g(\phi,\varepsilon))]
$$

Gaussian 例：$z = \mu + \sigma\odot\varepsilon$, $\varepsilon\sim\mathcal N(0,I)$.

**为什么管用**：让梯度通过 $g$ 的可微 path 反传，不再依赖 REINFORCE-style high-variance score estimator。

### 4.3 两高斯之间的 KL（闭式）

**Diagonal Gaussian**（$d$ 维）：
$$
\mathrm{KL}(q\,\|\,\pi) = \tfrac12 \sum_j \left[\frac{\sigma_j^2 + (\mu_j - \mu_{-,j})^2}{\sigma_{-,j}^2} - 1 + \ln\frac{\sigma_{-,j}^2}{\sigma_j^2}\right]
$$

**Full-rank Gaussian**：
$$
\mathrm{KL}(q\,\|\,\pi) = \tfrac12\,\bigl[\mathrm{tr}(\Sigma_\pi^{-1}\Sigma_q) + (\mu_q - \mu_\pi)^\top\Sigma_\pi^{-1}(\mu_q - \mu_\pi) - d + \ln\tfrac{\det\Sigma_\pi}{\det\Sigma_q}\bigr]
$$

---

## 5. 状态空间推断（Kalman / EKF / IEKS）

### 5.1 线性高斯 SSM 的两步

**Predict**：$\mu^- = A\mu_- + Bu$, $\;\Sigma^- = A\Sigma_- A^\top + Q$

**Update**：$S = H\Sigma^- H^\top + R$, $\;K = \Sigma^- H^\top S^{-1}$,
$\;\mu_+ = \mu^- + K(y - H\mu^-)$, $\;\Sigma_+ = (I - KH)\Sigma^-$

### 5.2 EKF：非线性 → 在 $\hat z$ 处线性化

$h(z) \approx h(\hat z) + J(z - \hat z)$，套上面公式。Innovation 写作
$$
\nu = y - h(\hat z) - J(\mu^- - \hat z) \;\xrightarrow{\hat z = \mu^-}\; y - h(\mu^-)
$$

### 5.3 IEKS / Gauss–Newton

一次线性化不够 → 用 $\hat z^{(k+1)} = \mu_+^{(k)}$ 迭代重线性化。**等价于对负对数后验做 Gauss–Newton**。

### 5.4 Levenberg–Marquardt damping

$$
(H + \mu_\mathrm{LM}\,I)\,\delta = -\nabla
$$

- $\mu_\mathrm{LM}$ 大 → 退化到梯度下降（小步、安全）
- $\mu_\mathrm{LM}$ 小 → 纯 Newton（大步、激进）

**典型 accept/reject 规则**：cost 降 → $\mu_\mathrm{LM} \leftarrow \mu_\mathrm{LM}/3$；升 → $\mu_\mathrm{LM} \leftarrow 10\,\mu_\mathrm{LM}$.

### 5.5 Hessian-free CG（大规模优化的关键）

不显式造 $H = J^\top J$，只造矩阵–向量积 $Hv$：
$$
H v \;=\; J^\top(J v) \quad\text{（一次 forward JVP + 一次 reverse VJP）}
$$
用 conjugate gradient 解 $(H + \lambda I)\delta = g$。

**何时关键**：$d \gtrsim 10^4$，$J$ 矩阵装不下内存（PIN motion 10K 参数等）。

### 5.6 Gauss–Newton 为什么够用（不需要 full Newton）

$H_\mathrm{Newton} = J^\top R^{-1} J + \sum_i \,r_i\,\nabla^2 h_i$，丢弃第二项（残差小时贡献小），剩下 $J^\top R^{-1} J$ 就是 Gauss–Newton。

**关键性质**：
1. 自动正定（一定能下降）
2. 不需要二阶张量 $\nabla^2 h$
3. 局部二阶收敛
4. 在 LM 包裹下全局收敛

---

## 6. Bayesian shrinkage / 控制律

### 6.1 MMSE shrinkage（一般原理）

观测 $\hat x \sim \mathcal N(x, R)$ 是真值 $x \sim \mathcal N(0, P)$ 的 noisy 估计：
$$
\boxed{\;\hat x_\mathrm{MMSE} = P\,(P + R)^{-1}\,\hat x \;=\; S\,\hat x\;}
$$

**几何理解**：
- 先验紧（$p_j$ 小）方向 → $S^{(j)} \to 0$，让先验主导（拒绝相信数据）
- 先验松（$p_j$ 大）方向 → $S^{(j)} \to 1$，让数据主导

**一维 James–Stein**：$S^{(j)} = \frac{p_j}{p_j + r_j}$

### 6.2 用作控制律

把"已经算出的后验均值"当作"真实 residual"的 noisy 估计，二次收缩：
$$
u_w = -\,\alpha\,S_w\,(\mu_w - z_\mathrm{ref}), \quad S_w = \Sigma_\mathrm{prior}\,(\Sigma_\mathrm{prior} + \Sigma_w)^{-1}
$$

**相比 naive full pullback $u = -(\mu - z_\mathrm{ref})$ 的优势**：在不确定方向不过度反应，避免 noise amplification。

### 6.3 Trust-region 控制 $\alpha$

$\alpha \in (0, 1]$ 起 conservative damping 作用：
- 强非线性 / 大 drift → 调小 $\alpha$（避免 overshoot）
- 平滑、线性 → $\alpha = 1$

---

## 7. AR(1) 时序模型

### 7.1 残差视角的标准形式

$$
\delta_{w+1} = \rho\,\delta_w + u_w + \xi_w, \quad \xi_w \sim \mathcal N(0,\, (1-\rho^2)\,\Sigma)
$$

**$Q = (1-\rho^2)\Sigma$ 的意义**：保证 stationarity — $\delta_w \sim \mathcal N(0,\Sigma) \Rightarrow \delta_{w+1}$ 同分布。

**验证**：$\mathrm{Var}[\delta_{w+1}] = \rho^2 \Sigma + (1-\rho^2)\Sigma = \Sigma$. ✓

### 7.2 三个极限

| 极限 | 状态 |
|---|---|
| $\rho \to 1$, $(1-\rho^2)\Sigma \to qI$ | **Brownian** (random walk) |
| $\rho \to 0$ | i.i.d. 噪声（无记忆） |
| $0 < \rho < 1$ | 平稳 AR(1)，correlation length $\tau = -1/\ln\rho$ |

### 7.3 Kalman predict for AR(1)

$$
\mu_{w+1}^- = \rho\,\mu_w + (1-\rho)\,z_\mathrm{ref} + u_w, \quad \Sigma_{w+1}^- = \rho^2\,\Sigma_w + (1-\rho^2)\,\Sigma
$$

---

## 8. Prior 设计原则

| Prior 类型 | 何时用 | 物理意义 |
|---|---|---|
| **Block-structured Gaussian** (FAB-style) | 不同维度有不同物理 tolerance | 各 block 独立 process variation |
| **Isotropic Gaussian**（moment-matched） | Ablation 控制，剔除 anisotropy 贡献 | 同等"信息预算"但抹去结构 |
| **Improper flat / 大 σ** | "no prior knowledge" baseline | 测试 prior 真起没起作用 |
| **Spike-and-slab** | 已知部分坐标为 0 | 稀疏估计 |
| **Hierarchical** | 不知道 σ 本身要多大 | 给 σ 加一层先验 |

**核心法则**：不同 prior 只在 likelihood **不识别**的方向上才显出区别。在 well-identified 方向，prior 选择几乎不影响后验。

---

## 9. 识别性 / Identifiability

**核心事实**：在 $J$ 的零空间 $\ker(J)$ 上，后验完全由先验决定。

**推论**：
1. 增加 probe / observation 填充 $\mathrm{range}(J)$，**不**填充 $\ker(J)$
2. 在 $\ker(J)$ 方向得到合理估计的**唯一**途径是 prior
3. Prior 在 $\ker(J)$ 上的形状直接决定那些方向的后验

**Rank-anisotropy 现象**：当 $\mathrm{eff\_rank}(J) \ll d$（数据稀缺 / 设备欠激发），prior 的 block 结构在"未识别 block"上起主导作用 — 这就是 FAB beats MM 的机制。

**诊断方法**：
1. 算 $J^\top R^{-1} J$ 的特征谱；
2. 找出 $\ker(J)$ 在哪些坐标方向延伸；
3. 看 prior 在这些方向上的 σ 是否合理（matches data-generating process）。

---

## 10. Information geometry / 实验设计的便利视角

| 量 | 解释 |
|---|---|
| **Fisher information** $F = J^\top R^{-1} J$ | 似然贡献的精度矩阵 |
| **Cramér–Rao 下界** | $\mathrm{Cov}[\hat z] \succeq F^{-1}$（unbiased estimator） |
| **D-optimal probing** | max $\log\det F$（最大体积信息） |
| **A-optimal probing** | min $\mathrm{tr}(F^{-1})$（最小 trace 估计方差） |
| **E-optimal probing** | max $\lambda_\mathrm{min}(F)$（最强 worst-case 方向） |
| **Natural gradient** | 用 $F^{-1}$ 预条件梯度（reparameterisation-invariant） |

**实验设计的 greedy 模板**（A-optimal）：
```
F ← Λ_prior     (start from prior precision)
for k in 1..K:
    for each candidate probe x_p:
        score(p) = tr(F^{-1}) − tr((F + J_p^T R^{-1} J_p)^{-1})
    pick x* = argmax score
    F ← F + J_{x*}^T R^{-1} J_{x*}
```

---

## 决策树 — 我面对一个新问题时

### Q1：怎么算后验？

```
高斯先验 + 高斯似然 + 线性 h?
├── 是 → 直接套 §1 闭式
└── 否 →
    h 在工作点附近线性?
    ├── 是 → 一步 EKF（§5.2）
    └── 否 → IEKS / Gauss–Newton + LM (§5.3-5.4)

观测维 D vs 状态维 d?
├── D < d → Kalman form（Woodbury 化简，§2）
└── D ≥ d → Information form（直接加 precision）

d > 10^4?
├── 是 → Hessian-free CG（§5.5）
└── 否 → 直接 Cholesky
```

### Q2：怎么写控制律？

```
对估计有把握 (Σ_post << Σ_prior)?
├── 是 → full pullback u = -(μ - ref)
└── 否 → shrinkage u = -α P(P + Σ_post)^{-1} (μ - ref)  (§6.1-6.2)

系统强非线性 / 大 drift?
├── 是 → α < 1（trust region damping）
└── 否 → α = 1
```

### Q3：先验该多紧?

```
有 PDK / fabrication tolerance 数据?
├── 是 → 直接 Monte Carlo push-forward 得 Σ_FAB（§8）
└── 否 → 用 likelihood Fisher 的尺度做参考；选 σ_prior 使
         σ_prior ≳ σ_lik 在欠激发方向，σ_prior ≪ σ_lik 在已激发方向
```

---

## 最高频"套用模板" Top 5

1. **看到 Gaussian × Gaussian → 立即写信息形式相加**：$\Lambda_+ = \Lambda_0 + \Lambda_\mathrm{lik}$, $b_+ = b_0 + b_\mathrm{lik}$
2. **看到大矩阵反演 + low-rank 结构 → Woodbury**
3. **看到 $\mathbb E_{q(z;\phi)}[f(z)]$ 要求 $\nabla_\phi$ → reparameterize**
4. **看到非线性最小二乘 → Gauss–Newton (drop 二阶项) + LM damping**
5. **看到"我有 noisy 估计 + 先验 + 要做决策"→ MMSE shrinkage**

---

## 反模式 — 容易踩的坑

| 错误 | 正确做法 |
|---|---|
| 用 full pullback 控制 $u = -(\mu - \mathrm{ref})$（信任点估计） | MMSE shrinkage（账上不确定性） |
| 在大 $d$ 时显式造 $J^\top J$ | Hessian-free CG（JVP/VJP） |
| 大 $D$ 时反 $\Sigma_0^{-1} + J^\top R^{-1} J$ 直接算 | Woodbury 转 Kalman form |
| Brownian = AR(1) with $\rho = 1$（漏掉 $u_w$ 项） | $\rho < 1$ 保 stationarity；Brownian 是 $\rho \to 1$ 极限 |
| 给 prior 选 $\sigma$ 大就好（"少干预"） | 大 σ 在 likelihood-null 方向会让后验飘走；要按物理 tolerance 选 |
| GN 步直接接受不做 LM | 强非线性 / 大 drift 会发散；必须 trust-region |
| ELBO gap 当 negligible | gap = KL，**永远 ≥ 0**；只有 q 包含真后验才为 0 |

---

## 参考链接

- 完整推导（无跳步）：[`_supp_body.tex`](_supp_body.tex) §S0
- 算法伪代码：同文件 §S2 (Algorithm 1–5)
- 教科书：Särkkä, *Bayesian Filtering and Smoothing* (2nd ed, 2023, 免费 PDF)
- 矩阵恒等式查询：Petersen & Pedersen, *Matrix Cookbook* (免费 PDF)
- VI 综述：Blei, Kucukelbir & McAuliffe, JASA 2017

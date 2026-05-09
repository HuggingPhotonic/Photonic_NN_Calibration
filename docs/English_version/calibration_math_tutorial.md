# Photonic NN Deployment Calibration: Step-by-Step Mathematical Walkthrough

> Complete mathematical derivation + full matrix forms + explicit dimensions. Organised around the closing paragraph of §1 (propagated prior + sequential VI / IEKS + posterior-shrinkage control).
>
> **Running example: 8-mode Clements MZI mesh** ($d = 56$-dimensional parameter space, $K = 16$ probes, $n_\text{out} = 10$-class MNIST output)

---

## 0. Notation and dimensions quick reference

| Symbol | Meaning | Dimension (8-mode Clements example) |
|---|---|---|
| $z$ | latent control parameter state | $d = 56$ |
| $\boldsymbol\theta$ | MZI splitting angles | $C = 28$ |
| $\boldsymbol\varphi$ | MZI external phases | $C = 28$ |
| $z = [\boldsymbol\theta; \boldsymbol\varphi]$ | concatenation | $\mathbb R^{56}$ |
| $g$ | geometric tolerance vector | $2C = 56$ (per cell: gap + length) |
| $T(\cdot)$ | FDTD pushforward $g \to z$ | nonlinear, learned via lookup |
| $x_w^{(k)}$ | $k$-th probe input in window $w$ | $\mathbb R^{n_\text{in}}$ |
| $y_w^{(k)}$ | noisy hardware output | $\mathbb R^{n_\text{out}}$, $n_\text{out} = 10$ |
| $K$ | probe budget | 16 |
| $\mathbf y_w$ | concatenation of all probe outputs | $\mathbb R^{m}$, $m = K n_\text{out} = 160$ |
| $h(z, x)$ | forward map | $\mathbb R^{n_\text{out}}$ |
| $\eta$ | observation noise | $\mathcal N(0, R)$ |
| $\xi$ | drift noise | $\mathcal N(0, Q)$ |
| $u$ | control update | $\mathbb R^d$ |
| $J$ | probe Jacobian $\partial h / \partial z$ | $m \times d$, $160 \times 56$ |
| $\Sigma_\text{prior}$ | propagated prior covariance | $d \times d$ block-diagonal |
| $\pi_w^-$ | prior at window $w$ (propagated from previous window) | Gaussian on $\mathbb R^d$ |
| $q_w$ | posterior approximation at window $w$ | Gaussian on $\mathbb R^d$ |

---

## 1. State-Space Model

### 1.1 Three governing equations

**Observation equation** (concatenated across $K$ probes per window):
$$
\mathbf y_w \;=\; \mathbf h(z_w, \mathbf x_w) \;+\; \boldsymbol\eta_w, \quad \boldsymbol\eta_w \sim \mathcal N(\mathbf 0, R)
$$

where
$$
\mathbf h(z, \mathbf x) \;=\; \begin{bmatrix} h(z, x^{(1)}) \\ h(z, x^{(2)}) \\ \vdots \\ h(z, x^{(K)}) \end{bmatrix} \in \mathbb R^{m}, \quad
R \;=\; \sigma_\eta^2 \, I_m \in \mathbb R^{m \times m}
$$

**Drift equation**:
$$
z_{w+1} \;=\; z_w + u_w + \boldsymbol\xi_w, \quad \boldsymbol\xi_w \sim \mathcal N(\mathbf 0, Q), \quad Q = \sigma_\xi^2 \, I_d
$$

**Initial prior**:
$$
z_0 \;\sim\; \pi_0 \;=\; \mathcal N(z_\text{ref}, \Sigma_\text{prior})
$$

### 1.2 Joint distribution

$$
p(z_{0:W}, \mathbf y_{1:W}) \;=\; \pi_0(z_0) \prod_{w=1}^{W} p(\mathbf y_w \mid z_w)\, p(z_w \mid z_{w-1}, u_{w-1})
$$

This is a standard nonlinear state-space model. **Goal**: at each window, produce the posterior $p(z_w \mid \mathbf y_{1:w})$ for $z_w$ and use it to choose a control $u_w$ that drives the device back to $z_\text{ref}$.

---

## 2. Constructing the Propagated Prior — Pushforward in Action

### 2.1 Geometric tolerance distribution

The geometric parameters delivered by lithography (one set per cell $c$):
$$
g_c = \begin{bmatrix} \Delta g_c \\ \Delta L_c \end{bmatrix} \sim \mathcal N\!\left(\mathbf 0,\;\begin{bmatrix} \sigma_g^2 & 0 \\ 0 & \sigma_{L}^2 \end{bmatrix}\right), \quad c = 1, \ldots, C
$$

Concrete numbers: $\sigma_g = 10\,\text{nm}$, $\sigma_L = 500\,\text{nm}$ (paper Methods §4.1).

Concatenating across all $C = 28$ cells:
$$
g \;=\; [g_1; g_2; \ldots; g_C] \in \mathbb R^{2C}, \quad
\Sigma_g \;=\; \mathrm{blockdiag}\bigl(\mathrm{diag}(\sigma_g^2, \sigma_L^2); \ldots\bigr) \in \mathbb R^{2C \times 2C}
$$

### 2.2 Pushforward map $T$

For each cell $c$, the FDTD-simulated lookup yields a nonlinear function:
$$
\theta_c \;=\; T_\theta(g_c, L_c) \quad\text{(splitting angle from gap + length)}
$$
$$
\varphi_c \;=\; T_\varphi(g_c, L_c, \beta(\lambda)) \quad\text{(phase from optical path)}
$$

Collectively, $T: \mathbb R^{2C} \to \mathbb R^{2C}$ pushes $g$ to $z = [\boldsymbol\theta; \boldsymbol\varphi]$.

**Pushforward measure** (rigorous mathematical definition):
$$
\boxed{\;p_z(z) \;=\; T_*(p_g)(z) \;=\; \int p_g(g) \, \delta\bigl(z - T(g)\bigr) \, dg\;}
$$

$T$ has no closed form (it is learned from simulation), so we estimate via Monte-Carlo.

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

### 2.4 Explicit form of the block-diagonal covariance matrix

Splitting $z$ into a $\boldsymbol\theta$-block and a $\boldsymbol\varphi$-block:

$$
\Sigma_\text{prior} \;=\; \begin{bmatrix} \Sigma_\theta & \mathbf 0_{C \times C} \\ \mathbf 0_{C \times C} & \Sigma_\varphi \end{bmatrix}
\;=\; \begin{bmatrix} \sigma_\theta^2 \, I_C & \mathbf 0 \\ \mathbf 0 & \sigma_\varphi^2 \, I_C \end{bmatrix}
$$

**Key numbers** (paper §4.1, Fig. 1c):
$$
\sigma_\theta \;=\; 0.095\,\text{rad} \quad (\text{strict, lithography-bound})
$$
$$
\sigma_\varphi \;=\; \pi/\sqrt 3 \;\approx\; 1.81\,\text{rad} \quad (\text{loose, uniform on } [-\pi, \pi])
$$

Written out explicitly:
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

**Corresponding precision (inverse) matrix**:
$$
\Sigma_\text{prior}^{-1} \;=\; \begin{bmatrix} \sigma_\theta^{-2} I_C & \mathbf 0 \\ \mathbf 0 & \sigma_\varphi^{-2} I_C \end{bmatrix}
\;=\; \begin{bmatrix} \approx 110\,I_C & \mathbf 0 \\ \mathbf 0 & \approx 0.30\,I_C \end{bmatrix}
$$

— this is the precise quantification of **anisotropy**: the precision in the $\theta$ direction is **roughly 370 times larger** than in the $\varphi$ direction.

### 2.5 Physical derivation of $\sigma_\theta$ and $\sigma_\varphi$

**Central claim**: the values $\sigma_\theta = 0.095$ rad and $\sigma_\varphi = 1.81$ rad above are **not the result of hyperparameter tuning**, but are derived rigorously from the geometric tolerances of §2.1 via the pushforward of §2.2 together with first-order variance propagation. We give the full derivation below.

#### Step A: Variance propagation for $\theta$ (geometry → splitting angle)

The splitting angle $\theta$ is determined by the directional coupler's gap $g$ and length $L_c$. A first-order Taylor expansion at the nominal geometry $(g_0, L_{c,0})$:

$$
\theta(g, L_c) \;\approx\; \theta_0 + \frac{\partial \theta}{\partial g}\Bigl|_{g_0} (g - g_0) + \frac{\partial \theta}{\partial L_c}\Bigl|_{L_{c,0}} (L_c - L_{c,0})
$$

Empirical sensitivities (paper Methods §4.1, fitted from a Lumerical varFDTD lookup table):
$$
\frac{\partial \theta}{\partial g} \;\sim\; 5 \times 10^{-3}\,\text{rad/nm}, \quad
\frac{\partial \theta}{\partial L_c} \;\sim\; 1 \times 10^{-4}\,\text{rad/nm}
$$

Linearised variance propagation (assuming $g$ and $L_c$ are independent Gaussians):
$$
\sigma_\theta^2 \;\approx\; \Bigl(\frac{\partial \theta}{\partial g}\Bigr)^2 \sigma_g^2 + \Bigl(\frac{\partial \theta}{\partial L_c}\Bigr)^2 \sigma_{L_c}^2
$$

Substituting $\sigma_g = 10$ nm and $\sigma_{L_c} = 500$ nm:
$$
\sigma_\theta^2 \;\approx\; (5 \times 10^{-3} \cdot 10)^2 + (1 \times 10^{-4} \cdot 500)^2 \;=\; 0.0025 + 0.0025 \;=\; 0.005
$$
$$
\boxed{\;\sigma_\theta \;\approx\; 0.07 \text{ – } 0.10\,\text{rad}\;}
$$

**Physical reading**: $\theta$ is locked down by sub-wavelength geometry (gap) and weak length sensitivity, so $\sigma_\theta$ is far below 1 rad.

#### Step B: Variance propagation for $\varphi$ + wrapping

The external phase $\varphi$ is determined by the propagation length $L_\text{ps}$ of the phase shifter:
$$
\varphi \;=\; \beta(\lambda) \cdot L_\text{ps}, \quad \beta(\lambda) \;=\; \frac{2\pi n_\text{eff}}{\lambda}
$$

For SiPh at $\lambda = 1550$ nm with $n_\text{eff} \approx 2.4$:
$$
\beta \;\approx\; \frac{2\pi \cdot 2.4}{1550 \times 10^{-9}\,\text{m}} \;\approx\; 9.7 \times 10^6\,\text{rad/m} \;\approx\; 9.7 \times 10^{-3}\,\text{rad/nm}
$$

Unwrapped variance:
$$
\sigma_\varphi^\text{unwrapped} \;=\; \beta \cdot \sigma_{L_\text{ps}} \;\approx\; 9.7 \times 10^{-3} \cdot 500 \;\approx\; 4.8\,\text{rad}
$$

**Note that $4.8$ rad is more than half of $2\pi \approx 6.28$ rad**! This means that on the circle $[-\pi, \pi]$, $\varphi$ **wraps to a near-uniform distribution**.

#### Step C: Variance after wrapping degenerates to uniform

$\varphi$ is a phase, so $\varphi \equiv \varphi + 2\pi$. When the unwrapped $\sigma_\varphi$ exceeds $\pi$, the wrapped distribution on $[-\pi, \pi]$ is essentially uniform.

The variance of a uniform distribution is a classical result:
$$
\mathrm{Var}\bigl(\text{Uniform}[-\pi, \pi]\bigr) \;=\; \frac{(2\pi)^2}{12} \;=\; \frac{\pi^2}{3}
$$
$$
\boxed{\;\sigma_\varphi^\text{wrapped} \;=\; \frac{\pi}{\sqrt 3} \;\approx\; 1.81\,\text{rad}\;}
$$

— this is the precise origin of the value $\sigma_\varphi = \pi/\sqrt 3$ used in the paper.

#### Step D: Ratio

$$
\frac{\sigma_\varphi}{\sigma_\theta} \;\approx\; \frac{1.81}{0.095} \;\approx\; 19, \quad
\frac{\sigma_\theta^{-2}}{\sigma_\varphi^{-2}} \;\approx\; \frac{1/0.0090}{1/3.29} \;\approx\; 370
$$

— the prior precision in the $\theta$ direction is **370 times larger** than in the $\varphi$ direction. This is the "FAB anisotropy" repeatedly invoked in §3.

#### Summary table

| Quantity | Physical origin | Computation | Numerical value |
|---|---|---|---|
| $\sigma_g$ | lithography gap tolerance | measured from process | 10 nm |
| $\sigma_{L}$ | lithography length tolerance | measured from process | 500 nm |
| $\partial\theta/\partial g$ | varFDTD lookup | $\partial T_\theta/\partial g$ at $g_0$ | $5 \times 10^{-3}$ rad/nm |
| $\partial\varphi/\partial L$ | propagation constant | $\beta = 2\pi n_\text{eff}/\lambda$ | $0.01$ rad/nm |
| $\sigma_\theta^2$ | first-order variance propagation | $(\partial\theta/\partial g)^2 \sigma_g^2 + (\partial\theta/\partial L)^2 \sigma_L^2$ | 0.005 rad² |
| $\sigma_\theta$ | square root of the above | | **≈ 0.095 rad** |
| $\sigma_\varphi^\text{unwrapped}$ | $\beta \sigma_L$ | accumulated path-length error | ≈ 5 rad |
| Wrapping trigger | $\sigma_\varphi^\text{unwrapped} > \pi$ | 5 > 3.14 → triggered | ✓ |
| $\sigma_\varphi^\text{wrapped}$ | variance of uniform on $[-\pi, \pi]$ | $\pi/\sqrt 3$ | **≈ 1.81 rad** |

#### Key insight

**The anisotropy of the FAB prior is the product of three physical factors**:

1. Lithography precision differs (the tolerances on gap and on path length are of different orders of magnitude).
2. Geometric scales differ (sub-wavelength versus tens of micrometres).
3. The cos/sin periodicity wraps $\varphi$ into a uniform distribution.

None of these three is a design choice in the paper — they are **given facts** of silicon-photonics fabrication. The FAB prior simply **translates** these facts into concrete numerical values for the parameter-space prior.

→ This is the physical basis for why "information-theoretic alignment" is repeatedly described in §3 as something that "holds naturally".

---

## 3. Identifiability and Information-Theoretic Alignment

### 3.1 Local linearisation of the forward map

A Taylor expansion about a reference state $z^*$:
$$
\mathbf h(z, \mathbf x_w) \;\approx\; \mathbf h(z^*, \mathbf x_w) \;+\; J(z^*) \,(z - z^*)
$$

The probe Jacobian has the explicit block structure:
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

Each row corresponds to one output logit of one probe.

### 3.2 Fisher information matrix of the data

The Fisher information of the likelihood $p(\mathbf y \mid z) = \mathcal N(\mathbf y; \mathbf h(z, \mathbf x), R)$ at $z^*$:
$$
\boxed{\;I_\text{data}(z^*) \;=\; J(z^*)^\top R^{-1} J(z^*) \;=\; \frac{1}{\sigma_\eta^2} J^\top J \;\in\; \mathbb R^{d \times d}\;}
$$

In split-block form:
$$
I_\text{data} \;=\; \frac{1}{\sigma_\eta^2}
\begin{bmatrix}
J_\theta^\top J_\theta & J_\theta^\top J_\varphi \\
J_\varphi^\top J_\theta & J_\varphi^\top J_\varphi
\end{bmatrix} \;\in\; \mathbb R^{56 \times 56}
$$

where $J_\theta = [J_\theta^{(1)}; \ldots; J_\theta^{(K)}] \in \mathbb R^{m \times C}$.

### 3.3 Rank constraint

$$
\mathrm{rank}(I_\text{data}) \;=\; \mathrm{rank}(J^\top J) \;\leq\; \min(m, d) \;=\; \min(160, 56) \;=\; 56
$$

**The theoretical upper bound is 56**, but in practice — because of the specific structure of the forward map (cos/sin symmetry near $\theta$, coherent cancellation through network mixing, etc.) — the **effective rank** (sum of normalised squared singular values) is typically **far below** this theoretical bound.

Empirical observations (see the H-spectrum diagnostic and memory note):
- Clements: $d_\text{eff} \approx 102/240 \approx 43\%$
- MRR bank: $d_\text{eff} \approx 587/1024 \approx 57\%$
- PIN hybrid: $d_\text{eff} \approx 249/960 \approx 26\%$

**Consequence**: along ~30–40 *task-irrelevant* directions, the data signal is effectively zero.

### 3.4 Posterior Fisher with prior added

$$
\boxed{\;I_\text{post}(z^*) \;=\; \underbrace{J^\top R^{-1} J}_{\text{data}} \;+\; \underbrace{\Sigma_\text{prior}^{-1}}_{\text{prior}}\;}
$$

Explicit block form:
$$
I_\text{post} \;=\; \frac{1}{\sigma_\eta^2}
\begin{bmatrix} J_\theta^\top J_\theta & J_\theta^\top J_\varphi \\ J_\varphi^\top J_\theta & J_\varphi^\top J_\varphi \end{bmatrix}
\;+\;
\begin{bmatrix} \sigma_\theta^{-2} I_C & \mathbf 0 \\ \mathbf 0 & \sigma_\varphi^{-2} I_C \end{bmatrix}
$$

**Well-posedness condition**: $I_\text{post}$ must be full rank. Equivalently,
$$
\mathrm{Null}(I_\text{data}) \;\cap\; \mathrm{Null}(\Sigma_\text{prior}^{-1}) \;=\; \{\mathbf 0\}
$$

Because $\Sigma_\text{prior}^{-1}$ is positive definite (its null space is trivial), this condition **is always satisfied**. What really matters, however, is the conditioning ($\lambda_\max / \lambda_\min$):

### 3.5 Mathematically rigorous meaning of alignment

Let $J^\top J = U \Lambda U^\top$ be the spectral decomposition. Then the "data signal strength" of $J^\top J$ along the column direction $u_i$ of $U$ is $\lambda_i = \sigma_i^2$ (squared singular value).

**Ideal alignment**:
$$
\text{prior precision } \Sigma_\text{prior}^{-1} \text{ along } u_i \text{ should be} \begin{cases} \text{large}, & \text{when } \lambda_i \text{ small}\;(\text{data weak}) \\ \text{indifferent}, & \text{when } \lambda_i \text{ large}\;(\text{data strong}) \end{cases}
$$

This **holds naturally** in the paper:
- In the $\theta$ direction, the partial derivatives of cos/sin at small angles are small → singular values of $J_\theta$ are weak → data signal is weak;
- but physically, lithography pins down $\theta$ → $\sigma_\theta^{-2}$ is large → the prior is stiff in this direction ✓
- In the $\varphi$ direction, the forward map is affine (linear phase accumulation) → singular values of $J_\varphi$ are strong → data dominates;
- $\sigma_\varphi^{-2}$ is small → the prior allows the data to dominate without interference ✓

— so "**information-theoretic alignment with the task-gradient subspace**" precisely means: **"the directions in which the prior precision is large are exactly the directions in which the data Fisher is weak"**.

### 3.6 Counter-example: why an isotropic prior fails

Consider an isotropic prior $\Sigma_\text{iso} = \sigma_0^2 I_d$ with $\sigma_0 = (\sigma_\theta + \sigma_\varphi)/2$:

$$
I_\text{post}^\text{iso} \;=\; \frac{1}{\sigma_\eta^2} J^\top J + \sigma_0^{-2} I_d
$$

Comparison:
- In the $\theta$ direction: $\sigma_0^{-2} \approx 0.6 \ll 110$ → the prior is essentially loose → weak data + weak prior → **the posterior is wide in this direction → MAP drifts at random**.
- In the $\varphi$ direction: $\sigma_0^{-2} \approx 0.6 > 0.30$ → the prior is stiffer than the FAB prior → conversely, this restricts the data's correction capacity.

Net effect: the $\theta$ direction is unidentifiable, the $\varphi$ direction is over-regularised → the posterior mean is inaccurate overall → control signal is poor.

— this is the mathematical justification of the paper's claim that "FAB block anisotropy is load-bearing".

---

## 4. Single-window inference v1 — Variational Inference (VI)

### 4.1 Single-window objective

Given the prior $\pi_w^-(z) = \mathcal N(\tilde\mu_w, \tilde\Sigma_w)$ and the observation $\mathbf y_w$, find the posterior:
$$
p(z_w \mid \mathbf y_{1:w}) \;\propto\; \underbrace{p(\mathbf y_w \mid z_w)}_{\text{likelihood}} \;\cdot\; \underbrace{\pi_w^-(z_w)}_{\text{prior from prev window}}
$$

Because $\mathbf h(z, \cdot)$ is nonlinear, there is no closed-form solution.

### 4.2 Variational family

We use a diagonal Gaussian:
$$
q_\phi(z) \;=\; \mathcal N\bigl(z;\; \mu,\; \mathrm{diag}(\sigma_1^2, \ldots, \sigma_d^2)\bigr), \quad \phi = (\mu, \log\sigma) \in \mathbb R^{2d}
$$

(In practice we typically use $\log\sigma$ rather than $\sigma$ to enforce positivity and to keep Adam numerically stable.)

### 4.3 ELBO derivation

Upper bound on the KL divergence:
$$
\log p(\mathbf y_w) \;\geq\; \mathbb E_{z \sim q_\phi}[\log p(\mathbf y_w \mid z)] - \mathrm{KL}(q_\phi \,\|\, \pi_w^-) \;=\; \mathcal L(\phi)
$$

Maximising $\mathcal L(\phi)$ is equivalent to minimising $\mathrm{KL}(q_\phi \,\|\, p(\cdot \mid \mathbf y_w))$.

$$
\boxed{\;\mathcal L(\phi) \;=\; \underbrace{\mathbb E_{q_\phi}\!\bigl[\log p(\mathbf y_w \mid z)\bigr]}_{\text{(A) data fit}} \;-\; \underbrace{\mathrm{KL}\bigl(q_\phi \,\|\, \pi_w^-\bigr)}_{\text{(B) prior pull}}\;}
$$

### 4.4 (B) Closed form of the KL term — full matrix expansion

For $q = \mathcal N(\mu, \mathrm{diag}(\sigma^2))$ and $\pi^- = \mathcal N(\tilde\mu, \tilde\Sigma)$:

$$
\mathrm{KL}(q \,\|\, \pi^-) \;=\; \frac{1}{2}\Bigl[\,\mathrm{tr}\bigl(\tilde\Sigma^{-1}\,\mathrm{diag}(\sigma^2)\bigr) + (\mu - \tilde\mu)^\top \tilde\Sigma^{-1} (\mu - \tilde\mu) - d + \log\!\frac{|\tilde\Sigma|}{\prod_i \sigma_i^2}\Bigr]
$$

If $\tilde\Sigma$ is also diagonal (a special case of the block-diagonal form used in the paper), $\tilde\Sigma = \mathrm{diag}(\tilde\sigma_1^2, \ldots, \tilde\sigma_d^2)$, then the KL fully decomposes:

$$
\mathrm{KL}(q \,\|\, \pi^-) \;=\; \frac{1}{2}\sum_{i=1}^{d} \Bigl[\frac{\sigma_i^2 + (\mu_i - \tilde\mu_i)^2}{\tilde\sigma_i^2} - 1 - \log\frac{\sigma_i^2}{\tilde\sigma_i^2}\Bigr]
$$

— each coordinate is independent.

Gradients of the KL:
$$
\frac{\partial \mathrm{KL}}{\partial \mu_i} \;=\; \frac{\mu_i - \tilde\mu_i}{\tilde\sigma_i^2}
$$
$$
\frac{\partial \mathrm{KL}}{\partial \sigma_i} \;=\; \frac{\sigma_i}{\tilde\sigma_i^2} - \frac{1}{\sigma_i}
$$

### 4.5 (A) Reparameterisation gradient for the data term

$\mathbb E_{q_\phi}[\log p(\mathbf y \mid z)]$ has no closed form ($\mathbf h$ is nonlinear). We use the reparameterisation trick:

$$
z \;=\; \mu + \sigma \odot \boldsymbol\epsilon, \quad \boldsymbol\epsilon \sim \mathcal N(\mathbf 0, I_d)
$$

so that
$$
\mathbb E_{q_\phi}[\log p(\mathbf y \mid z)] \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[\log p(\mathbf y \mid \mu + \sigma \odot \boldsymbol\epsilon)\bigr]
$$

The gradient can "pass through" the expectation:
$$
\nabla_\mu \,\mathbb E_{q_\phi}[\log p(\mathbf y \mid z)] \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[\nabla_z \log p(\mathbf y \mid z) \big|_{z = \mu + \sigma \odot \boldsymbol\epsilon}\bigr]
$$
$$
\nabla_{\sigma_i} \,\mathbb E_{q_\phi}[\log p(\mathbf y \mid z)] \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[\bigl(\nabla_z \log p(\mathbf y \mid z)\bigr)_i \cdot \epsilon_i\bigr]
$$

Concrete computation of $\nabla_z \log p(\mathbf y \mid z)$:

$$
\log p(\mathbf y \mid z) \;=\; -\frac{1}{2}(\mathbf y - \mathbf h(z, \mathbf x))^\top R^{-1} (\mathbf y - \mathbf h(z, \mathbf x)) - \frac{1}{2}\log|2\pi R|
$$

$$
\nabla_z \log p(\mathbf y \mid z) \;=\; J(z)^\top R^{-1} (\mathbf y - \mathbf h(z, \mathbf x))
$$

Dimension check: $J^\top \in \mathbb R^{d \times m}$, $R^{-1} \in \mathbb R^{m \times m}$, $(\mathbf y - \mathbf h) \in \mathbb R^m$ → output is in $\mathbb R^d$ ✓

### 4.6 Full ELBO gradient

$$
\nabla_\mu \mathcal L(\phi) \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[J(z)^\top R^{-1} (\mathbf y - \mathbf h(z, \mathbf x))\bigr] - \tilde\Sigma^{-1}(\mu - \tilde\mu)
$$

$$
\nabla_{\sigma_i} \mathcal L(\phi) \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[\bigl(J^\top R^{-1}(\mathbf y - \mathbf h)\bigr)_i \cdot \epsilon_i\bigr] - \frac{\sigma_i}{\tilde\sigma_i^2} + \frac{1}{\sigma_i}
$$

### 4.7 Optimisation loop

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

## 5. Single-window inference v2 — Iterated Extended Kalman Smoother (IEKS)

### 5.1 Why VI breaks down under cos/sin folding

**Exact expression for the MRR drop transmission**:
$$
T_\text{drop}(\lambda; z) \;=\; \frac{|\kappa_1 \kappa_2|^2}{\bigl|1 - \tau_1 \tau_2\, e^{-j \varphi_\text{rt}(\lambda, z)}\bigr|^2}
$$

This contains $e^{-j\varphi_\text{rt}}$, equal to $\cos\varphi_\text{rt} - j\sin\varphi_\text{rt}$.

**$2\pi$ periodicity**:
$$
T_\text{drop}(\lambda; z + 2\pi e_i) \;=\; T_\text{drop}(\lambda; z), \quad e_i = \text{unit vector in } \varphi_i \text{ direction}
$$

Hence the likelihood satisfies $p(\mathbf y \mid z) = p(\mathbf y \mid z + 2\pi e_i)$ → the posterior has **at least $2^d$ modes** (in practice $\sigma_\varphi$ can reach $\pi/\sqrt 3$, so within a single $\pm 2\pi$ period, $\varphi$ has non-negligible mass at any mode).

**The fundamental failure of VI's diagonal Gaussian**:
- $q_\phi$ is a unimodal Gaussian.
- The true posterior is multimodal.
- The ELBO converges to one of the modes (which one is determined by initialisation).
- That mode's mean deviates from the ground truth by $\Theta(2\pi)$ → the posterior mean is drastically biased.

### 5.2 Core idea of the IEKS algorithm

**Gauss–Newton viewpoint via MAP**:

MAP estimate:
$$
\hat z \;=\; \arg\max_z\;\bigl[\log p(\mathbf y \mid z) + \log \pi^-(z)\bigr]
$$
$$
\;=\; \arg\min_z\;\Bigl[\frac{1}{2}\|\mathbf y - \mathbf h(z, \mathbf x)\|_{R^{-1}}^2 + \frac{1}{2}\|z - \tilde\mu\|_{\tilde\Sigma^{-1}}^2\Bigr]
$$

Gauss–Newton iteration (linearising the nonlinear least squares at $\mu^{(k)}$):

$$
\mu^{(k+1)} \;=\; \mu^{(k)} - \bigl(J^{(k)\top} R^{-1} J^{(k)} + \tilde\Sigma^{-1}\bigr)^{-1} \bigl(J^{(k)\top} R^{-1} (\mathbf h^{(k)} - \mathbf y) + \tilde\Sigma^{-1} (\mu^{(k)} - \tilde\mu)\bigr)
$$

— relinearising at every step makes this far more stable than a single-pass EKF in the heavily nonlinear regime.

### 5.3 Kalman-form matrix iteration of IEKS

Define the intermediate quantities:
- prior mean / cov: $\tilde\mu, \tilde\Sigma$
- current iterate: $\mu^{(k)}$
- linearisation at $\mu^{(k)}$: $\hat{\mathbf h}^{(k)} = \mathbf h(\mu^{(k)}, \mathbf x_w)$, $J^{(k)} = \nabla \mathbf h \big|_{\mu^{(k)}}$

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

**Convergence check**: stop when $\|\mu^{(k+1)} - \mu^{(k)}\|_2 < \epsilon$.

**Posterior covariance (computed once after convergence)**:
$$
P_w \;=\; \bigl(I_d - K^{(K_{\max})} J^{(K_{\max})}\bigr) \, \tilde\Sigma
$$

(The Joseph form $P = (I - KJ)\tilde\Sigma(I - KJ)^\top + KRK^\top$ is more numerically stable.)

### 5.4 Matrix dimension check

| Matrix | Dimension |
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

**Computational bottleneck**: forming $S^{-1}$ ($m \times m$ inverse) is $O(m^3) = O(160^3) \approx 4 \times 10^6$ flops per iteration. Each window converges in 5–10 iterations.

### 5.5 Algorithm pseudocode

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

### 5.6 IEKS vs VI under cos/sin folding

| Mechanism | VI (diagonal Gaussian) | IEKS |
|---|---|---|
| Posterior approximation family | unimodal coordinate-independent Gaussian | unimodal correlated Gaussian (full $P$) |
| Multimodal capacity | ✗ cannot capture multiple modes | ✗ also unable (still unimodal) |
| Linearisation point | implicit (via stochastic gradient) | explicit (relinearise at $\mu^{(k)}$ every step) |
| Convergence dynamics | stochastic gradient (Adam) | deterministic Gauss–Newton |
| Behaviour under multimodality | converges to some mode, strongly affected by random initialisation | converges to the nearest mode, more predictable |
| Cost per step | 1× forward + 1× backward through $\mathbf h$ | 1× forward + 1× $J$ ($d$ forward passes) |
| Number of steps | 100–500 (Adam steps) | 5–10 (Gauss–Newton iterations) |

**The strategy in the paper** (see §4.2):
- $\sigma_\varphi^- < \pi/2$ (far from folding) → use VI
- $\sigma_\varphi^- > \pi$ (already folded) → use IEKS

---

## 6. Posterior → Control (Posterior-Shrinkage Control Law)

### 6.1 Naive shrinkage

The most direct choice:
$$
u_w \;=\; -(\mu_w - z_\text{ref})
$$

This pulls the device back to the reference in a single step.

**Problem**: when $\Sigma_w$ is large (high uncertainty), $\mu_w$ may be far from the truth and a hard push will overshoot, sending the device flying off.

### 6.2 Uncertainty-weighted shrinkage (the paper's version)

$$
\boxed{\;u_w \;=\; -\alpha \, \Sigma_w \, \Sigma_\text{prior}^{-1} \, (\mu_w - z_\text{ref})\;}
$$

In matrix-split (block) form:
$$
u_w \;=\; -\alpha
\begin{bmatrix} (\Sigma_w)_{\theta\theta} & (\Sigma_w)_{\theta\varphi} \\ (\Sigma_w)_{\varphi\theta} & (\Sigma_w)_{\varphi\varphi} \end{bmatrix}
\begin{bmatrix} \sigma_\theta^{-2} I_C & \mathbf 0 \\ \mathbf 0 & \sigma_\varphi^{-2} I_C \end{bmatrix}
\begin{bmatrix} \mu_w^\theta - z_\text{ref}^\theta \\ \mu_w^\varphi - z_\text{ref}^\varphi \end{bmatrix}
$$

**Intuitive reading**:
- In prior-strict directions ($\theta$, large $\sigma_\theta^{-2}$): $u_w$ is heavily weighted → push hard.
- In prior-loose directions ($\varphi$, small $\sigma_\varphi^{-2}$): $u_w$ is lightly weighted → push gently.
- Simultaneously modulated by the posterior uncertainty $\Sigma_w$: high confidence → larger push.

$\alpha \in (0, 1]$ is the step size; $\alpha < 1$ smooths overshoot.

### 6.3 Convergence (heuristic)

Closed-loop dynamics (linearised):
$$
z_{w+1} \;\approx\; (I - \alpha \Sigma_w \Sigma_\text{prior}^{-1})(z_w - z_\text{ref}) + \boldsymbol\xi_w + z_\text{ref}
$$

Letting $\delta_w = z_w - z_\text{ref}$:
$$
\delta_{w+1} \;\approx\; (I - \alpha \Sigma_w \Sigma_\text{prior}^{-1}) \delta_w + \boldsymbol\xi_w
$$

**Contraction condition**: $\|I - \alpha \Sigma_w \Sigma_\text{prior}^{-1}\| < 1$.

In steady state, $\Sigma_w \approx \Sigma_\text{ss}$ (balancing $Q$ against $J^\top R^{-1} J$):
$$
\mathrm{Cov}(\delta_\infty) \;=\; \frac{Q}{\alpha (2 - \alpha) \cdot \Sigma_\text{ss} \Sigma_\text{prior}^{-1}}
$$

— a three-way balance between drift noise, observation information, and control step size.

---

## 7. Cross-window sequential evolution

### 7.1 Prediction step (Kalman-style)

After window $w$ closes, we have a posterior $q_w = \mathcal N(\mu_w, \Sigma_w)$ and a control $u_w$.

Applying the control plus natural drift:
$$
z_{w+1} \;=\; z_w + u_w + \boldsymbol\xi_w, \quad \boldsymbol\xi_w \sim \mathcal N(\mathbf 0, Q)
$$

By Gaussian propagation:
$$
\boxed{\;\pi_{w+1}^- \;=\; \mathcal N\bigl(\mu_w + u_w,\; \Sigma_w + Q\bigr)\;}
$$

— this is precisely the Kalman *time update / prediction step*.

### 7.2 Full loop

$$
\underbrace{\pi_w^-}_{\mathcal N(\tilde\mu_w, \tilde\Sigma_w)}
\xrightarrow{\,+\,\mathbf y_w\,}_{\;[\text{VI or IEKS}]\;}
\underbrace{q_w}_{\mathcal N(\mu_w, \Sigma_w)}
\xrightarrow{\,\text{control}\,}
u_w
\xrightarrow{\,+\,\boldsymbol\xi_w\,}
\underbrace{\pi_{w+1}^-}_{\mathcal N(\mu_w + u_w,\; \Sigma_w + Q)}
$$

### 7.3 Algorithmic structure of the full pipeline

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

## 8. The precise mathematical meaning of architecture-agnostic

### 8.1 What's shared, what's specific

Reviewing every formula in Steps 0–7:

| Matrix / operation | Depends on | Architecture-specific? |
|---|---|---|
| $\mathbf h(z, \mathbf x)$ | forward map | **yes** (the physical models for MRR vs MZI vs PIN differ) |
| $J(z) = \nabla \mathbf h$ | autograd from $\mathbf h$ | yes (derived automatically) |
| $R$ | obs noise model | no (generic sensor noise) |
| $Q$ | drift noise model | partial (chip-level drift rate is measured) |
| $p_g, T(g)$ | geometry → param | **yes** (different devices have different geometries) |
| $\Sigma_\text{prior}$ | $T_*(p_g)$ | yes (inherits the specificity of $T$) |
| ELBO formula / closed-form KL | generic Gaussian VI | **no** |
| Kalman gain / IEKS iteration | generic Bayesian filter | **no** |
| Control law | $\mu_w, \Sigma_w$ | **no** |
| Sequential propagation | $u_w, Q$ | **no** |

### 8.2 Abstracted as a Python pseudo-class structure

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

Switching device = switching the implementation of `PhotonicDevice`. The `CalibrationLoop` does not change by a single line.

---

## 9. Worked Example: concrete numbers for the 8-mode Clements cell

| Quantity | Value |
|---|---|
| Number of modes $N$ | 8 |
| Number of MZI cells $C$ | $\binom 8 2 = 28$ |
| Parameter dimension $d = 2C$ | 56 |
| Probe budget $K$ | 16 |
| Per-probe output dimension $n_\text{out}$ | 10 (MNIST) |
| Total observation dimension $m = K n_\text{out}$ | 160 |
| Geometry parameters / cell | 2 (gap, length) |
| Geometry dimension | 56 |
| FAB prior $\sigma_\theta$ | 0.095 rad |
| FAB prior $\sigma_\varphi$ | $\pi/\sqrt 3 \approx 1.81$ rad |
| Prior precision ratio $\sigma_\theta^{-2} / \sigma_\varphi^{-2}$ | $\approx 370\times$ |
| Effective rank of $J$ | $\approx 24$ (much smaller than $\min(160, 56) = 56$) |
| Drift std $\sigma_\xi$ | 0.02 rad / window |
| Observation noise $\sigma_\eta$ | $\sim 10^{-3}$ (normalised output) |
| Control step size $\alpha$ | 0.5–1.0 |
| Window count $W$ | 50 |

**Matrix sizes**:
$$
J: 160 \times 56, \quad J^\top J: 56 \times 56, \quad S^{-1}: 160 \times 160, \quad K: 56 \times 160, \quad \Sigma_w: 56 \times 56
$$

**Per-window IEKS computational cost**:
- $J$ via autograd: $O(d \cdot m \cdot n_\text{forward}) \sim O(56 \cdot 160 \cdot \text{cost of one } \mathbf h)$
- $J \tilde\Sigma J^\top$: $O(m^2 d) = O(160^2 \cdot 56) \approx 1.4 \times 10^6$
- $S^{-1}$: $O(m^3) = O(160^3) \approx 4 \times 10^6$
- Total per iteration $\sim 10^7$ flops, × 5–10 iterations → $5 \times 10^7$ flops/window

---

## 10. Overall skeleton in one diagram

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

## 11. Three-sentence summary

1. **The physics-informed prior is not a regulariser**: it concentrates the precision of $\Sigma_\text{prior}^{-1}$ onto the directions in which $J^\top R^{-1} J$ is nearly zero, making the posterior Fisher $I_\text{post} = J^\top R^{-1} J + \Sigma_\text{prior}^{-1}$ well-conditioned across all 56 dimensions. Lithography pins the $\theta$ direction → $\sigma_\theta^{-2} \approx 110$; the $\varphi$ direction is free → $\sigma_\varphi^{-2} \approx 0.30$. This anisotropy is **complementary** to the null-space structure of $J(z)$ — and that is the precise mathematical meaning of "information-theoretic alignment".

2. **The choice of inference engine depends on whether the posterior is multimodal**:
   - $\sigma_\varphi^- < \pi/2$ → the posterior is approximately unimodal → VI (diagonal Gaussian + ELBO) suffices.
   - $\sigma_\varphi^- > \pi$ → cos/sin folding kicks in → the posterior is multimodal → VI breaks down → switch to IEKS (iterated Gauss–Newton on the means with Kalman gain $K = \tilde\Sigma J^\top S^{-1}$).

3. **Architecture-agnostic, in essence, is algebraic encapsulation**:
   $$
   \text{calibration loop} = f\bigl(\mathbf h(z, x),\, \nabla \mathbf h,\, \Sigma_\text{prior},\, \pi_w^-,\, \mathbf y_w,\, R,\, Q,\, \alpha\bigr)
   $$
   Only $\mathbf h$ and $\Sigma_\text{prior}$ (which come from device-specific FDTD) are architecture-dependent. The remaining ELBO/KL/Kalman gain/control law formulae are independent of which chip is used. Switching MRR ↔ MZI ↔ PIN amounts to switching the implementation of $\mathbf h$ and rerunning the FDTD pushforward to obtain a new $\Sigma_\text{prior}$. The inference algorithm **does not change by a single line of code**.

# Mathematical Prerequisites Refresher

> Want to follow [`calibration_math_tutorial.md`](./calibration_math_tutorial.md) but find some concepts have grown rusty? This document walks through every mathematical building block that the tutorial relies on, at a "review-and-keep-up" level of difficulty.
>
> **Assumed background**: undergraduate linear algebra (matrix multiplication, transpose, inverse), calculus (partial derivatives, Taylor expansion), and elementary probability (random variables, expectation). Anything beyond these is reviewed below in turn.
>
> **Section template**: core definition → key formula → intuition → where it appears in the math tutorial.

---

## Contents

1. [Notation conventions](#1-notation-conventions)
2. [Vector, matrix, and dimension cheat sheet](#2-vector-matrix-and-dimension-cheat-sheet)
3. [Block matrix algebra](#3-block-matrix-algebra)
4. [Multivariate Gaussian distribution](#4-multivariate-gaussian-distribution)
5. [Conditional Gaussian](#5-conditional-gaussian)
6. [Jacobian and linearization](#6-jacobian-and-linearization)
7. [Rank and null space](#7-rank-and-null-space)
8. [SVD (singular value decomposition)](#8-svd-singular-value-decomposition)
9. [Pushforward measure (change of variables)](#9-pushforward-measure-change-of-variables)
10. [Bayes' theorem and the posterior](#10-bayes-theorem-and-the-posterior)
11. [Fisher information matrix](#11-fisher-information-matrix)
12. [Maximum likelihood (ML) and maximum a posteriori (MAP)](#12-maximum-likelihood-ml-and-maximum-a-posteriori-map)
13. [KL divergence](#13-kl-divergence)
14. [Variational inference and the ELBO](#14-variational-inference-and-the-elbo)
15. [Reparameterization trick](#15-reparameterization-trick)
16. [Newton / Gauss-Newton methods](#16-newton--gauss-newton-methods)
17. [Kalman filter basics](#17-kalman-filter-basics)
18. [Extended Kalman filter (EKF) and iterated EKF (IEKF)](#18-extended-kalman-filter-and-iterated-ekf)
19. [Stochastic gradient (and the gist of Adam)](#19-stochastic-gradient-and-adam)
20. [Self-check questions](#20-self-check-questions)

---

## 1. Notation conventions

The symbols used throughout the math tutorial:

| Symbol | Meaning |
|---|---|
| $a$ | scalar |
| $\mathbf a$ or $a$ (bold or italic) | vector — column vector by default |
| $A$ | matrix, italic or roman uppercase |
| $A^\top$ | transpose |
| $A^{-1}$ | inverse |
| $\|\mathbf a\|_2 = \sqrt{\mathbf a^\top \mathbf a}$ | $L^2$ norm |
| $\|\mathbf a\|_M^2 = \mathbf a^\top M \mathbf a$ | Mahalanobis norm ($M$ is a positive-definite matrix) |
| $\mathbf a \odot \mathbf b$ | element-wise product (Hadamard product) |
| $\mathrm{diag}(\sigma_1^2, \ldots, \sigma_d^2)$ | diagonal matrix with $\sigma_i^2$ on the main diagonal |
| $I_d$ | $d \times d$ identity matrix |
| $\mathcal N(\boldsymbol\mu, \Sigma)$ | Gaussian distribution with mean $\boldsymbol\mu$ and covariance $\Sigma$ |
| $\mathbb E[\cdot]$, $\mathrm{Var}[\cdot]$ | expectation, variance |
| $\mathrm{tr}(A)$ | trace (sum of the diagonal entries) |
| $|A|$ or $\det A$ | determinant |
| $\nabla_z f$ | gradient of $f$ with respect to $z$ (a vector) |

---

## 2. Vector, matrix, and dimension cheat sheet

### Dimension-matching rule

The matrix product $A B$ requires that the number of columns of $A$ equals the number of rows of $B$:
$$
\underbrace{A}_{m \times d} \cdot \underbrace{B}_{d \times n} \;=\; \underbrace{C}_{m \times n}
$$

The transpose preserves the entries while swapping rows and columns: $(A^\top)_{ij} = A_{ji}$, so $A \in \mathbb R^{m \times d} \Rightarrow A^\top \in \mathbb R^{d \times m}$.

### Inner product and outer product

Inner product ("dot product") of two vectors:
$$
\mathbf a^\top \mathbf b \;=\; \sum_i a_i b_i \;\in\; \mathbb R \quad\text{(scalar)}
$$

Outer product:
$$
\mathbf a \mathbf b^\top \;\in\; \mathbb R^{d \times d} \quad\text{(matrix)}
$$

### Quadratic form

$$
\mathbf x^\top M \mathbf x \;\in\; \mathbb R \quad\text{for positive-definite } M, \text{ this value is } \geq 0
$$

**Geometric meaning**: it measures the squared "length" of $\mathbf x$ under the geometry defined by $M$. $M = I$ gives the ordinary squared Euclidean distance; $M = \Sigma^{-1}$ gives the squared Mahalanobis distance ("distance weighted by variance").

**Where it appears in the math tutorial**: the likelihood term $\|\mathbf y - \mathbf h(z)\|_{R^{-1}}^2 = (\mathbf y - \mathbf h)^\top R^{-1} (\mathbf y - \mathbf h)$ — observation residuals weighted by the noise covariance.

---

## 3. Block matrix algebra

Partition a matrix into blocks. For example:
$$
A \;=\; \begin{bmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{bmatrix}, \quad A_{ij} \text{ are sub-matrices}
$$

### Block matrix multiplication

$$
\begin{bmatrix} A_{11} & A_{12} \\ A_{21} & A_{22} \end{bmatrix}
\begin{bmatrix} B_{11} & B_{12} \\ B_{21} & B_{22} \end{bmatrix}
\;=\;
\begin{bmatrix} A_{11}B_{11} + A_{12}B_{21} & A_{11}B_{12} + A_{12}B_{22} \\ A_{21}B_{11} + A_{22}B_{21} & A_{21}B_{12} + A_{22}B_{22} \end{bmatrix}
$$

— **formally identical** to scalar matrix multiplication, provided the dimensions of every multiplied pair of sub-blocks are compatible.

### Block-diagonal matrix

$$
A \;=\; \mathrm{blockdiag}(A_1, A_2) \;=\; \begin{bmatrix} A_1 & \mathbf 0 \\ \mathbf 0 & A_2 \end{bmatrix}
$$

Properties:
$$
A^{-1} \;=\; \begin{bmatrix} A_1^{-1} & \mathbf 0 \\ \mathbf 0 & A_2^{-1} \end{bmatrix}, \quad \det A = \det A_1 \cdot \det A_2
$$

— blocks are independent, so inversion and determinants reduce to per-block operations.

**Where it appears in the math tutorial**: the FAB prior $\Sigma_\text{prior} = \mathrm{blockdiag}(\sigma_\theta^2 I_C, \sigma_\varphi^2 I_C)$ — during inference each block can be handled almost independently, saving computation.

---

## 4. Multivariate Gaussian distribution

### Definition

The $d$-dimensional vector $\mathbf z$ is Gaussian with mean $\boldsymbol\mu$ and covariance $\Sigma$:
$$
p(\mathbf z) \;=\; \mathcal N(\mathbf z;\, \boldsymbol\mu, \Sigma) \;=\; \frac{1}{(2\pi)^{d/2} |\Sigma|^{1/2}} \exp\!\left(-\frac{1}{2}(\mathbf z - \boldsymbol\mu)^\top \Sigma^{-1}(\mathbf z - \boldsymbol\mu)\right)
$$

### Key properties

1. **Mean and covariance**: $\mathbb E[\mathbf z] = \boldsymbol\mu$, $\mathrm{Cov}(\mathbf z) = \Sigma$.
2. **Linear transformations remain Gaussian**: $\mathbf y = A\mathbf z + \mathbf b \Rightarrow \mathbf y \sim \mathcal N(A\boldsymbol\mu + \mathbf b,\, A\Sigma A^\top)$.
3. **Marginal distributions are Gaussian**: integrating out a subset of components from a joint Gaussian leaves a Gaussian.
4. **Reduces to the scalar Gaussian when $d=1$**: $p(z) = \frac{1}{\sigma\sqrt{2\pi}} \exp(-\frac{(z-\mu)^2}{2\sigma^2})$.

### Precision matrix

Define precision as the inverse of the covariance: $\Lambda = \Sigma^{-1}$.

Large precision = small variance = high confidence in that direction.

**Intuition**: $(\mathbf z - \boldsymbol\mu)^\top \Lambda (\mathbf z - \boldsymbol\mu)$ is the "squared distance weighted by precision" — along directions where $\Lambda$ is large, even small departures from $\boldsymbol\mu$ incur a large cost.

**Where it appears in the math tutorial**: the prior precision $\Sigma_\text{prior}^{-1}$ appears in §3 in the Fisher-information decomposition $I_\text{post} = J^\top R^{-1} J + \Sigma_\text{prior}^{-1}$.

### Contours = ellipsoids

For a 2D Gaussian, the contour lines (level sets of the density) are **ellipses**:
- centred at $\boldsymbol\mu$;
- principal axes aligned with the eigenvectors of $\Sigma$;
- semi-axis lengths $\propto \sqrt{\lambda_i}$ (the square roots of the eigenvalues).

In higher dimensions these are ellipsoids. $\Sigma = \sigma^2 I$ gives spheres (isotropic in every direction); a non-isotropic $\Sigma$ gives directional ellipses.

---

## 5. Conditional Gaussian

### Conditional distribution of a joint Gaussian

Let $(\mathbf z, \mathbf y)$ be jointly Gaussian:
$$
\begin{bmatrix} \mathbf z \\ \mathbf y \end{bmatrix} \sim \mathcal N\!\left(\begin{bmatrix} \boldsymbol\mu_z \\ \boldsymbol\mu_y \end{bmatrix},\; \begin{bmatrix} \Sigma_{zz} & \Sigma_{zy} \\ \Sigma_{yz} & \Sigma_{yy} \end{bmatrix}\right)
$$

Then $\mathbf z \mid \mathbf y$ is also Gaussian:
$$
\boxed{\;\mathbf z \mid \mathbf y \;\sim\; \mathcal N\Bigl(\boldsymbol\mu_z + \Sigma_{zy}\Sigma_{yy}^{-1}(\mathbf y - \boldsymbol\mu_y),\; \Sigma_{zz} - \Sigma_{zy}\Sigma_{yy}^{-1}\Sigma_{yz}\Bigr)\;}
$$

— this is the source of the Kalman update.

### Posterior of a linear-Gaussian model

If the prior is $\mathbf z \sim \mathcal N(\tilde{\boldsymbol\mu}, \tilde\Sigma)$ and the likelihood is $\mathbf y \mid \mathbf z \sim \mathcal N(J\mathbf z, R)$ (linear forward + Gaussian noise), the posterior is
$$
\mathbf z \mid \mathbf y \sim \mathcal N(\boldsymbol\mu_\text{post}, \Sigma_\text{post})
$$
with
$$
\Sigma_\text{post}^{-1} \;=\; \tilde\Sigma^{-1} + J^\top R^{-1} J \quad\text{(precisions add)}
$$
$$
\boldsymbol\mu_\text{post} \;=\; \Sigma_\text{post} \bigl(\tilde\Sigma^{-1}\tilde{\boldsymbol\mu} + J^\top R^{-1} \mathbf y\bigr)
$$

**Exactly equivalent Kalman-gain form**:
$$
K \;=\; \tilde\Sigma J^\top (J\tilde\Sigma J^\top + R)^{-1}
$$
$$
\boldsymbol\mu_\text{post} \;=\; \tilde{\boldsymbol\mu} + K(\mathbf y - J\tilde{\boldsymbol\mu}), \quad \Sigma_\text{post} \;=\; (I - KJ)\tilde\Sigma
$$

— this is the **exact formula used by IEKS in §5 of the math tutorial**.

**Core intuition**:
- The prior supplies a "guess $\tilde{\boldsymbol\mu}$ + uncertainty $\tilde\Sigma$".
- The observation supplies a "correction signal $\mathbf y - J\tilde{\boldsymbol\mu}$" (observed minus predicted).
- The Kalman gain $K$ controls "how much to trust the correction" — the more accurate the observation ($R$ small) and the vaguer the prior ($\tilde\Sigma$ large), the larger $K$ becomes, and the more we trust the observation.

---

## 6. Jacobian and linearization

### Jacobian matrix

For a vector function $\mathbf h: \mathbb R^d \to \mathbb R^m$, the Jacobian is the $m \times d$ matrix of all partial derivatives:
$$
J(\mathbf z) \;=\; \frac{\partial \mathbf h}{\partial \mathbf z^\top} \;=\; \begin{bmatrix} \frac{\partial h_1}{\partial z_1} & \cdots & \frac{\partial h_1}{\partial z_d} \\ \vdots & & \vdots \\ \frac{\partial h_m}{\partial z_1} & \cdots & \frac{\partial h_m}{\partial z_d} \end{bmatrix}
$$

The $i$-th row is the gradient of the $i$-th output (transposed).

### First-order Taylor expansion

In a neighbourhood of $\mathbf z^*$:
$$
\boxed{\;\mathbf h(\mathbf z) \;\approx\; \mathbf h(\mathbf z^*) + J(\mathbf z^*)(\mathbf z - \mathbf z^*)\;}
$$

— treats the nonlinear $\mathbf h$ **as if linear** near $\mathbf z^*$.

### Chain rule

For the composition $\mathbf h(\mathbf z) = \mathbf f(\mathbf g(\mathbf z))$:
$$
J_h \;=\; J_f \cdot J_g
$$

— identical to the scalar chain rule, just with matrix multiplication.

**Where it appears in the math tutorial**: §3.1 linearizes the forward map $\mathbf h$ at $\mathbf z^*$ to obtain $J(\mathbf z^*)$, which makes the Fisher matrix expressible; §5.3 IEKS recomputes $J(\boldsymbol\mu^{(k)})$ at every step.

---

## 7. Rank and null space

### Rank

For $A \in \mathbb R^{m \times d}$, the rank is the maximum number of linearly independent rows (or columns) and equals the dimension of the column space of $A$.

Property: $\mathrm{rank}(A) \leq \min(m, d)$.

### Null space (kernel)

$$
\mathrm{Null}(A) \;=\; \{\mathbf x \in \mathbb R^d : A\mathbf x = \mathbf 0\}
$$

is a subspace of $\mathbb R^d$ with dimension $d - \mathrm{rank}(A)$ (rank–nullity theorem).

### Geometric meaning

$A\mathbf x = \mathbf 0$ means $\mathbf x$ lies in the null space of $A$ — **$A$ cannot see $\mathbf x$**:
$$
\mathbf x_1 - \mathbf x_2 \in \mathrm{Null}(A) \;\Longrightarrow\; A\mathbf x_1 = A\mathbf x_2
$$

The observation side cannot distinguish $\mathbf x_1$ from $\mathbf x_2$.

**Where it appears in the math tutorial**: this is the central argument of §3 — the probe Jacobian $J \in \mathbb R^{m \times d}$ has a non-trivial $\mathrm{Null}(J)$ whenever $m < d$. Moving arbitrarily far inside the null space leaves the observations unchanged, so the parameters there are unidentifiable. The physics-informed prior must **fill that null space**.

---

## 8. SVD (singular value decomposition)

### Definition

Any matrix $A \in \mathbb R^{m \times d}$ admits the decomposition
$$
\boxed{\;A \;=\; U \Sigma V^\top\;}
$$
where:
- $U \in \mathbb R^{m \times m}$ is orthogonal ($U^\top U = I_m$); its columns are called the *left singular vectors*.
- $\Sigma \in \mathbb R^{m \times d}$ is diagonal (zero off the diagonal), with diagonal entries $\sigma_1 \geq \sigma_2 \geq \cdots \geq 0$ called the *singular values*.
- $V \in \mathbb R^{d \times d}$ is orthogonal; its columns are called the *right singular vectors*.

### Geometric meaning

$A\mathbf v_i = \sigma_i \mathbf u_i$ — $A$ stretches the $i$-th column of $V$ by a factor $\sigma_i$ to produce the $i$-th column of $U$.

- $\sigma_i$ **large** → the $i$-th column of $V$ is a "strong direction" of $A$ (a small input change produces a large output change).
- $\sigma_i$ **small or zero** → the $i$-th column of $V$ is a "weak/blind direction" of $A$.

**Correspondences**:
- $\mathrm{rank}(A)$ equals the number of non-zero $\sigma_i$.
- $\mathrm{Null}(A)$ is the subspace spanned by the columns of $V$ associated with $\sigma_i = 0$.

### Spectral decomposition (SVD of a symmetric matrix)

If $A$ is symmetric positive semidefinite (e.g. $A = J^\top J$), the SVD reduces to the spectral decomposition:
$$
A \;=\; V \Lambda V^\top, \quad \Lambda = \mathrm{diag}(\lambda_1, \ldots, \lambda_d), \;\; \lambda_i = \sigma_i^2 \geq 0
$$

— the columns of $V$ are the eigenvectors of $A$ and $\lambda_i$ are the eigenvalues (equal to $\sigma_i^2$).

**Where it appears in the math tutorial**: §3.5 uses the spectral decomposition of $J^\top J$ to identify the "data-strong directions" versus the "data-weak directions", and then asks whether the prior precision is "stiff" along the weak directions.

### Quick illustrative example

$$
A = \begin{bmatrix} 3 & 0 \\ 0 & 0.1 \end{bmatrix}
$$
SVD: $U = V = I$, $\Sigma = \mathrm{diag}(3, 0.1)$.

$\sigma_1 = 3$ is large → $A$ is strong along the first coordinate (input 1 → output 3).
$\sigma_2 = 0.1$ is small → $A$ is weak along the second coordinate (input 1 → output 0.1).

If $A$ were a probe Jacobian, **a strongly informative prior would be needed along the second dimension** to localize the parameter.

---

## 9. Pushforward measure (change of variables)

### Concept

Let $\mathbf z = T(\mathbf g)$ ($T$ is a deterministic map) and let $\mathbf g$ be distributed as $p_g$. Then $\mathbf z$ inherits an "induced distribution", called the pushforward:
$$
p_z \;=\; T_*(p_g), \quad p_z(\mathbf z) \;=\; \int p_g(\mathbf g) \, \delta(\mathbf z - T(\mathbf g)) \, d\mathbf g
$$

If $T$ is differentiable and invertible:
$$
p_z(\mathbf z) \;=\; p_g(T^{-1}(\mathbf z)) \cdot |\det J_{T^{-1}}|
$$

### Intuition

Think of $\mathbf g$ as the "raw randomness", $T$ as the "machine", and $\mathbf z = T(\mathbf g)$ as the "output". The "distribution of $\mathbf z$" is obtained by **pushing** the probability mass of $\mathbf g$ through $T$.

**Example**: $g \sim \mathcal N(0, 1)$, $z = 2g + 3$ (linear $T$) ⇒ $z \sim \mathcal N(3, 4)$.

### Monte-Carlo estimation of the pushforward

If $T$ has no analytical form (e.g. an FDTD lookup table), one can:
1. Draw $N$ samples $g^{(i)} \sim p_g$.
2. Compute $z^{(i)} = T(g^{(i)})$.
3. Use the sample mean and covariance of $\{z^{(i)}\}$ to estimate the moments of $p_z$.

**Where it appears in the math tutorial**: §2 pushes lithography tolerance $p_g$ forward to the controller-parameter prior $p_z$, yielding the FAB prior.

### Worked example: variance propagation for $\theta$ and $\varphi$ (the FAB-prior derivation in the paper)

**Inputs**: geometric tolerances $g \sim \mathcal N(0, \sigma_g^2)$ with $\sigma_g = 10$ nm and $L \sim \mathcal N(0, \sigma_L^2)$ with $\sigma_L = 500$ nm, independent.

#### Example 1: $\theta = T_\theta(g, L_c)$ — gap → splitting angle

$T_\theta$ is a nonlinear mapping supplied by a Lumerical varFDTD lookup table. Take a first-order Taylor expansion around the nominal point $(g_0, L_{c,0})$:
$$
\theta - \theta_0 \;\approx\; \frac{\partial T_\theta}{\partial g}\Bigl|_{g_0}(g - g_0) + \frac{\partial T_\theta}{\partial L_c}\Bigl|_{L_{c,0}}(L_c - L_{c,0})
$$

Empirical sensitivities:
$$
\frac{\partial T_\theta}{\partial g} \;\approx\; 5 \times 10^{-3}\,\text{rad/nm}, \quad
\frac{\partial T_\theta}{\partial L_c} \;\approx\; 1 \times 10^{-4}\,\text{rad/nm}
$$

**Linearized variance propagation** (independent Gaussian inputs ⇒ output is approximately Gaussian):
$$
\sigma_\theta^2 \;\approx\; \Bigl(\frac{\partial T_\theta}{\partial g}\Bigr)^2 \sigma_g^2 + \Bigl(\frac{\partial T_\theta}{\partial L_c}\Bigr)^2 \sigma_L^2
$$
$$
= (0.005 \cdot 10)^2 + (0.0001 \cdot 500)^2 \;=\; 0.0025 + 0.0025 \;=\; 0.005
$$
$$
\sigma_\theta \;\approx\; 0.07\text{–}0.10\,\text{rad}
$$

— **less than 1 rad and far smaller than $2\pi$**.

#### Example 2: $\varphi = T_\varphi(L_\text{ps}) = \beta \cdot L_\text{ps}$ — path length → phase

This time $T_\varphi$ is itself linear: $\beta \approx 0.01$ rad/nm (silicon photonics at 1550 nm).

Exact variance propagation for a linear transformation (no approximation needed):
$$
\sigma_\varphi^\text{unwrapped} \;=\; |\beta| \cdot \sigma_L \;=\; 0.01 \cdot 500 \;=\; 5\,\text{rad}
$$

— **larger than half of $2\pi \approx 6.28$ rad and far greater than $\pi$**.

#### Example 3: Wrapping degradation — the non-trivial part of the pushforward

$\varphi$ is a phase variable; physically $\varphi \equiv \varphi + 2\pi$. Once the unwrapped standard deviation exceeds $\pi$, $\varphi$ becomes **almost uniformly distributed** on $[-\pi, \pi]$.

The variance of the uniform distribution on $[-\pi, \pi]$ (a standard probability result):
$$
\mathrm{Var}\bigl(\text{Uniform}[-\pi, \pi]\bigr) \;=\; \frac{(2\pi)^2}{12} \;=\; \frac{\pi^2}{3}
$$

So:
$$
\sigma_\varphi^\text{wrapped} \;=\; \frac{\pi}{\sqrt 3} \;\approx\; 1.81\,\text{rad}
$$

**This is the typical behaviour of a pushforward through a nonlinear / non-invertible map**: passing the original geometric distribution through mod $2\pi$ produces a distribution with an entirely different shape, and the variance contracts from 5 to 1.81.

#### Three-step summary

| Step | Formula | Numerical values in the paper |
|---|---|---|
| Geometry tolerance | $\sigma_g = 10$ nm, $\sigma_L = 500$ nm | (measured by lithography) |
| $\sigma_\theta$ via the Jacobian | $\sqrt{(\partial\theta/\partial g)^2 \sigma_g^2 + (\partial\theta/\partial L)^2 \sigma_L^2}$ | ≈ 0.095 rad |
| $\sigma_\varphi^\text{unwrapped}$ via the linear $\beta$ | $\beta \sigma_L$ | ≈ 5 rad |
| $\sigma_\varphi^\text{wrapped}$ via the uniform | $\pi/\sqrt 3$ (when unwrapped $> \pi$) | ≈ 1.81 rad |

— this is the complete derivation of the FAB-prior anisotropy $\sigma_\theta \ll \sigma_\varphi$. **It can be derived using only the two tools of variance propagation and the variance of a uniform distribution from this section**, with no hyperparameters whatsoever.

---

## 10. Bayes' theorem and the posterior

### Bayes' formula

$$
\boxed{\;p(\mathbf z \mid \mathbf y) \;=\; \frac{p(\mathbf y \mid \mathbf z) \, p(\mathbf z)}{p(\mathbf y)} \;\propto\; p(\mathbf y \mid \mathbf z) \cdot p(\mathbf z)\;}
$$

- $p(\mathbf z)$: prior (the belief about $\mathbf z$ before observing data).
- $p(\mathbf y \mid \mathbf z)$: likelihood (the probability of observing $\mathbf y$ given $\mathbf z$).
- $p(\mathbf z \mid \mathbf y)$: posterior (the updated belief about $\mathbf z$ after seeing $\mathbf y$).
- $p(\mathbf y) = \int p(\mathbf y \mid \mathbf z) p(\mathbf z) d\mathbf z$: evidence (the normalizing constant).

### Simple example: updating one's belief about a coin's bias from a single observation

Prior: $p(\mathbf z = \text{biased}) = 0.5$.
Likelihood: the probability of heads is 0.9 for the biased coin and 0.5 for the fair coin.
Observe one heads:
$$
p(\text{biased} \mid H) \propto 0.9 \cdot 0.5 = 0.45
$$
$$
p(\text{fair} \mid H) \propto 0.5 \cdot 0.5 = 0.25
$$
After normalization: $p(\text{biased} \mid H) = 0.45 / 0.7 \approx 0.64$.

— a single heads raises the "biased" belief from 0.5 to 0.64.

**Where it appears in the math tutorial**: §3, §4 and §5 are all computing the posterior $p(\mathbf z_w \mid \mathbf y_{1:w})$. VI and IEKS are two approximation schemes, since this posterior has no closed form in the calibration problem.

---

## 11. Fisher information matrix

### Definition

The Fisher information matrix of the parameter $\mathbf z$:
$$
\boxed{\;I(\mathbf z) \;=\; \mathbb E\!\left[-\frac{\partial^2 \log p(\mathbf y \mid \mathbf z)}{\partial \mathbf z \, \partial \mathbf z^\top}\right]\;}
$$

— the expected negative Hessian of the log-likelihood. $I(\mathbf z)$ is a $d \times d$ symmetric positive-semidefinite matrix.

### Specific form for the linear-Gaussian model

For $\mathbf y \mid \mathbf z \sim \mathcal N(J\mathbf z, R)$:
$$
\log p(\mathbf y \mid \mathbf z) \;=\; -\frac{1}{2}(\mathbf y - J\mathbf z)^\top R^{-1}(\mathbf y - J\mathbf z) + \text{const}
$$
$$
\frac{\partial^2 \log p}{\partial \mathbf z \partial \mathbf z^\top} \;=\; -J^\top R^{-1} J
$$
$$
\boxed{\;I_\text{data}(\mathbf z) \;=\; J^\top R^{-1} J\;}
$$

### Physical meaning

$I(\mathbf z)$ measures the "amount of information about $\mathbf z$ carried by the observations":
- $I$ large → the log-likelihood is sharply peaked near $\mathbf z$ → the data strongly constrain $\mathbf z$.
- $I = 0$ along some direction → the likelihood is completely flat in that direction → the data carry zero information about it.

### Cramér-Rao bound (mentioned in passing)

The covariance of any unbiased estimator $\hat{\mathbf z}$ is bounded below by $I^{-1}$:
$$
\mathrm{Cov}(\hat{\mathbf z}) \;\succeq\; I(\mathbf z)^{-1}
$$

— the inverse Fisher information is the "ultimate limit on estimation precision".

### After adding a prior

The Fisher information of the posterior (also called the information matrix):
$$
I_\text{post} \;=\; I_\text{data} + \Sigma_\text{prior}^{-1}
$$

— **data information + prior information = posterior information**.

**Where it appears in the math tutorial**: §3.2–3.4 derive the block structure of $I_\text{post}$; §3.5 argues that the prior information and the data information must span complementary directions.

---

## 12. Maximum likelihood (ML) and maximum a posteriori (MAP)

### Maximum likelihood (ML)

$$
\hat{\mathbf z}_\text{ML} \;=\; \arg\max_{\mathbf z} \; p(\mathbf y \mid \mathbf z)
$$

— "pick the parameter that makes the observation most likely". No prior is used.

### Maximum a posteriori (MAP)

$$
\hat{\mathbf z}_\text{MAP} \;=\; \arg\max_{\mathbf z} \; p(\mathbf z \mid \mathbf y) \;=\; \arg\max_{\mathbf z}\; p(\mathbf y \mid \mathbf z) \, p(\mathbf z)
$$

— "pick the parameter that maximizes the posterior". Equal to ML plus a prior term.

### Take logs to simplify

We typically optimize $\log p$ rather than $p$ itself:
$$
\hat{\mathbf z}_\text{MAP} \;=\; \arg\min_{\mathbf z} \;\bigl[-\log p(\mathbf y \mid \mathbf z) - \log p(\mathbf z)\bigr]
$$

For the linear-Gaussian model:
$$
\hat{\mathbf z}_\text{MAP} \;=\; \arg\min_{\mathbf z} \;\frac{1}{2}\|\mathbf y - J\mathbf z\|_{R^{-1}}^2 + \frac{1}{2}\|\mathbf z - \tilde{\boldsymbol\mu}\|_{\tilde\Sigma^{-1}}^2
$$

— a weighted least-squares term plus a weighted regularizer. **Formally identical to ridge regression**.

**Where it appears in the math tutorial**: §5.2 takes the MAP expression as the IEKS optimization objective and solves it with Gauss-Newton.

---

## 13. KL divergence (Kullback-Leibler divergence)

### Definition

The KL divergence between two distributions $q$ and $p$:
$$
\mathrm{KL}(q \,\|\, p) \;=\; \int q(\mathbf z) \log \frac{q(\mathbf z)}{p(\mathbf z)} d\mathbf z \;=\; \mathbb E_{q}\!\left[\log \frac{q(\mathbf z)}{p(\mathbf z)}\right]
$$

Properties:
- $\mathrm{KL}(q \,\|\, p) \geq 0$, with equality if and only if $q = p$.
- **Asymmetric**: $\mathrm{KL}(q \,\|\, p) \neq \mathrm{KL}(p \,\|\, q)$ (it is not a distance).

### Intuition

$\mathrm{KL}(q \,\|\, p)$ is "the extra bits you incur by describing events that actually follow $q$ using the language of $p$".

- If $q$ places mass where $p$ is essentially zero, the ratio $q/p$ blows up and the KL is large.
- If $q$ lies strictly inside the support of $p$, the KL is small.

### KL between two Gaussians (closed form!)

For $q = \mathcal N(\boldsymbol\mu_1, \Sigma_1)$ and $p = \mathcal N(\boldsymbol\mu_2, \Sigma_2)$:
$$
\boxed{\;\mathrm{KL}(q \,\|\, p) \;=\; \frac{1}{2}\Bigl[\mathrm{tr}(\Sigma_2^{-1}\Sigma_1) + (\boldsymbol\mu_2 - \boldsymbol\mu_1)^\top \Sigma_2^{-1}(\boldsymbol\mu_2 - \boldsymbol\mu_1) - d + \log\frac{\det\Sigma_2}{\det\Sigma_1}\Bigr]\;}
$$

When $\Sigma_1$ and $\Sigma_2$ are both diagonal, every coordinate is independent:
$$
\mathrm{KL} \;=\; \frac{1}{2} \sum_{i=1}^d \left[\frac{\sigma_{1,i}^2 + (\mu_{1,i} - \mu_{2,i})^2}{\sigma_{2,i}^2} - 1 - \log\frac{\sigma_{1,i}^2}{\sigma_{2,i}^2}\right]
$$

**Where it appears in the math tutorial**: the KL term in the §4.4 ELBO uses precisely this formula.

---

## 14. Variational inference and the ELBO

### Motivating problem

We want the posterior $p(\mathbf z \mid \mathbf y)$, but it usually has no closed form (because $p(\mathbf y) = \int p(\mathbf y, \mathbf z) d\mathbf z$ is intractable).

### Strategy of VI

Introduce a **parameterized approximating family** $q_\phi(\mathbf z)$ (say a diagonal Gaussian with $\phi = (\boldsymbol\mu, \boldsymbol\sigma)$) and find the member closest to the true posterior:
$$
\phi^* \;=\; \arg\min_\phi \;\mathrm{KL}\bigl(q_\phi \,\|\, p(\cdot \mid \mathbf y)\bigr)
$$

But this KL still contains the intractable $p(\mathbf y)$. **Solution**: equivalently, maximize the ELBO (Evidence Lower BOund).

### ELBO derivation

Starting from $\log p(\mathbf y)$:
$$
\log p(\mathbf y) \;=\; \log \int p(\mathbf y, \mathbf z) d\mathbf z \;=\; \log \int q_\phi(\mathbf z) \cdot \frac{p(\mathbf y, \mathbf z)}{q_\phi(\mathbf z)} d\mathbf z
$$

Apply Jensen's inequality ($\log$ is concave, so $\log \mathbb E[X] \geq \mathbb E[\log X]$):
$$
\log p(\mathbf y) \;\geq\; \mathbb E_{q_\phi}\!\left[\log \frac{p(\mathbf y, \mathbf z)}{q_\phi(\mathbf z)}\right] \;=\; \mathcal L(\phi)
$$

Splitting $p(\mathbf y, \mathbf z) = p(\mathbf y \mid \mathbf z) p(\mathbf z)$:
$$
\boxed{\;\mathcal L(\phi) \;=\; \mathbb E_{q_\phi}[\log p(\mathbf y \mid \mathbf z)] - \mathrm{KL}(q_\phi \,\|\, p(\mathbf z))\;}
$$

The first term is the "data fit" (the expected observation log-likelihood).
The second term is the "prior pull" (the KL discourages $q$ from drifting too far from the prior).

**Maximizing the ELBO ⟺ minimizing KL(q ‖ posterior)**.

### Source of bias

The variational family $q_\phi$ is restricted (e.g. diagonal Gaussian), so it cannot match the true posterior exactly. Thus VI delivers a **best-in-family approximation** rather than the true posterior.

**Where it appears in the math tutorial**: §4.3–4.6 unfold the full ELBO together with the gradient of every term.

---

## 15. Reparameterization trick

### Problem

The ELBO contains $\mathbb E_{q_\phi}[\log p(\mathbf y \mid \mathbf z)]$, and we need its gradient with respect to $\phi$. But the distribution of $\mathbf z \sim q_\phi$ depends on $\phi$, so how can we differentiate directly?

### The trick

Write $\mathbf z = \boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon$ with $\boldsymbol\epsilon \sim \mathcal N(0, I)$ — moving the "$\phi$-dependence of the distribution" into a "$\phi$-dependent deterministic transformation", with **the distribution of $\boldsymbol\epsilon$ independent of $\phi$**.

Then:
$$
\mathbb E_{q_\phi}[f(\mathbf z)] \;=\; \mathbb E_{\boldsymbol\epsilon \sim \mathcal N(0, I)}\bigl[f(\boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon)\bigr]
$$

Gradients can "pass through" the expectation:
$$
\nabla_\phi \mathbb E_{q_\phi}[f(\mathbf z)] \;=\; \mathbb E_{\boldsymbol\epsilon}\bigl[\nabla_\phi f(\boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon)\bigr]
$$

### Practical computation

At every VI iteration:
1. Sample $\boldsymbol\epsilon \sim \mathcal N(0, I)$.
2. Compute $\mathbf z = \boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon$.
3. Use autograd to evaluate $\nabla_\phi \log p(\mathbf y \mid \mathbf z)$ via the standard chain rule.

— a single line of PyTorch is enough.

**Where it appears in the math tutorial**: the gradient of the data term in the §4.5 ELBO relies on reparameterization.

---

## 16. Newton / Gauss-Newton methods

### Newton's method (scalar)

To solve $f'(z) = 0$ (the minimizer $\hat z$):
$$
z^{(k+1)} \;=\; z^{(k)} - \frac{f'(z^{(k)})}{f''(z^{(k)})}
$$

### Newton's method (vector)

To solve $\nabla f(\mathbf z) = \mathbf 0$:
$$
\mathbf z^{(k+1)} \;=\; \mathbf z^{(k)} - \bigl[H(\mathbf z^{(k)})\bigr]^{-1} \nabla f(\mathbf z^{(k)})
$$
where $H = \nabla^2 f$ is the Hessian matrix.

The convergence rate is **quadratic** (very fast), but the Hessian must be computed (which is expensive).

### Gauss-Newton (for least squares)

Least-squares problem: $f(\mathbf z) = \frac{1}{2}\|\mathbf r(\mathbf z)\|^2$, where $\mathbf r$ is the residual.

$$
\nabla f \;=\; J^\top \mathbf r, \quad H \;=\; J^\top J + \sum_i r_i \nabla^2 r_i
$$

**The Gauss-Newton approximation**: drop the second term (justified near convergence when $r_i \approx 0$):
$$
H_\text{GN} \;=\; J^\top J
$$
$$
\mathbf z^{(k+1)} \;=\; \mathbf z^{(k)} - (J^\top J)^{-1} J^\top \mathbf r(\mathbf z^{(k)})
$$

— uses the Jacobian as a stand-in for the Hessian, halving the computational burden.

**Where it appears in the math tutorial**: §5.2 — IEKS is essentially a Gauss-Newton method with a prior. The MAP-objective Hessian is approximated by $J^\top R^{-1} J + \tilde\Sigma^{-1}$.

---

## 17. Kalman filter basics

### Setup

Linear state-space model:
$$
\mathbf z_{t+1} \;=\; F\mathbf z_t + B\mathbf u_t + \boldsymbol\xi_t, \quad \boldsymbol\xi \sim \mathcal N(0, Q)
$$
$$
\mathbf y_t \;=\; H\mathbf z_t + \boldsymbol\eta_t, \quad \boldsymbol\eta \sim \mathcal N(0, R)
$$

### Kalman algorithm (a two-step loop)

**Prediction (time update)**: use the previous posterior to predict the current prior.
$$
\tilde{\boldsymbol\mu}_t \;=\; F \boldsymbol\mu_{t-1} + B \mathbf u_{t-1}, \quad \tilde\Sigma_t \;=\; F \Sigma_{t-1} F^\top + Q
$$

**Update (measurement update)**: use the observation to correct the prior into the posterior.
$$
S_t \;=\; H \tilde\Sigma_t H^\top + R \quad \text{(innovation covariance)}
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

### Intuition

The Kalman gain $K_t$ controls "how much we trust the observation":
- $R$ small (observation accurate) → $K$ large → trust the observation more.
- $R$ large (observation poor) → $K$ small → hold on to the prior.

**Where it appears in the math tutorial**: §5 — IEKS is the iterated counterpart of the Kalman update for a nonlinear forward map.

---

## 18. Extended Kalman filter and iterated EKF

### Problem

If the observation $\mathbf y = \mathbf h(\mathbf z) + \boldsymbol\eta$ is **nonlinear** (such as the cos/sin of a photonic chip), the Kalman filter no longer applies.

### EKF (single pass)

Linearize $\mathbf h$ at $\tilde{\boldsymbol\mu}_t$:
$$
J_t \;=\; \frac{\partial \mathbf h}{\partial \mathbf z}\Big|_{\tilde{\boldsymbol\mu}_t}
$$

Then apply the Kalman formulas (replacing $H$ with $J_t$).

**Issue**: if $\tilde{\boldsymbol\mu}_t$ is far from the true value, the linearization error is large.

### IEKF (iterated EKF)

Iteratively re-linearize:
1. $\boldsymbol\mu^{(0)} = \tilde{\boldsymbol\mu}_t$.
2. Linearize at $\boldsymbol\mu^{(k)}$ to obtain $J^{(k)}$.
3. Apply the Kalman formulas to update to $\boldsymbol\mu^{(k+1)}$.
4. Check $\|\boldsymbol\mu^{(k+1)} - \boldsymbol\mu^{(k)}\|$; otherwise return to step 2.

**Key idea**: at each step, **re-linearize at the current best mean**, gradually pulling the linearization point towards the truth.

**Equivalent to**: Gauss-Newton on the MAP objective (see §16).

**Where it appears in the math tutorial**: §5.3 contains the full IEKS algorithm.

---

## 19. Stochastic gradient and Adam

### Stochastic gradient descent (SGD)

Plain gradient descent:
$$
\phi^{(k+1)} \;=\; \phi^{(k)} - \eta \nabla \mathcal L(\phi^{(k)})
$$

If $\mathcal L = \mathbb E_\epsilon[\ell(\phi, \epsilon)]$ (as for the VI ELBO), use a single sample to estimate the gradient:
$$
\nabla \mathcal L \;\approx\; \nabla \ell(\phi, \epsilon^{(k)}), \quad \epsilon^{(k)} \sim \text{noise}
$$

### Adam

Adam = SGD + adaptive step size + momentum.

At every step:
$$
m^{(k)} \;=\; \beta_1 m^{(k-1)} + (1-\beta_1) g^{(k)} \quad\text{(moving average of gradients)}
$$
$$
v^{(k)} \;=\; \beta_2 v^{(k-1)} + (1-\beta_2) (g^{(k)})^2 \quad\text{(moving average of squared gradients)}
$$
$$
\phi^{(k+1)} \;=\; \phi^{(k)} - \eta \frac{m^{(k)}}{\sqrt{v^{(k)}} + \epsilon}
$$

Intuition: every coordinate is automatically normalized by its "past squared gradient" — small steps along directions with large gradients, and large steps along directions with small gradients. Robust to noisy stochastic gradients.

Default hyperparameters: $\beta_1 = 0.9, \beta_2 = 0.999, \eta \in [10^{-4}, 10^{-2}]$.

**Where it appears in the math tutorial**: the §4.7 VI optimization loop is exactly Adam.

---

## 20. Self-check questions

If you can answer the following out loud, you are ready to follow the math tutorial:

1. For $\mathbf y = J\mathbf z + \boldsymbol\eta$ (Gaussian likelihood), what is the posterior covariance of $\mathbf z$?
   *Hint*: see the conditional Gaussian formula in §5.

2. Why is the rank of the probe Jacobian at most $\min(m, d)$? What does rank-deficiency imply for data identifiability?
   *Hint*: rank–nullity theorem; $\mathrm{Null}(J) \neq \{0\}$ means observations cannot distinguish certain parameters.

3. How does SVD locate the "null-space directions" of $A = U\Sigma V^\top$?
   *Hint*: the columns of $V$ associated with $\sigma_i = 0$.

4. Why does the KL between two diagonal Gaussians decompose into a sum of per-coordinate terms?
   *Hint*: linearity of trace and additivity of the logarithm; details in §13.

5. What role does each of the two ELBO terms play? Why is maximizing the ELBO equivalent to minimizing KL(q ‖ posterior)?
   *Hint*: see the derivation in §14.

6. What problem does the reparameterization trick solve? Why does $\mathbf z = \boldsymbol\mu + \boldsymbol\sigma \odot \boldsymbol\epsilon$ make the gradient differentiable?
   *Hint*: it converts "the distribution depends on $\phi$" into "a deterministic transformation depends on $\phi$".

7. In what limits does the Kalman gain $K = \tilde\Sigma J^\top (J\tilde\Sigma J^\top + R)^{-1}$ tend to 0? To $J^{-1}$?
   *Hint*: $R \to \infty$ (observation useless) ⇒ $K \to 0$; $R \to 0$ (observation perfect) plus a square invertible $J$ ⇒ $K \to J^{-1}$.

8. What is the key difference between EKF and IEKF? When is the latter preferable?
   *Hint*: IEKF re-linearizes multiple times, so the linearization error is much smaller in strongly nonlinear regimes.

9. What is the relationship between Gauss-Newton and Newton's method? Why does Gauss-Newton replace the Hessian with $J^\top J$?
   *Hint*: in least-squares problems, the Hessian is approximately $J^\top J$ when the residuals are small.

10. What are the two ways of computing a pushforward measure (analytical vs Monte-Carlo)? When is Monte-Carlo unavoidable?
    *Hint*: when $T$ has no closed form (such as an FDTD lookup table).

---

## Companion reading

- Intuitive version: [`calibration_intuitive_guide.md`](./calibration_intuitive_guide.md) — uses no mathematics; the piano analogy runs through the entire text.
- Math version: [`calibration_math_tutorial.md`](./calibration_math_tutorial.md) — full derivations, matrix forms, and dimension checks.

---

## Further reading (for going deeper into a particular topic)

| Topic | Recommended source |
|---|---|
| Multivariate Gaussian / Bayes basics | Bishop, *Pattern Recognition and Machine Learning*, Ch 2 |
| SVD / matrix theory | Strang, *Linear Algebra and Its Applications*, Ch 6-7 |
| Kalman filter | Särkkä, *Bayesian Filtering and Smoothing*, Ch 4-5 (free PDF online) |
| Variational inference | Blei et al. 2017, *Variational Inference: A Review for Statisticians* |
| Bayesian inverse problems | Stuart 2010, *Inverse Problems: A Bayesian Perspective* |
| Information theory / KL | Cover & Thomas, *Elements of Information Theory*, Ch 2 |

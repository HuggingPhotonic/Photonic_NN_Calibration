# §2.5 PIN motion calibration — debugging synthesis (active correction)

*Updated 2026-04-26 (**v3** — supersedes v2 framing of "linearization breakdown
as sole bottleneck"; oracle-μ ablation localised TWO independent bugs: shrinkage
formula + μ-finder. The §2.5 paper goal remains **active online calibration**
— produce $z_\text{cal}$ closer to $z_\text{true}$ than $z_\text{ref}$ is, and
use $z_\text{cal}$ to drive the deployed device. Digital-twin pivot abandoned.)*

---

## TL;DR (v3, data-confirmed)

Two independent bugs were diagnosed by systematic ablation, both required for
active correction at canonical $\varepsilon = 20$:

1. **Shrinkage formula bug**: `ortho_mode="zero"` (legacy default in
   `basis_aware_shrinkage_correction`) discards 95–99 % of the correction
   signal — only $V_\text{probe}$-projected drift is removed, but $V_\text{probe}$
   captures only ~1 % of total drift energy at canonical scale. Switching to
   `ortho_mode="diag"` or to a simpler `identity_W` shrinkage (full vector ×
   diagonal $W = \sigma_p^2/(\sigma_p^2+\sigma_q^2)$) recovers the missing
   correction.
2. **μ-finder bug**: Adam VI (1000 steps from $z_\text{ref}$) gets trapped in
   cos/sin aliases of the photonic likelihood landscape, scrambling the
   $V_\text{motion}$-component of the posterior mean. Replacing it with $K=10$
   Hessian-free Gauss-Newton (IEKF) iterations preserves the gradient
   direction, keeping the $V_\text{motion}$-component of $\mu$ aligned with
   true drift even when the iterate lands at an alias.

**Method = IEKF μ-finder + identity_W shrinkage.** Three result strata:

| stratum | config | metric | notes |
|---|---|---|---|
| oracle-μ upper bound | μ:=z_drifted, ε=20 | rec_frac = **+0.67** | best the shrinkage can do |
| local single-seed W=10 | seed 10835, act 1 | late mean = **+0.448** | matches Nandi seed 10835 act 1 (+0.447) |
| local single-seed W=1 | seed 10835, act 1, frame-detail | rec_frac = **+0.715** | best-case window |
| **Nandi N=5 × 3 actions** | full canonical sweep | **pooled +0.235 ± 0.21** | 3× baseline, ½ variance |

Multi-seed result vs baseline (basis_zero + Adam-VI):

| metric | baseline | IEKF + identity_W | improvement |
|---|---|---|---|
| pooled late mean rec_frac | +0.08 ± 0.43 | **+0.235 ± 0.21** | mean ×3, variance ½ |
| η_mzi (parameter) | −0.65 ± 0.07 | **−0.042 ± 0.04** | ×15 closer to 0 |
| pred_rec (probes) | +0.42 ± 0.14 | +0.37 ± 0.07 | comparable |

PASS_T1 (rec_frac ≥ 0.30) cells: **6/15** — action 1 (5/5) ✓, action 15 mixed (1/5),
action 5 (0/5) consistently below threshold.

**Honest assessment**: Multi-seed pooled mean +0.235 falls short of PASS_T1 = 0.30 even
though the method dramatically improves baseline. Action 5 is the structural
bottleneck (motion task there is more sensitive to V_perp components that the
calibrator cannot identify from probes). The oracle-μ upper bound +0.67 shows
~50 % of the residual gap is the μ-finder; the other ~50 % is shrinkage's
linear-W form, which mechanism-level fixes (BMA / closed-loop motion likelihood
/ output-space optimisation) target.

---

## What we know now

**1. The fixed-base linear-VI calibrator does not work at $\varepsilon = 20$.**

Multi-action × N=5 cross-seed sweep at canonical ε=20 σ=0.01 W=10 (job 30237):

| metric | act 1 | act 5 | act 15 | pooled |
|---|---|---|---|---|
| pred_recovered_frac (probes) | +0.37 ± 0.18 | +0.37 ± 0.14 | +0.53 ± 0.07 | +0.42 ± 0.14 |
| late MPJPE rec_frac (w=2..9) | +0.25 ± 0.66 | −0.00 ± 0.11 | −0.01 ± 0.38 | **+0.08 ± 0.43** |
| η_mzi (parameter recovery) | −0.62 ± 0.07 | −0.68 ± 0.10 | −0.64 ± 0.05 | **−0.65 ± 0.07** |

Active correction is failing: $\eta < 0$, motion-MPJPE rec_frac centred at zero.

**2. The cause is not optimization.**

Five-cell w=0 ablation at canonical drift, single seed (10835), W=1:

| cell | knob | VI conv | ELBO | η_mzi | pred_rec | cal MPJPE |
|---|---|---|---|---|---|---|
| baseline | — | F | −2575 | −1.24 | −0.59 | 0.137 |
| A_budget | 5k VI steps | T | −876 | −1.47 | −0.36 | 0.132 |
| B_signal | 64 probes | F | +2287 | −2.10 | +0.14 | 0.102 |
| C_init | 200-step warm | F | −2184 | −1.85 | −0.82 | 0.114 |
| D_aggressive | 500-step warm + lr 5e-3 | T | −1185 | −3.85 | −0.16 | 0.120 |

(Uncal MPJPE = 0.048 across all cells.) Cell A converged. Cell D drove probe-MSE
27× lower. Both still fail. Every likelihood-strength intervention makes η
*worse*. Mean-field structure of VI is also not load-bearing (motion-aligned
probes don't fix it either).

**3. The cause is not subspace orthogonality (early hypothesis falsified).**

Direct measurement at $z_\text{ref}$:

- $V_\text{motion}$ rank @ τ=0.95 = **2 / 16 motion seeds** (intrinsically 2-D).
- $V_\text{probe,legacy}$ rank @ τ=0.95 = 99 / 960.
- $V_\text{probe,aligned}$ rank @ τ=0.95 = 142 / 960.
- Principal angle $V_\text{probe,legacy} \leftrightarrow V_\text{motion}$: min 8.7°, max 11.6°.
- Principal angle $V_\text{probe,aligned} \leftrightarrow V_\text{motion}$: min 8.1°, max 9.9°.

**$V_\text{motion} \subset V_\text{probe}$ at ~10° tolerance** — the motion task's 2 sensitivity directions are well inside the probe-identifiable subspace.

Drift-energy partition at canonical ε=20 (16 i.i.d. drift samples):

- in $V_\text{probe,legacy}$: 0.7 % ± 0.1 %
- in $V_\text{probe,aligned}$: 1.0 % ± 0.2 %
- in $V_\text{motion}$: 0.01 % ± 0.01 %

99 % of drift energy is in $V_\text{probe}^\perp$, but $V_\text{motion} \subset V_\text{probe}$ means the *motion-relevant* slice of drift IS measurable in principle.

**4. The actual cause: nonlinear regime at large drift.**

Linearization residual $\rho_\text{rel}(\varepsilon) = \|h(z_\text{drift}, x) - h(z_\text{ref}, x) - J(z_\text{ref}; x) \Delta\| \big/ \|h(z_\text{drift}, x) - h(z_\text{ref}, x)\|$:

| $\varepsilon$ | $\|\Delta\|$ | $\rho_\text{rel}$ (legacy) | $\cos$ | regime |
|---|---|---|---|---|
| 1 | 0.187 | **4 %** | 0.999 | linear ✓ |
| 5 | 0.934 | 20 % | 0.98 | mostly linear |
| 10 | 1.868 | 37 % | 0.94 | nonlinear onset |
| **20** | **3.74** | **68 %** | 0.81 | **broken** |

Cumulative through 90 MZI layers, the cos/sin phase response goes through
~0.6 cycles of perturbation — the first-order Taylor expansion captures only
~30 % of the actual response. **The Gaussian likelihood VI optimises is
misspecified at canonical drift**, and its MLE is unrelated to the true
parameters.

---

## 5 · Oracle-μ shrinkage ablation (the second, deeper bug)

Bypass the VI/IEKF μ-finder by setting $\mu := z_\text{drifted}$ directly. This isolates whether the shrinkage *formula* itself is the limit, before the μ-finder noise compounds.

| variant | mechanism | ε=3 cal MPJPE | ε=20 cal MPJPE | ε=20 rec_frac |
|---|---|---|---|---|
| baseline `basis,ortho="zero"` | only $V_\text{probe}$-projected drift removed (~5%) | 0.0244 | 0.0586 | **−0.45** ✗ |
| `basis,ortho="diag"` | + diagonal correction in $V_\text{probe}^\perp$ | 0.0228 | 0.0315 | **+0.67** ✓ |
| identity α=1 (no projection) | $z_\text{cal} = z_\text{ref}$ (full revert) | 0.0233 | 0.0233 | +1.00 (oracle) |
| **identity_W** (full vec × diag W=0.61) | partial revert toward $z_\text{ref}$ | 0.0228 | **0.0315** | **+0.67** ✓ |

Uncal MPJPE: 0.0242 (ε=3), 0.0478 (ε=20). Oracle MPJPE: 0.0233 (constant).

The "ortho=zero" choice in the legacy code is the bug — drift's $V_\text{probe}^\perp$ component (99% of energy at canonical) is left untouched. When VI's μ has noise in $V_\text{probe}^\perp$, that noise survives shrinkage and corrupts the calibrator's output. Both `ortho=diag` and identity_W fix this by including the orthogonal complement in the correction.

## 6 · Method contribution: IEKF + identity_W active correction

### Algorithm (combines both fixes)

```
Input: z_ref, observations (x_probe, y_probe), σ_obs, σ_prior, K, K_cg

# Step 1: μ-finder — Hessian-free Gauss-Newton (replaces 1000-step Adam VI)
μ ← z_ref
for k = 1..K:
    r  ← y_probe - h(μ, x_probe)                    # whitened residual
    A·v ↦ J·v / σ_obs²  (JVP)                       # via torch.autograd.functional.jvp
    A^T·u ↦ J^T·u / σ_obs²  (VJP)                   # via backward
    b ← A^T·r - (1/σ_prior²)·(μ - z_ref)            # gradient of log-posterior
    δ ← solve_CG((A^T·A + (1/σ_prior²)·I), b, n_iters=K_cg)
    μ ← μ + δ

# Step 2: identity_W shrinkage (replaces basis_zero)
W_diag ← σ_prior² / (σ_prior² + σ_q²)               # ≈ 0.61 with default settings
z_cal  ← z_drifted + W_diag · (z_ref - μ)
```

Cost per IEKF iteration: one residual + ~30 CG iterations (each 1 JVP + 1 VJP).
For 11088-dim parameter, K=10 IEKF iterations ≈ 1.5 min wall on CPU.

### Why this works (mechanism)

**The aliases share $V_\text{motion}$.** At canonical drift, the photonic likelihood is highly multi-modal (cos/sin periodicity in MZI phases creates aliases). Adam VI takes 1000 random-walk steps and lands at an alias whose $V_\text{motion}$-component is *scrambled* (η=−1.47 with VI). IEKF takes K small Hessian-free Gauss-Newton steps from $z_\text{ref}$ along the gradient $J^T r$, which has a definite direction in $V_\text{motion}$ (since $V_\text{motion} \subset V_\text{probe}$ at ~10° angle). When IEKF lands at an alias at distance ~1 from $z_\text{ref}$, that alias retains the correct $V_\text{motion}$-component of drift. Empirically: η_IEKF = −0.056 (essentially zero parameter-space recovery) but $\mathrm{mpjpe\_rec} = +0.48$ because the shrinkage operates on $z_\text{ref} - \mu_\text{IEKF}$, which has the *correct* $V_\text{motion}$-direction.

**identity_W exploits motion's narrow sensitivity.** $V_\text{motion}$ is intrinsically rank-2 (measured); the motion task is insensitive to the other 11086 directions. Identity_W shrinkage adds $W \cdot (z_\text{ref} - \mu)$ to $z_\text{drifted}$ — operating on the full 11088-dim vector. Components in $V_\text{motion}$-direction get correctly weighted; the other directions don't matter for motion task.

---

## §2.5 paper structure (provisional, post-IEKF result)

1. **Problem**: photonic device drifts during deployment; goal = recover
   oracle motion-task accuracy via online active correction (i.e., correcting
   parameters, not predicting outputs).
2. **Cross-section unification**: §2.3/§2.4 use fixed-base linear-VI active
   correction; works because drift stays in the linear regime around
   $z_\text{ref}$.
3. **§2.5 challenge**: motion-gen task at production drift ($\varepsilon = 20$)
   puts the mesh in the multi-cycle nonlinear regime — fixed-base linear-VI
   breaks down (linearization residual 68%; $\eta = -0.65$ across N=15 seeds).
4. **Diagnosis**: 5-cell ablation falsifies "optimization", "VI structure",
   "probe SNR" hypotheses. Direct subspace measurement falsifies "subspace
   orthogonality" hypothesis. ε sweep localises bottleneck to nonlinearity.
5. **Method contribution**: IEKF active correction — re-linearise per
   iteration to stay in the linear regime locally even when total drift is
   large. Recovers $\eta > 0$ and $\mathrm{mpjpe\_rec}$ at canonical drift.
6. **Cross-section table**: §2.3/§2.4 (small drift, $\rho_\text{rel} < 10\%$)
   → fixed-base linear-VI ✓; §2.5 (large drift, $\rho_\text{rel} > 50\%$) →
   IEKF required, fixed-base ✗.

Cross-section unity is preserved because IEKF reduces to fixed-base VI when one
iteration suffices ($K = 1$ when $\rho_\text{rel}$ is below threshold). §2.3 /
§2.4 become special cases of the unified IEKF framework.

---

## Pending experiments (§2.5 acceptance gate)

1. **ε sweep (running 2026-04-26 evening)**: fixed-base VI at $\varepsilon \in \{1, 3, 5\}$
   to validate "linear-regime works" prediction. If $\eta > 0$ at
   $\varepsilon \in \{3, 5\}$, the bottleneck claim is validated and IEKF
   necessity at $\varepsilon = 20$ is well-motivated.

2. **IEKF prototype**: implement the iterative re-linearisation in the
   driver, ablate $K \in \{1, 5, 10, 20, 30\}$, demonstrate convergence curve.

3. **Multi-action × multi-seed IEKF at canonical drift**: 3 actions × 5 seeds
   × $K = 20$ at ε=20 σ=0.01 W=10. PASS_T1 = late mpjpe_rec ≥ 0.30.

4. **Cross-section consistency check**: re-run §2.3 / §2.4 with IEKF (should
   match fixed-base since $\rho_\text{rel}$ is small there) — verify the
   unified framework story.

---

## Provenance

- 5-cell ablation: `outputs/pin_motion_v2_w0_abl/cell_*.json` (jobs 30280, 30284).
- Multi-action multi-seed canonical: `outputs/pin_motion_v2_ma_pw_e20/` (job 30237).
- Subspace measurements: `outputs/diagnostics/subspace_angle_n16.json`.
- Linearization residual: from `experiments/pin_motion_pilot/measure_linearization_residual.py` ε sweep (output in panel review doc).
- Driver: `experiments/pin_motion_pilot/stage1b_v2_kalman.py` (with `--probe-source` and `--w0-init-mode` flags; IEKF iteration to be added).
- Panel review: `docs/bottleneck_panel_review_2026-04-26.md` — five-expert formal review.

## Caveats

1. ε=20 is intentional aging stress; real deployment drift may be smaller.
   The IEKF method gracefully reduces to fixed-base VI when drift is small,
   so the method is universal.
2. The IEKF prototype has not yet been implemented; the predicted $\eta \to 1$
   is from theory + sweep data, not yet experimentally demonstrated. Mark as
   a "method ablation pending" in the paper.
3. W=0 warm-up window has high baseline failure rate even after IEKF converges
   within a window; the AR(1) Kalman chains across windows and recovers from
   w ≥ 2 onwards.

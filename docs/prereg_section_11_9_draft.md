# §11.9 (DRAFT — not yet filed) · §2.5 PIN motion: multi-window Kalman trajectory-precision ablation

Filed YYYY-MM-DD (when user approves). **Honest provenance**: §11.8 primary N=5 ladder (`logs/pin_motion_pilot/stage1b_v2_action1_20260424_052227.json`) landed in the pre-committed **reference outcome** (P2 passes ε=5 d=3.33; ε=20 d=41.07; ε=1 null). Tier-1 d_eff recompute across Clements/MRR/PIN (`logs/jacobian_h_spectrum/h_spectrum_three_arch.json`, computed 2026-04-24) showed PIN's $d_{\text{eff}} = 249$ out of $n_{\text{param}} = 11088$ (2.2 %) — i.e., 97.8 % of latent parameter space is prior-dominated at single-window. §11.9 registers an ablation of the obvious next lever: block-tridiag trajectory precision pooling across $W > 1$ drift windows. §11.9 is committed **before** any multi-window run.

§11.9 is a **tier-2 secondary** ablation. It does **not** modify §11.8 primary acceptance (P2 pred_gain at ε∈{1,5,20}, Holm-6). The §2.5 headline narrative (reference outcome) stands independent of §11.9's outcome.

## (a) Hypothesis and mechanism

**H9**: Under natural AR(1) drift $z_{w+1} = \rho z_w + \eta_w$ (drift noise variance $Q$), the **block-tridiag trajectory Fisher**

$$\mathcal{I}_{\text{traj}} = \text{tridiag}\!\left(\Sigma_0^{-1} + J_w^\top R^{-1} J_w,\;\; -\rho Q^{-1}\right)_{w=0}^{W-1}$$

yields a marginal posterior $p(z_W \mid y_{0:W})$ with strictly tighter std than the single-window posterior at $w = W$, provided the task subspace $P_T(z_w)$ rotates across windows (memory 2026-04-21: $\alpha_{\text{cross}}(P_T(z_9), P_T(z_0)) = 0.37$ on Clements at $\varepsilon = 9$, indicating substantial rotation).

**Note on the naive sum.** The naive multi-window formula $\tilde{\mathcal I} = \sum_w J_w^\top R^{-1} J_w$ is only correct for "same $z$, different designs" (e.g., multi-probe OED). Under natural drift it over-counts information because it ignores the AR(1) transition coupling $-\rho Q^{-1}$ in the off-diagonals. §11.9 uses the correct block-tridiag form.

## (b) Metric family (reuses §11.8 with one addition)

| family | metric | §11.8? | §11.9 test |
|---|---|---|---|
| P2 output prediction (primary) | pred_gain evaluated at final window $z_{W-1}$ | yes | paired lift $\Delta$pred_gain$_{W=5}$ − pred_gain$_{W=1}$ at each ε |
| **P5 (new) posterior tightening** | $d_{\text{eff proxy}}(W) := \sum_i (1 - \sigma_{\text{post},i}^2 / \sigma_{\text{prior},i}^2)$ at window $W-1$ | no | paired lift $\Delta d_{\text{eff proxy}} := d_{\text{eff proxy}}(W=5) - d_{\text{eff proxy}}(W=1)$ |

P5 is a mechanism check: a positive lift indicates the posterior std at the final window is tighter under multi-window relay than under single-window VI. Under the AR(1) + mean-field Gaussian approximation used here, $d_{\text{eff proxy}}$ is the analogue of $d_{\text{eff}} = \mathrm{tr}(H(I+H)^{-1})$ computed directly from VI posterior stds — no Jacobian re-assembly required. A null P5 indicates a code bug or a saturated-at-ceiling regime.

**Implementation note (honest disclosure).** §11.9 implements the block-tridiag trajectory Fisher via the **per-window mean-field VI + PHYSICS_RELAY Kalman predict** composition (the ρ²-weighted posterior relay with AR(1) drift variance inflation, `src/priors/modes.py::kalman_ar1_predict`). This is the Extended Kalman Smoother's forward pass under a Gaussian-posterior approximation, and is the same recipe MRR Hybrid IEKF used (memory 2026-04-24 MRR winning recipe). It is **not** the full block-tridiag precision solve; doing that on PIN's 11088-dim latent is infeasible (a single diagonal block is 984 MB). The PHYSICS_RELAY recipe is strictly a lower-variance approximation to the full trajectory precision and is what the paper will claim.

## (c) Factorial design

$W \in \{1, 2, 5\}$ (three arms) × ε ∈ \{5, 20\} (two regimes: skip ε=1 since §11.8 primary already pinned it as null and multi-window Fisher is predicted useless when $P_T$ does not rotate) × seeds \[10835, 10836, 10837, 10838, 10839\] = **30 runs**.

For each window $w = 0, \ldots, W-1$: sample $z_w$ from the AR(1) drift chain (same $\rho_{\text{mzi}} = 0.9917$, $\rho_{\text{nl}} = 0.9048$, $\sigma_{\text{drift}} = 0.05$ per block, scaled by ε as in §11.8). Generate observation $y_w = f(x_{\text{probe},w}, z_w) + \sigma_{\text{obs}} \varepsilon$ using §11.8's simulator (fresh probe seed per window: `probe_seed = seed + 1 + w`). At window 0 the prior is `FABRICATION_SCALE`; at window $w \geq 1$ the prior is produced by the AR(1) Kalman predict applied to the window-$(w-1)$ posterior (`src/priors/modes.py::kalman_ar1_predict`, same `(ρ_mzi, ρ_nl, σ_drift)` as §11.8). VI fit per window: 1000 Adam steps, lr = 5e-3, n_mc = 1, ELBO rel_tol = 1e-4 (same as §11.8). Evaluate P2 pred_gain on the held-out probe batch `test_probe_seed = seed + 9991` at window $W-1$ (final window).

Single-window arm ($W = 1$) reuses §11.8 ladder results verbatim — no re-run, no data revision.

## (d) Statistical analysis

Paired differences across the N=5 seeds, per (metric, ε, $W$-contrast). Two primary contrasts:
- **C1**: $W = 5$ vs $W = 1$ on pred_gain at ε=5.
- **C2**: $W = 5$ vs $W = 1$ on pred_gain at ε=20.

Report mean, SD, 95 % BCa bootstrap CI (5000 replicates), paired t-test (Cohen's d), Wilcoxon signed-rank. Holm-Bonferroni over the 2-member C1/C2 family (§11.9 does NOT join §11.8's Holm-6).

**Pre-committed thresholds (before looking at data).**
- **Pass**: $d_{\text{paired}} \geq 1.0$ and adjusted $p < 0.05$ on either C1 or C2.
- **Inconclusive**: $|d| < 1.0$ on both contrasts — trigger Nandi N=20 extension.
- **Fail**: adjusted $p \geq 0.05$ on both contrasts AND $|d| < 0.5$ — paper reports "block-tridiag pooling does not lift P2 on §2.5 within measured drift regimes". §11.9 outcome recorded either way.

N=5 power note: at §11.8's ε=20 we observed $d = 41$ single-window, so the multi-window lift is likely bounded by the oracle ceiling; C2 may be tiny simply because $W=1$ is already near-ceiling. This is expected and reported regardless. C1 (ε=5) is the informative contrast.

## (e) Pre-committed paper narratives (conditional)

| observed pattern | narrative |
|---|---|
| C1 passes (lift at ε=5) | **Pooling narrative.** Paper reports "block-tridiag Kalman pooling lifts P2 at mid-drift regime; Yan-style single-window calibration leaves headroom at ε where $P_T(z_w)$ partially rotates." Figure: pred_gain(W) for W=1,2,5 at ε=5 |
| C1 null, C2 passes | **Deep-only lift.** Paper discussion framed as "pooling useful only where single-window already saturates; no mid-regime benefit observed" |
| Both C1 & C2 null but P5 positive | **Mechanism-confirmed, operationally-null.** Paper reports the Fisher tightens mathematically but P2 does not, indicating the un-contracted directions are orthogonal to the task subspace. |
| P5 null (mechanism fails) | **Stop-the-line.** Code defect investigation before any §11.9 outcome is published. |

## (f) Non-change

§11.9 does **not** alter: §1-§10; §4 Holm-6 for §2.1/§2.2; §11.1-§11.8; §2.3 w=50; §2.5 §11.8 primary reference outcome. It registers only the C1/C2 family and the P5 mechanism gate.

## (g) Artefact locations

- Prereg commit: this §11.9 entry, committed before any §11.9 run.
- Driver: `experiments/pin_motion_pilot/stage1b_v2_kalman.py` (to be written; reuses v2 per-window simulator; adds block-tridiag assembler + marginalisation).
- Tier-1 foundation: `experiments/figures/compute_h_spectrum_three_arch.py`, `logs/jacobian_h_spectrum/h_spectrum_three_arch.json`.
- N=5 local ladder (primary data): `logs/pin_motion_pilot/stage1b_v2_kalman_<stamp>.json`.
- Nandi N=20 confirmatory (if triggered): `scripts/nandi/stage1b_v2_kalman_array.sbatch`; outputs `outputs/pin_motion_v2_kalman/seed_NNN_eps_EE_W_WW.json`.
- Analysis: `experiments/pin_motion_pilot/analyse_v2_kalman.py`.

## (h) Runtime estimate

Per seed × ε × W: approximately $W \times$ §11.8 single-window wall-clock. §11.8 local: 15 × (eps 1,5,20 × 5 seeds) ≈ 2 h for the 5×3 v2 ladder. §11.9 is 2 regimes × 5 seeds × (1 + 2 + 5 new windows) = 80 simulator runs ≈ **5.5 h local CPU** on the same machine. Above the 8 h local-cores threshold only if extended to N=20; Nandi recommended for the extension.

## Audit

An Amendment-11.9 change log would read: "§2.5 PIN motion registered a secondary block-tridiag trajectory-Fisher pooling ablation (C1: $W=5$ vs $W=1$ at ε=5; C2: at ε=20; P5 mechanism gate); 2-member Holm; does not alter §11.8 primary or any Holm-6. Justified by tier-1 d_eff recompute showing PIN single-window $d_{\text{eff}} = 249/11088 = 2.2$ %, leaving the bulk of parameter space prior-dominated and motivating pooling as the next lever."

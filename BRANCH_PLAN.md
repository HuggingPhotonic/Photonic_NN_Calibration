# Clean Methodology Branch — Implementation Plan

**Branch**: `codex/clean-methodology` (forked from `main`)
**Worktree**: `/Users/fans/code/.claude/worktrees/clean-methodology/Photonic neural network deployment reliability/`
**Reference worktree (read-only, do not modify)**: `/Users/fans/code/.claude/worktrees/results2-latent-pushforward/Photonic neural network deployment reliability/` on branch `codex/prior_experiments-latent-pushforward`

---

## 1 · Purpose

Rebuild the Bayesian calibration method stack on a single pilot architecture (Clements MZI), fixing the methodological fractures identified by three cross-reviews (Bayesian / Architecture / Calibration-noise). Propagate to other architectures only after pilot passes pre-registered success criteria.

Three rewritten claims this branch must be able to defend:

1. **Fabrication uncertainty → differentiable device model → physically interpretable prior** (chain of custody with sensitivity analysis).
2. **Physics-informed prior improves posterior identifiability**, and the improvement is independent of optimizer / iteration budget.
3. **Identifiability improvement translates to calibration stability within a characterized domain (drift scale × SNR)**, with the breakdown boundary reported, not hidden.

Claims **deferred** (not in this branch's scope until pilot succeeds):
- Architecture-agnostic online calibration (requires multi-arch, second phase).
- True streaming / Kalman online inference (independent algorithmic work).
- Risk-sensitive Bayesian control (changes closed-loop, high risk).

---

## 2 · Pilot architecture · Clements MZI

Reasons for Clements first:
- FDTD → LUT → sensitivity chain is most complete.
- Rectangular mesh topology simplifies per-layer sensitivity analysis.
- Has the three downstream tasks available (classification / regression / reconstruction) — gives task-generalization evidence within one architecture.
- Smallest risk of confounding "physics prior fix" with "architecture implementation bugs".

---

## 3 · Assets to reuse vs rebuild

### 3.1 Cherry-pick (copy/import from reference worktree)

| Asset | Source path (reference worktree) | Reason |
|---|---|---|
| Fabrication Monte Carlo samples | `fabricated_prior/theta.py`, `fabricated_prior/n_eff.py` | 20k–30k samples, hard to regenerate |
| n_eff LUT from Lumerical | `fabricated_prior/*.json` (LUT tables) | External simulation product |
| MZI mesh forward (Clements) | `photontorch/` layers + any Clements decomposition helper | Core library dependency |
| Experimental drift traces (if present) | `calibration_outputs/**/drift_*.pt` | Real/high-fidelity data |
| Probe bank construction | `build_probe_bank()` logic from any `online_bayes_*.py` | Algorithmic utility |
| Prior mode definitions | `prior_scale_utils.py` (interface only; re-verify physics chain) | Design contract |

### 3.2 Rebuild from scratch (do NOT copy)

| Old artifact | Why rebuild |
|---|---|
| 29 × `online_bayes_*.py` scripts | Each is an ad-hoc copy; consolidate into one class hierarchy |
| Hardcoded likelihood weights (`supervised_scale`, `response_scale`, `probe_scale`) | Must be derived from proper ELBO, not tuned |
| Fixed `vi_steps = 40` optimization | Replace with ELBO convergence criterion |
| `residual_shrink = 0.12` heuristic scaling | Must be replaced with sensitivity-propagated prior |
| `plot_results2_bc_framing.py` aggregation/plotting | Rewrite from new schema; paired bootstrap on seed index |

---

## 4 · Prioritized fixes (pilot scope)

### Fix 1 · Unified `BayesianCalibrator` abstract base class
**Goal**: one interface that Clements implements now and MRR/PIN will implement later.

Target interface sketch (rebuild, not copy):
```
class BayesianCalibrator(ABC):
    def physics_prior(self, mode: PriorMode) -> Distribution: ...
    def likelihood(self, params, obs) -> Distribution: ...  # proper p(y,I,probe | z)
    def variational_family(self) -> Distribution: ...
    def elbo(self, params, obs) -> Tensor: ...              # E_q[log p(...)] - KL
    def fit_window(self, obs, convergence: ELBOTolerance) -> Posterior: ...
    def posterior_diagnostics(self, post: Posterior) -> Dict: ...  # entropy, Fisher rank, eigvals
```

### Fix 2 · ELBO convergence criterion
Replace `vi_steps = 40` with:
- Relative ELBO tolerance (e.g. ΔELBO / |ELBO| < 1e-4 over window of 20 steps)
- Max-steps safety cap (e.g. 2000)
- Log per-ablation convergence step count; must be reported in results tables.

### Fix 3 · Likelihood weights from proper ELBO
Derive the joint observation model `p(y, I, probe | z, params)` explicitly. Task-specific NLLs are components of the joint likelihood, not ad-hoc weighted auxiliaries. Document the factorization in a module-level docstring.

### Fix 4 · Sensitivity analysis — fabrication geometry → circuit parameters
Compute and report `∂θ/∂(gap, Lc, w, h)` for at least one representative MZI unit cell:
- Method: autograd through the photontorch forward, or finite difference of the LUT.
- Deliverable: a JSON with sensitivity coefficients; compare to published IMEC/AIM PDK values (target ±30%).
- Without this, "physics-informed" is not defensible.

### Fix 5 · Posterior geometry diagnostics
For every run, store:
- Posterior entropy per parameter group
- KL(posterior || prior) per group
- Eigenvalue spectrum of posterior covariance (or its Fisher approximation)
- Posterior-predictive multi-modality check (simple bimodality statistic is enough for diagonal Gaussian VI)

### Fix 6 · Statistical rigor
- Paired bootstrap resamples **seed index**, not independent observations.
- BCa CI (not percentile) for N < 20.
- Normality test (Shapiro-Wilk) on paired differences; fall back to Wilcoxon signed-rank if rejected.
- Holm-Bonferroni across all family-wise comparisons reported in each table.
- Pre-register the main hypothesis and primary window definition before running; commit the registration file to this branch.

---

## 5 · Pre-registered success criteria (commit these before running)

Pilot is declared "good" and ready for propagation iff at least 3 of 5 below are "good" and 0 are "failure".

| Criterion | Good | Acceptable | Failure |
|---|---|---|---|
| dyn RMSE θ Cohen's d (rerun with fixes) | d ∈ [−5, −2], Holm-adjusted p < 0.01 | d ∈ [−7, −1] | \|d\| < 0.5 or \|d\| > 15 |
| Posterior entropy: Full vs No-physics | Full significantly lower, p < 0.05 | direction consistent | no difference |
| β-sweep trajectory | RMSE(β) drops before entropy(β) collapses | concurrent | RMSE flat across β |
| Table 3 / Table 4 internal contradiction | resolved or mechanistically explained | partially reduced | unchanged |
| dθ/dw vs literature | within ±30% | within ±100% | inconsistent sign |

---

## 6 · Escalation

If pilot fails: reconvene three-expert cross-review targeting the specific failure pattern (e.g. if entropy doesn't differentiate, the prior's physical specificity is the issue; if β-sweep fails, the optimizer is still confounded).

Do not propagate to Reck / MRR / PIN until pilot clears.

---

## 7 · Proposed folder layout

```
Photonic neural network deployment reliability/
├── BRANCH_PLAN.md                 (this file)
├── PREREGISTRATION.md             (to write before running: hypotheses, metrics, windows)
├── src/
│   ├── calibrator/
│   │   ├── base.py                (BayesianCalibrator ABC)
│   │   └── clements.py            (pilot implementation)
│   ├── priors/
│   │   ├── fabrication.py         (MC sampling + sensitivity propagation)
│   │   ├── sensitivity.py         (∂θ/∂geom autograd / FD)
│   │   └── modes.py               (PriorMode enum; physics-aware / weak / none)
│   ├── likelihood/
│   │   └── joint.py               (proper p(y,I,probe|z) factorization)
│   ├── inference/
│   │   ├── vi.py                  (ELBO convergence loop)
│   │   └── diagnostics.py         (entropy, KL, eigvals)
│   └── stats/
│       └── paired.py              (seed-index bootstrap, BCa, Holm)
├── experiments/
│   └── clements_pilot/
│       ├── config.yaml
│       └── run.py
├── fabricated_prior/              (reused from reference)
└── outputs/                       (new; not reusing old calibration_outputs)
```

---

## 8 · Next actions

1. Write `PREREGISTRATION.md` documenting primary hypothesis, statistical tests, and window definitions. **Must be committed before any experiment runs.**
2. Stand up `src/calibrator/base.py` + minimal Clements implementation that can forward a probe batch.
3. Port fabrication MC and LUT; build sensitivity module.
4. Wire proper-ELBO likelihood.
5. First dry run on a single seed (no ablation) to confirm pipeline end-to-end.
6. Then the full ablation × seed grid.

---

Maintained in this branch only. The reference worktree stays frozen and is consulted for data and algorithmic hints, never modified from here.

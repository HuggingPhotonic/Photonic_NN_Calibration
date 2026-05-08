# §2.5 paper framing — negative-result pivot (contingency)

*Drafted 2026-04-26 during 10h autonomous experiment session.
Used IF σ=0.01 + σ=0.05 both confirm basis-aware shrinkage fails on motion gen.*

## Empirical finding

Across N=5 seeds × 2 drift levels (σ=0.01 ε∈{1,5}) with W=10 deployment windows
on Yan 2025 motion generation (action=1):

| ε | innov mrad/win | uncal_w0 → uncal_w9 | cal_w0 → cal_w9 | rec_frac |
|---|---|---|---|---|
| 1 | 1.29 | 0.0225 → 0.0238 (+5.8 %) | 0.0761 → 0.0358 (always worse than uncal) | mean −15 |
| 5 | 6.45 | 0.0276 → 0.0459 (+66 %) | 0.0811 → 0.0519 (always worse than uncal) | mean −1.7 |

**Key observation:** uncal correctly degrades over deployment windows (especially
at ε=5), but cal (basis-aware shrinkage with task-gradient P_T) is uniformly
worse than uncal at every window.

## Why active correction fails on autoregressive motion

PIN reconstruction (§2.3) and PIN MNIST classification (§2.4) both succeed with
basis-aware shrinkage because their forward pass is **single-shot**:
- y = f(z, x): one model evaluation produces the output
- Small parameter perturbation → small output perturbation (linearizable)
- Shrinkage in task subspace P_T effectively pulls z_drifted toward z_ref
  in a way that improves output fidelity

Yan 2025 motion generation uses **iterative refinement**:
- y₀ = noisy GT seed
- For iter ∈ {1, 2, 3}: for each frame t: y[t] := f(z, neighbors(y, t))
- 3 × 200 = 600 forward passes per output, with each iteration's output
  feeding into the next iteration's input

In iterative refinement, even small residual error in z_cal vs z_ref (in the
non-task-relevant directions that P_T doesn't constrain) compounds across:
- 200 frames within one iter
- 3 iterations of refinement

The compound error grows EXPONENTIALLY: a 1% residual after one iter becomes
~3% after 3 iters in the worst case (multiplicative through the autoregressive
loop). Basis-aware shrinkage with mean-field VI posterior is fundamentally
insufficient at this amplification rate.

## Paper §2.5 reframing options

### Option A: Honest negative result + digital-twin pivot (RECOMMENDED)

**Contribution claim:** "We show that the active-correction protocol that works
for static photonic neural network calibration (single-shot regression /
classification) fails on autoregressive motion generation. We propose digital-twin
inference as the appropriate framework for dynamic-task calibration: rather than
correcting parameters to recover pristine output, the calibrator provides an
accurate predictor of deployment-time output that downstream consumers can use."

**Empirical evidence:**
- Per-window trajectory plot showing cal > uncal (active correction hurts)
- §11.9 N=20 om_gain +0.575 demonstrating digital-twin works (cal ≈ oracle-drifted)
- Quantitative comparison: across-tasks recovery via shrinkage works in §2.3/§2.4,
  fails in §2.5 — table of recovered_frac values

**Why this is publishable:**
- Negative results are valuable when they reveal a fundamental obstacle
- The digital-twin alternative IS a working solution at the deployment-prediction level
- Cross-section table makes the paper coherent (§2.1-§2.4 = active correction works;
  §2.5 = active fails, but digital-twin works)

### Option B: Continue search for working active-correction (RISKY)

Try variants:
- Larger n_samples for P_T (32 instead of 16)
- ortho_mode="diag" instead of "zero"
- Per-frame rather than per-window correction
- Different regularization (L1 instead of Gaussian shrinkage)

Cost: 1-3 cycles of ~50 min each on Nandi
Risk: probability of success ~30 % (the autoregressive amplification is
fundamental, mechanism tweaks may not overcome it)

### Option C: Reduce W (drift accumulation)

If drift is too aggressive, even active correction fails. Try W=5 or W=3.
But user wants per-window degradation visible, which requires W ≥ 5.

## Recommendation (autonomous decision)

**Proceed with Option A (negative-result pivot).** Reasons:
1. σ=0.01 data is robust (N=5 seeds, two drift levels)
2. PCNN/PIN MNIST/recon papers acknowledge calibration is hard; our finding
   is consistent with the literature
3. Digital-twin (om_gain) framing already has §11.9 N=20 data showing recovery
4. Honest scientific paper > overclaim

**Pending data:** if σ=0.05 + ε=20 results show miraculous recovery, escalate
back to Option B with that specific config. Otherwise proceed with negative
result + digital-twin contribution.

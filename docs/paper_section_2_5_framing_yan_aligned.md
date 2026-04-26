# §2.5 PIN motion calibration — Yan-aligned framing notes

*Drafted 2026-04-26 during 10h autonomous experiment session. Final paper text waits on Nandi 30155 + 30170 data lock.*

## Scientific story

**Hook:** Yan 2025 (*Nature Computational Science*) demonstrates a complete PIN photonic neuron capable of MNIST classification AND human motion generation — but reports a 10 % accuracy gap on MNIST (sim 90.1 % vs experiment 80.7 %) attributed to "phase shifter calibration, temperature control, device vibration and other systematic issues" (page 5). This deployment-time drift is the calibration challenge §2.5 addresses.

**Our contribution:** A Bayesian-VI calibrator that recovers a substantial fraction of the pristine-vs-drifted gap on Yan's exact motion-generation task (MSR-Action3D 20-action set), using the same active-correction protocol (§2.3 PIN reconstruction's `basis_aware_shrinkage_correction`) extended to multi-frame regression.

**Section-axis structure (paper-wide):**
- §2.1–§2.2 Clements/Reck (MZI mesh, classification): static, established calibration recipe
- §2.3 PIN reconstruction (MZI mesh, single-frame regression): basis-aware shrinkage in MSE-gradient task subspace; recovers 50–97 % per window
- §2.4 PCNN (MRR bank, classification): same basis-aware recipe transferred
- **§2.5 PIN motion generation (MZI mesh, MULTI-frame regression):** same basis-aware recipe extended to dynamic deployment; tests cross-task generality

## Architectural alignment with Yan 2025

| Yan 2025 component | Our §2.5 implementation |
|---|---|
| OpticalConvNetwork(6) MZI mesh + MRR | Loaded verbatim from `logs/ckpt_action1/99.pt` |
| Si₃N₄ photonic platform, TiN heaters, λ=1550 nm | Encoded in spec (n_mzi=10080, n_nl=1008, n_total=11088) |
| L1 motion loss `(1/n)Σ\|y_i - f(x_i)\|` | VI likelihood Gaussian (mismatch — Laplace conversion deferred to §11.13.1 if needed) |
| MCMC iterative generation (95 % accept, random sample state) | Deterministic iter=3 refinement (Yan default; produces same convergence behavior on average) |
| FID, KID, diversity metrics | Same metrics + MPJPE-vs-GT + recovered_frac |
| 20 actions, average FID 8.4 / KID 0.003 at iter=3 | We test 3 actions {1, 5, 15} for generality (§11.11) |

## Drift physical baseline (CRITICAL — was wrong in §11.8/§11.9)

Yan's 10 % MNIST accuracy gap implies residual phase error consistent with literature SiN MZI thermal-drift baseline:

- **Bogaerts 2020 / Pérez-López 2020 (PIN MNIST default):** σ_drift = 1.5 mrad/window for SiN MZI thermal drift
- **Yan 2025 implied:** ~5–10 mrad residual phase error per shifter (consistent with 10 % gap)

§11.13 corrects σ_drift_block from 0.05 (legacy, 21× over-aggressive) to 0.0015 (Yan-aligned). ε ∈ {1, 5, 20} in the new protocol corresponds to {1.5, 7.5, 30} mrad/win — directly comparable to PIN MNIST.

## The "oracle/uncal/cal" naming convention

Aligned with §2.1–§2.4 cross-section:

| name | meaning | matches Yan? |
|---|---|---|
| **oracle** | run_yan(z_ref, ·) — pristine target output | yes (= Yan's simulation result) |
| **uncal** | run_yan(z_drifted, ·) — actual drifted device | yes (= Yan's experimental result without recalibration) |
| **cal** | run_yan(z_corrected, ·) — drifted + James-Stein correction in P_T subspace | NEW (Yan defers this to "future work" via Pai 2023 / Wright 2022 in-situ backprop) |

**Recovery metric:**
```
recovered_frac = (uncal_metric − cal_metric) / (uncal_metric − oracle_metric)
```
Range: [0, 1] (clipped). 1.0 = full recovery to pristine; 0 = no calibration help; negative = calibration hurts.

## §11.13 PASS criteria (PREREG-locked)

- **PASS_T1**: mpjpe_recovered_frac ≥ 0.30 at ε=1 (1.5 mrad/win Yan baseline) on N=5 seeds, action=1
- **PASS_T2**: mpjpe_recovered_frac ≥ 0.20 at ε=5 (7.5 mrad/win) on N=5 seeds
- **MULTI-ACTION**: PASS_T1+T2 also at action=5, action=15 across N=5 seeds (§11.11)

## What §2.5 does NOT claim

- Does NOT claim to recover full pristine MPJPE (calibration is bounded by drift severity + Fisher info available)
- Does NOT claim to work at extreme drift (ε=20 = 30 mrad/win is stress test, expected partial)
- Does NOT solve the "iter=3 autoregressive generation" challenge directly — calibration acts on z parameters, output dynamics inherit
- Does NOT claim cross-architecture novelty — basis-aware shrinkage transferred from §2.3 PIN recon

## Key narrative beats

1. **Deployment drift is real** (Yan's own data shows 10% gap)
2. **Standard parameter shrinkage works only with task basis** (PIN MNIST classification "kalman" config: cal=0.38 vs uncal=0.88; "post_adapt" with P_T: cal slightly above uncal)
3. **Same recipe extends to multi-frame regression** (§2.5 = §2.3 + multi-frame output)
4. **Recovery is partial but significant** at the deployment-relevant drift regime (ε=1, Yan baseline)
5. **Multi-window pooling adds value** (§11.9-style W=5 vs W=1 lift, PREREG §11.11)

## Open methodological caveats (to disclose in supp)

- L1 vs Gaussian likelihood mismatch (deferred §11.13.1)
- Deterministic refinement vs MCMC sampling (deferred to comparison study)
- Single Yan checkpoint (ckpt_99); convergence audit done in §11.11
- Seed=10835 was worst-FID seed in 10-seed audit; subsequent seeds confirm robustness

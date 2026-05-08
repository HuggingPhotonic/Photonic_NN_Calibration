# `pcnn_pilot/` — Hybrid PIN photonic-convolutional network (paper §2.3)

The hybrid photonic-convolutional network (PIN) pilot. Implements the K=7 photonic convolutional kernel + GAP + linear-784 head used for the PIN row of the Section 2.3 cross-architecture matrix on MNIST and Fashion-MNIST.

## Paper anchors

| Manuscript artefact | Driver | Outputs |
|---|---|---|
| § 2.3 — PIN classification cells (Fig. 4, MNIST + Fashion) | `run_50w_pool.py` | `outputs/pcnn_pilot_50w_*/seed_<id>.json` |
| § 2.3 — PIN reconstruction cells (Fig. 4) | `run_recon_50w.py` | `outputs/pcnn_recon_50w_*/seed_<id>.json` |
| Recipe development — sign-breaking Δλ sweep | `_dl_sweep.py` | `outputs/pcnn_dl_sweep/seed_<id>.json` |
| Recipe development — IEKF stabilisation | `_iekf_stab.py` | `outputs/pcnn_iekf_stab/seed_<id>.json` |

## Canonical recipe

```bash
# Single-seed smoke (~10 min on workstation GPU)
python -m experiments.pcnn_pilot.run_50w_pool \
    --seed 0 --windows 50 --dataset fashion --device cuda

# 5-seed × 2-dataset Nandi sweep
sbatch scripts/nandi_pcnn_50w.sbatch
```

## Recipe history (for reviewer responses)

The PCNN pilot used three triangulation experiments to localise the late-window collapse bottleneck before adopting the IEKF + sign-break + identity-W shrinkage recipe:

1. **Three-method triangulation** (`_diag_online.py`): Kalman, IEKF, BMA, δ-reparam — all yielded the same posterior mean at $z_{\rm ref}$, ruling out an algorithmic bottleneck.
2. **Covariance-floor falsification** (`_cov_floor.py`): The `post.std ≥ σ_step` floor was active <11% of dimensions; the late-window collapse was not posterior-regularisation-bound.
3. **Sign-break Δλ sweep** (`_dl_sweep.py`): Δλ = 1.0 nm (≈45% HWHM) won by +5.1 pp mean / +14 pp at late windows over Δλ = 0.5 nm.

These intermediate scripts are kept here (not legacied) because they support the paper's Discussion claims about *why* the recipe works rather than *how* to run it.

## Layout

```
pcnn_pilot/
├── run_50w_pool.py             Canonical driver (50w × 5seeds × 2datasets)
├── run_recon_50w.py            Reconstruction variant
├── _diag_online.py             Three-method triangulation
├── _dl_sweep.py                Sign-break Δλ sweep
├── _iekf_stab.py               IEKF stabilisation ablation
├── _opt_compare.py             Optimiser-budget comparison
├── _plot_*.py                  Local PNG renderers (one per ablation)
└── _step_compare.py            Optimiser-step distribution audit
```

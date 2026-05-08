# `pin_pilot/` — PIN classification + reconstruction (paper §2.3)

Static-drift evaluation of the hybrid PIN architecture on classification and reconstruction. This pilot provides the four PIN cells of the Section 2.3 cross-architecture matrix; sequential-drift PIN motion-generation lives in the sibling `pin_motion_pilot/`.

## Paper anchors

| Manuscript artefact | Driver | Outputs |
|---|---|---|
| § 2.3 — PIN classification cells (MNIST + Fashion) | `smoke_10w_cal.py`, `nandi/run_pin_fashion.sh` | `outputs/pin_pilot_classification_*/seed_<id>.json` |
| § 2.3 — PIN reconstruction cells (4×4 / 24×24) | `smoke_10w_recon.py`, `nandi/run_pin_recon.sh` | `outputs/pin_pilot_recon_*/seed_<id>.json` |
| Diagnostic — composite-rank ablation (why PriorMode = fab ≈ weak on PIN) | `diag_composite_rank.py` | `outputs/pin_diag/composite_rank.json` |
| Diagnostic — multi-snapshot rank ceiling check | `smoke_multi_snapshot.py` | `outputs/pin_diag/multi_snapshot.json` |

## Canonical recipe

```bash
# Single-seed local smoke
python -m experiments.pin_pilot.smoke_10w_cal --seed 0 --windows 10 --device cuda

# 5-seed × 4-cell Nandi matrix
bash experiments/pin_pilot/nandi/run_pin_fashion.sh
bash experiments/pin_pilot/nandi/run_pin_recon.sh
```

## Why is the PIN section's FAB = MM ordering inverted from MZI's FAB > MM?

PIN's photonic blocks share a single fabricated-tolerance budget across both ring and interferometric primitives, so the FAB prior is structurally isotropic — there is no $\sigma_\theta \ll \sigma_\varphi$ contrast for the rank-anisotropy mechanism (paper §2.2) to exploit. The `diag_composite_rank.py` script measures the gradient-covariance rank that confirms this, and its output is what the paper Discussion refers to when it predicts which architectures benefit from the FAB prior. Keep this script alongside the canonical drivers — it is load-bearing for reviewer responses.

## Layout

```
pin_pilot/
├── smoke_10w_cal.py            Single-seed classification driver
├── smoke_10w_recon.py          Single-seed reconstruction driver
├── smoke_multi_snapshot.py     Rank-ceiling diagnostic (multi-snapshot probe)
├── diag_composite_rank.py      Why FAB ≈ MM on PIN (diagnostic)
├── nandi/                      Cluster-side launchers + analysers
└── artifacts/                  Pretrained PIN classifier / reconstructor checkpoints
```

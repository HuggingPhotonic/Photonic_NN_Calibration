# `tait_baseline/` — Open-loop reference (paper §2.1)

The Tait-style open-loop output-correction reference used to establish the deployment-gap magnitude in Section 2.1 (Fig. 1) and to provide the uncalibrated-baseline curves overlaid on every Section 2.3 panel. The reference is open-loop in the strict sense: it applies a one-shot output transformation calibrated at $z_{\rm ref}$, with no per-window re-calibration and no inference over $z$.

## Paper anchors

| Manuscript artefact | Driver | Outputs |
|---|---|---|
| § 2.1 — Fig. 1 MRR row "uncalibrated" trajectory (the curve the FAB framework lifts away from) | `tait_mrr_mnist.py`, `tait_mrr_recon.py` | `outputs/tait_mrr_*/run_*.json` |
| Per-figure smoke render | `calibrate_1seed.py`, `calibrate_recon_1seed.py` | `outputs/tait_smoke_*/run_*.json` |
| Sigma-unit conversion utility (rad ↔ nm; used to align Tait's reported drift rates to ours) | `sigma_units.py` | (utility module, no JSON output) |

## Canonical recipe

```bash
# Single-seed MRR classification reference
python -m experiments.tait_baseline.calibrate_1seed --seed 0 --windows 50

# MNIST reconstruction reference
python -m experiments.tait_baseline.tait_mrr_recon --seed 0 --windows 50
```

## Why is this kept as a separate pilot rather than folded into `mrr_pilot/`?

Two reasons. First, the open-loop semantics of the Tait reference are structurally different from the closed-loop Bayesian framework — folding them into `mrr_pilot/` would require carrying two run-loop variants in the same driver. Second, several reviewer-response comparisons cite the Tait baseline directly (the §2.1 deployment-gap claim depends on showing that an open-loop reference does *not* close the gap, while the FAB closed-loop framework does). Keeping the pilot at a sibling path makes that comparison auditable.

## Layout

```
tait_baseline/
├── calibrate_1seed.py          Open-loop classification reference (single seed)
├── calibrate_recon_1seed.py    Open-loop reconstruction reference
├── tait_mrr_mnist.py           MRR-bank MNIST classification reference
├── tait_mrr_recon.py           MRR-bank reconstruction reference
├── sigma_units.py              rad ↔ nm sigma conversion helper
└── ckpt/                       Pretrained references for the open-loop reference
```

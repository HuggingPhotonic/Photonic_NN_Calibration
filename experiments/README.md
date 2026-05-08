# `experiments/` — Per-pilot drivers

Each sub-folder is one architecture × task pilot. Drivers compose the reusable library under `src/` into a complete experiment with seed sweep, drift kernel and figure / table generation.

## Pilot map

| Sub-folder | Manuscript section | What it runs | Cluster recipe |
|---|---|---|---|
| `clements_pilot/` | § 2.4 (identifiability) | 51-seed × 12-window calibration on the 8-mode Clements MZI mesh under FAB / MM / NO priors × frozen / posterior-relay / physics-relay transitions × hi/lo-SNR | `scripts/nandi_clements_51seed.sbatch` |
| `mrr_pilot/` | § 2.3 (cross-architecture) | 24-MRR signed-hybrid bank classification (MNIST + Fashion) and reconstruction; the W=50 ablation that produced Extended Data Table on MRR | `scripts/nandi_mrr_w50.sbatch` |
| `pcnn_pilot/` | § 2.3 + § 2.5 transition | Hybrid PIN photonic-convolutional network classification on MNIST / Fashion-MNIST; $K_\mathrm{GN}$ sweep | `scripts/nandi_pcnn_50w.sbatch` |
| `pin_motion_pilot/` | § 2.5 (sequential drift) | W=50 motion-generation calibration on three MSR-Action3D archetypes × 5 seeds; the headline N=15 + N=10 extension | `scripts/nandi_pin_motion_w50.sbatch` |
| `pin_pilot/` | § 2.3 (cross-architecture) | Hybrid PIN classification + reconstruction at the static-drift regime | `scripts/nandi_pin_fashion.sbatch` |
| `baselines/` | § 2.3 (software baseline) | Output-residual ridge regression and 2-layer residual MLP corrector at K ∈ {5, 10, 20, 46} | `scripts/nandi_baseline_K_sweep.sbatch` |
| `tait_baseline/` | § 2.3 (open-loop reference) | Tait-style open-loop output correction (no state inference) | `scripts/run_tait.py` |
| `task_recovery_pilot/` | § 2.3 (recovery-ratio audit) | End-to-end recovery-ratio aggregation across the 16-cell architecture × dataset matrix | `scripts/run_task_recovery_audit.py` |

## Shape of a single pilot

```
pilot_name/
├── README.md               One-paragraph purpose + canonical recipe
├── run_*.py                Top-level entry points (one per experimental design)
├── _plot_*.py              Figure-generation scripts (read OUTPUT/, write z_paper_writing/figures/)
├── prereg.md               Pre-registered hypotheses (mirrors PREREGISTRATION.md entries)
└── outputs/                Per-seed run outputs (gitignored; archived to archive/experiment_bundles/)
```

## Reproducing a single pilot

The canonical recipe for each pilot is captured in its `README.md`; the cluster-side launcher is the `sbatch` template referenced above. For local single-seed reproducibility, every `run_*.py` accepts `--seed`, `--windows`, `--device {cpu,cuda}` and writes its outputs under `outputs/<pilot>/<seed>/`.

## Adding a new pilot

1. Mirror the directory pattern above.
2. Re-use `src/calibrator/` rather than re-implementing the closed-loop driver.
3. Add the canonical recipe and pre-registered hypotheses to `BRANCH_PLAN.md` and `PREREGISTRATION.md` *before* the run.
4. Output JSONs must conform to the schema documented in `src/stats/output_schema.py`.

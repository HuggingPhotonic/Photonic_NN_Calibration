# TODO — standardize §2.4 stress-test seed counts to n=12 (DEFERRED)

**Decided 2026-05-26 (Option 1).** Blocked: Nandi is in maintenance — defer submission
until it is back, or run locally (see cost note). Re-run the two §2.4 conditions that
are still at n=8 so the whole section matches the n=12 used by §2.3 cross-arch,
the probe-pool sweep, AR(1), and the Reck sweep.

## What is inconsistent now
| §2.4 condition | data dir | seeds |
|---|---|---|
| Drift-severity sweep (Fig 6a) | `outputs/clem_sigma_sweep_remote` | **8** ← fix |
| N=25 mesh (Fig 6e / Fig S7) | `outputs/clem_n25_fashion_s23_remote` | **8** ← fix |
| Probe-pool sweep (Fig 6b) | `outputs/clem_probe_sweep_fashion_remote` | 12 ✓ |
| AR(1) (Fig 6d) | `outputs/clem_drift_kernel_ar1_remote` | 12 ✓ |
| Reck probe-pool (ED Table S15) | `outputs/reck_probe_sweep_fashion_remote` | 12 ✓ |
| §2.3 cross-arch (headline) | (cross_arch_pairwise) | 12 ✓ |

## Cells to run (add seeds 8,9,10,11 to existing seed_000–007)
- **Drift-severity:** σ ∈ {0.005, 0.010, 0.020, 0.040, 0.080} × priors {fab, weak, noprior},
  Clements 16-mode Fashion-MNIST classifier, P=500, W=50. → 4 seeds × 5 σ × 3 priors = **60 cells**.
- **N=25:** σ=0.020 × priors {fab, weak, noprior}, Clements 25-mode (DCT-2D) Fashion-MNIST,
  P=500, W=50. → 4 seeds × 3 priors = **12 cells**.
- Driver: `experiments/task_recovery_pilot/run.py`. Exact config per cell is in each existing
  dir's `run_provenance.json` (copy it; bump seed range to 8–11).

## After the run
1. Re-run analyses: `analyse_drift_scan.py`, `analyse_clem_n25_fab_weak.py`.
2. Update n=8 → n=12 numbers everywhere (currently coupled):
   - main text §2.4: drift-severity peak (+27.2±7.6, p=2.2e-4) and N=25 (+28.2±5.2, +30.7±2.8).
   - Extended Data Table S12 (all rows), Table S13, Table S8 (interpolation re-derives from S12).
   - Fig 6 panels a & e (re-render `section23_stability_composite.py`), Fig S7 (`ed_fig_s7_n25_fab_weak/render.py`).
3. **Reconciliation sub-task (the real reason this matters):** §2.4's σ=0.020 drift-severity
   point is nominally the §2.3 baseline, but the two are *separate runs*:
   - §2.3 Clements-Fashion-cls (n=12): FAB 0.672 / MM **0.357** → FAB−MM **+31.5 pp**
   - §2.4 σ=0.020 (n=8): FAB 0.673 / MM **0.401** → FAB−MM **+27.2 pp**
   FAB & WEAK match; MM differs by 0.044 (high-variance arm). After standardizing to the
   **same 12 seeds**, confirm the two sections report the same FAB−MM gap. If the configs
   genuinely differ (probe RNG, etc.), document why rather than leaving two numbers for one condition.

## Local-run cost note
72 cells total. The 16-mode drift-severity cells are light; the **N=25 (25-mode, 600-dim) cells
are heavy** (historically hours per seed). Estimate per-cell wall-clock with a 1-cell smoke
before committing locally — if total > ~8 h, wait for Nandi (see `~/.claude/skills/aston-nandi-remote`).

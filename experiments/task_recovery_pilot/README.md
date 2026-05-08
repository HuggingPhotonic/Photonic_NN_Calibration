# `task_recovery_pilot/` — End-to-end recovery audit (paper §2.3, §2.4)

Cross-pilot aggregator that produces the 16-cell architecture × dataset × task-type recovery-ratio matrix reported in Section 2.3, the Section 2.4 stability stress-tests (drift sweep, probe-pool sweep, N-scaling), and the late-window recovery analyses. This pilot does not run new calibrations; it consumes the per-seed JSONs produced by the architecture-specific pilots (`clements_pilot/`, `mrr_pilot/`, `pcnn_pilot/`, `pin_pilot/`) and produces the headline aggregate numbers and figures.

## Paper anchors

| Manuscript artefact | Driver | Outputs |
|---|---|---|
| § 2.3 — 16-cell recovery-ratio table (Table 1) | `analyse_bank_comparison.py` | `outputs/task_recovery/cross_arch_table.csv` |
| § 2.4 — Drift-severity sweep table | `analyse_drift_scan.py` | `outputs/task_recovery/sigma_regime.json` |
| § 2.4 — N-scaling table (8 / 16 / 25 mode) + Extended Data Fig. on 25-mode | `analyse_clem_n25_fab_weak.py` | `outputs/task_recovery/clem_n25_fab_weak.json` |
| § 2.4 — Probe-pool sweep on Reck (the Reck-mesh stability check) | `analyse_30w_multiseed.py` | `outputs/task_recovery/reck_probe_sweep.json` |
| § 2.4 — Published-drift-rate projection (Extended Data Table) | `analyse_published_drift.py` | `outputs/task_recovery/published_drift_projection.json` |

## Canonical recipe

```bash
# Re-aggregate the 16-cell recovery table from the per-pilot JSONs:
python -m experiments.task_recovery_pilot.analyse_bank_comparison \
    --inputs outputs/clements_pilot_section23 outputs/mrr_recon_* \
             outputs/pcnn_pilot_50w_* outputs/pin_pilot_classification_* \
    --output outputs/task_recovery/cross_arch_table.csv

# Re-render the drift-severity sweep:
python -m experiments.task_recovery_pilot.analyse_drift_scan \
    --input outputs/clements_drift_sweep --output outputs/task_recovery/
```

## Required remote data

Two of the analyses in this pilot read from `_remote_data/`:

| Driver | Required `_remote_data/` subdir | Size |
|---|---|---:|
| `analyse_reck_probe_sweep_fashion.py` | `_remote_data/reck_s23sidecar_fashion/` | 590 MB |
| `analyse_clem_n25_fab_weak.py` | `_remote_data/clem_n25_fashion_s23/` | 146 MB |

```bash
bash scripts/fetch_remote_data.sh reck_s23sidecar_fashion
bash scripts/fetch_remote_data.sh clem_n25_fashion_s23
```

The other analyses in this pilot (`analyse_bank_comparison.py`, `analyse_30w_multiseed.py`, etc.) read from local `outputs/` produced by the architecture-specific pilots, so do not require the remote cache.

## Why is this a separate pilot rather than a script under `scripts/`?

Three reasons. First, it owns the recovery-ratio definition (`r = (cal − drifted) / (oracle − drifted)`) and the bootstrap CI implementation, both of which are tested under `tests/test_task_recovery.py`. Second, it owns the cross-pilot input schema (`_kalman_clements_adapter.py` is the bridge that converts older Kalman-output JSON to the unified per-seed schema in `src/stats/output_schema.py`). Third, the YAML configs in this folder pin the specific subsets of the 16-cell matrix used by each Extended Data table; without them the aggregation is non-deterministic.

## Layout

```
task_recovery_pilot/
├── analyse_bank_comparison.py        16-cell cross-architecture aggregator
├── analyse_drift_scan.py             §2.4 drift-severity sweep
├── analyse_clem_n25_fab_weak.py      §2.4 N-scaling (25-mode addition)
├── analyse_30w_multiseed.py          Reck probe-pool sweep
├── analyse_published_drift.py        Extended Data drift-rate projection
├── _kalman_clements_adapter.py       Schema bridge for legacy outputs
├── legacy/                           Scripts moved out of the active tree (see below)
└── _smoke_*.yaml, recovery_*.yaml    Per-table input-subset configs (58 total)
```

## Legacy moves

| Script | Reason | Date moved |
|---|---|---|
| `legacy/eval_delta_reparam.py` | Imports `ClementsMNISTClassifier` (removed); zero external references | 2026-05-03 |
| `legacy/eval_kalman.py` | Imports `ClementsMNISTClassifier` (removed); zero external references | 2026-05-03 |
| `legacy/eval_layerwise.py` | Imports `ClementsMNISTClassifier` (removed); zero external references | 2026-05-03 |

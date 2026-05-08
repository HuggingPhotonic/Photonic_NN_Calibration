# Remote-data manifest

Several figure-generation and analysis scripts read from `_remote_data/`, a
local cache of multi-seed sweeps that were run on the Aston Nandi GPU
cluster. The cache is **not** version-controlled (it is 1.2 GB and changes
every time a sweep finishes); instead, this document is the authoritative
manifest of what should be inside it, where each piece comes from, and which
script consumes it.

## Quick rules

- `_remote_data/` is a *live cache*. It is rebuilt on demand from the cluster
  by `scripts/fetch_remote_data.sh` and is excluded from version control by
  `.gitignore`.
- `archive/experiment_bundles/*.tar.gz` are *immutable snapshots* of the same
  cluster outputs, kept locally for traceability and mirrored to Zenodo at
  manuscript acceptance. The two are complementary: the cache is for working
  on figures, the bundles are for reproducibility audits.
- If a script fails with `FileNotFoundError: _remote_data/<X>`, run
  `bash scripts/fetch_remote_data.sh <X>` to rebuild that subdirectory.

## Manifest

| Subdirectory | Size | Source on Nandi | Consuming scripts | Manuscript anchor |
|---|---:|---|---|---|
| `clem_sigma_sweep/` | 152 MB | `~/online_calibration/outputs/clem_sigma_sweep/` (Fashion-MNIST) | `experiments/baselines/figure_fab_vs_residual_K_sweep.py`, `docs/fig1_overview/scripts/extract_hero_trajectory.py` | Fig. 5 (FAB-vs-residual K-sweep) and Fig. 1 hero trajectory |
| `clem_sigma_sweep_mnist/` | 150 MB | `~/online_calibration/outputs/clem_sigma_sweep_mnist/` | `experiments/baselines/figure_fab_vs_residual_K_sweep.py` | Fig. 5 (Clements MNIST cell) |
| `reck_s23sidecar_fashion/` | 590 MB | `~/online_calibration/outputs/reck_s23sidecar_fashion/` | `experiments/baselines/figure_fab_vs_residual_K_sweep.py`, `experiments/task_recovery_pilot/analyse_reck_probe_sweep_fashion.py` | Fig. 5 (Reck cell), § 2.4 Reck probe-pool sweep |
| `clem_n25_fashion_s23/` | 146 MB | `~/online_calibration/outputs/clem_n25_fashion_s23/` | `experiments/task_recovery_pilot/analyse_clem_n25_fab_weak.py` | § 2.4 N=25 N-scaling addition (Extended Data Fig.) |
| `pin_motion_v2_section25_W50/` | 1.6 MB | `~/PIN_code/pose_generate/outputs/section25_W50/` | `experiments/figures/section25_eps_scan.py` (and the missing Fig. 7 generator) | Fig. 7 motion-recovery W=50 trajectory |
| `pin_motion_v2_eps_scan/` | 900 KB | `~/PIN_code/pose_generate/outputs/eps_scan/` | `experiments/figures/section25_eps_scan.py` | § 2.5 ε-robustness (Extended Data Fig.) |
| `pin_motion_v2_K_sweep/` | 900 KB | `~/PIN_code/pose_generate/outputs/K_sweep/` | (Fig. 7 K_GN-sweep panel; generator not yet in repo) | § 2.5 K_GN ablation |
| `clem_fashion_bayes_vs_map/` | 20 MB | `~/online_calibration/outputs/bayes_vs_map/` | (consumed by `experiments/figures/_paper_style.py` annotation overlay) | § 2.3 Bayesian-vs-MAP paragraph |
| `data_fashion/`, `data_mnist/` | 145 MB | (Hugging Face / Zalando mirrors) | All pretrain scripts | Pretrained classifier and reconstructor checkpoints |
| `ckpt_4*/`, `ckpt_24*/` | < 200 KB | `~/online_calibration/checkpoints/` | Architecture-specific calibrators | All §2.3 cells |

Total cache size: **~1.2 GB**.

## Why is this not committed?

Three reasons:

1. **Size.** Even compressed, the four large subdirectories total ~1 GB —
   100x larger than the rest of the repo and over GitHub's 50 MB-per-blob soft
   cap.
2. **Mutability.** Sweeps are re-run periodically (e.g. when the recipe
   changes) and the cache is overwritten. Committing it would create a
   merge-conflict-prone history of binary blobs.
3. **Reproducibility separation of concerns.** The cache is a *working
   artefact*; the *reproducibility artefact* is the matched
   `archive/experiment_bundles/<bundle>.tar.gz` snapshot, which IS
   immutable, IS sized appropriately for archiving, and IS mirrored to
   Zenodo at acceptance.

If you want to reproduce a published number from a clean checkout, the
canonical path is:

```bash
# 1. Restore the bundle that produced the published number
mkdir -p outputs/restored
tar -xzf archive/experiment_bundles/<relevant_bundle>.tar.gz -C outputs/restored

# 2. Point the figure script at the restored path (one-time edit at the
#    REPO/_remote_data line) or symlink:
ln -s "$(pwd)/outputs/restored/<bundle_name>" _remote_data/<expected_subdir>

# 3. Run the figure / analysis script normally
PYTHONPATH=. python experiments/baselines/figure_fab_vs_residual_K_sweep.py
```

## What if the cache is partial?

Each consuming script raises `FileNotFoundError` with the exact missing
sub-path. The manifest above maps that sub-path back to its Nandi source.
The fetch helper supports per-subdirectory rsync:

```bash
bash scripts/fetch_remote_data.sh reck_s23sidecar_fashion    # 590 MB
bash scripts/fetch_remote_data.sh clem_sigma_sweep           # 152 MB
bash scripts/fetch_remote_data.sh                            # all subdirs
```

## Updating this manifest

When a new sweep is launched on Nandi:

1. Add the destination subdirectory to the manifest table above.
2. Add the matching rsync rule to `scripts/fetch_remote_data.sh`.
3. After the sweep completes, tar the outputs and add a row to
   `archive/README.md` so the snapshot is auditable.
4. Update the consuming script's pilot README to reference the new subdirectory.

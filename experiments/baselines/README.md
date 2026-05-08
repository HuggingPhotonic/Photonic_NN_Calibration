# `baselines/` — Software-only output correctors (paper §2.3)

The two architecture-agnostic, software-only baselines that the FAB Bayesian framework is benchmarked against in the data-scarce regime. Both correctors operate on the network's 10-dimensional logit output (no state inference, no posterior, no closed-loop control over $z$).

## Paper anchors

| Manuscript artefact | Driver | Outputs |
|---|---|---|
| § 2.3 — Fig. 5 (FAB-vs-software-baselines K-sweep on Clements / Reck / Clements-MNIST) | `figure_fab_vs_residual_K_sweep.py` | `z_paper_writing/figures/fab_vs_residual_K_sweep.{pdf,png}` |
| Output-residual ridge corrector $\hat y_{\rm cal} = A\hat y_{\rm drifted} + b$ | `output_residual_baseline.py` | `outputs/baseline_ridge_K_sweep/seed_<id>.json` |
| Residual MLP corrector with 2 hidden layers of width 8 | `nn_corrector_baseline.py` | `outputs/baseline_mlp_K_sweep/seed_<id>.json` |

## Canonical recipe

```bash
# Both baselines, full K ∈ {5, 10, 20, 46} sweep on the canonical 16-mode
# Clements Fashion-MNIST cell, 8 paired drift seeds:
python -m experiments.baselines.output_residual_baseline \
    --K 5 10 20 46 --seeds 0 1 2 3 4 5 6 7 \
    --architecture clements --dataset fashion

python -m experiments.baselines.nn_corrector_baseline \
    --K 5 10 20 46 --seeds 0 1 2 3 4 5 6 7 \
    --architecture clements --dataset fashion --hidden 8 --layers 2

# Render the published figure from the resulting JSONs:
python -m experiments.baselines.figure_fab_vs_residual_K_sweep
```

## Required remote data

The Fig. 5 renderer reads from three subdirectories of `_remote_data/`:

| Subdirectory | Size | Purpose |
|---|---:|---|
| `_remote_data/clem_sigma_sweep/` | 152 MB | Clements Fashion-MNIST cell |
| `_remote_data/clem_sigma_sweep_mnist/` | 150 MB | Clements MNIST cell |
| `_remote_data/reck_s23sidecar_fashion/` | 590 MB | Reck Fashion-MNIST cell |

If any are missing the script raises `FileNotFoundError`. Populate the cache from Nandi:

```bash
bash scripts/fetch_remote_data.sh clem_sigma_sweep
bash scripts/fetch_remote_data.sh clem_sigma_sweep_mnist
bash scripts/fetch_remote_data.sh reck_s23sidecar_fashion
```

See `docs/REMOTE_DATA.md` for the full manifest and the snapshot-restore alternative for users without Nandi access.

## Why no YAML configs?

These two scripts have ≤10 hyperparameters each (architecture, dataset, K, seed-list, MLP width / depth). A YAML scaffold would be more lines than the configs themselves. CLI flags + the script's own defaults are the canonical interface; experiments are reproducible from the `argparse` defaults plus the listed CLI flags.

## Layout

```
baselines/
├── output_residual_baseline.py     Ridge corrector (closed-form per window)
├── nn_corrector_baseline.py        Residual MLP corrector (Adam per window)
└── figure_fab_vs_residual_K_sweep.py  Fig. 5 renderer
```

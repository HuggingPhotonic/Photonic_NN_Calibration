# ed_fig_s10_fab_vs_residual

**Paper label**: `\ref{fig:fab_vs_residual}` (SUPP)

## Output figure(s)
- `output/fab_vs_residual_K_sweep.pdf` — used as `figures/fab_vs_residual_K_sweep.pdf` in the .tex

## Generator
- `render.py` (copy of `experiments/baselines/figure_fab_vs_residual_K_sweep.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/baselines/figure_fab_vs_residual_K_sweep.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/ed_fig_s10_fab_vs_residual
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/clem_sigma_sweep` ← `_remote_data/clem_sigma_sweep`

## Notes

Bayesian (FAB) vs software-only correctors (output-residual ridge, MLP corrector) at varying probe budget K. FAB dominates both software baselines at K≤20 on Clems Fashion / Reck Fashion / Clems MNIST. Source: the clem_sigma_sweep bundle that holds FAB JSONs, output-residual baseline JSONs, and MLP-corrector JSONs at multiple K levels.

## Build log

- output: copied fab_vs_residual_K_sweep.pdf
- script: copied experiments/baselines/figure_fab_vs_residual_K_sweep.py
- symlinked dir → ed_fig_s10_fab_vs_residual/source_data/clem_sigma_sweep → _remote_data/clem_sigma_sweep

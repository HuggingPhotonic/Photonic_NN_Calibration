# fig6_stability

**Paper label**: `\ref{fig:stability}` (MAIN)

## Output figure(s)
- `output/section23_stability.png` — used as `figures/section23_stability.png` in the .tex

## Generator
- `render.py` (copy of `experiments/figures/section23_stability_composite.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/figures/section23_stability_composite.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/fig6_stability
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/clem_sigma_sweep_remote` ← `outputs/clem_sigma_sweep_remote`
- 📁 symlink `source_data/clem_probe_sweep_fashion_remote` ← `outputs/clem_probe_sweep_fashion_remote`

## Notes

Section 2.4 robustness composite: (a) drift-severity sweep across σ_θ, (b) probe-pool sweep, (c) drift trajectory vs published silicon-photonic refs. Source data is 2 large Nandi sweeps (`clem_sigma_sweep` and `clem_probe_sweep_fashion`). These are independent experiments — NOT touched by Phase 1-5 alignment work.

## Build log

- output: copied section23_stability.png
- script: copied experiments/figures/section23_stability_composite.py
- symlinked dir → fig6_stability/source_data/clem_sigma_sweep_remote → outputs/clem_sigma_sweep_remote
- symlinked dir → fig6_stability/source_data/clem_probe_sweep_fashion_remote → outputs/clem_probe_sweep_fashion_remote

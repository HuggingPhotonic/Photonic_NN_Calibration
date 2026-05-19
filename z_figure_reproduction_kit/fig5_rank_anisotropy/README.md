# fig5_rank_anisotropy

**Paper label**: `\ref{fig:rank_aniso}` (MAIN)

## Output figure(s)
- `output/section23_rank_vs_fabweak_correlation.png` — used as `figures/section23_rank_vs_fabweak_correlation.png` in the .tex

## Generator
- `render.py` (copy of `experiments/figures/section23_rank_vs_fabweak.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/figures/section23_rank_vs_fabweak.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/fig5_rank_anisotropy
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- _No external source data_ (rendered from constants in the script, or no programmatic generator).

## Notes

Rank-anisotropy alignment criterion (8 classification cells). Δ(FAB-MM) per cell is **hardcoded in the script's POINTS table** (line 29), refreshed 2026-05-17 from strict n=12 alignment. To regenerate POINTS programmatically, compute FAB-MM raw-accuracy gap at w=49 from the same seed JSONs as fig4 (`section23_unified_recovery.py`); ratios are for each of {clem,reck,mrr,pin}×{fashion,mnist} class cells. Drives the abstract headline +21.2±7.0 / -0.8±1.9 pp.

## Build log

- output: copied section23_rank_vs_fabweak_correlation.png
- script: copied experiments/figures/section23_rank_vs_fabweak.py

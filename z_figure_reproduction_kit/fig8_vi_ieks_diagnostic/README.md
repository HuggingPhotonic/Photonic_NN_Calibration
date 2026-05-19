# fig8_vi_ieks_diagnostic

**Paper label**: `\ref{fig:vi_ieks_diagnostic}` (MAIN)

## Output figure(s)
- `output/vi_ieks_diagnostic.pdf` — used as `figures/vi_ieks_diagnostic.pdf` in the .tex

## Generator
- `render.py` (copy of `experiments/figures/vi_ieks_diagnostic.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/figures/vi_ieks_diagnostic.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/fig8_vi_ieks_diagnostic
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- _No external source data_ (rendered from constants in the script, or no programmatic generator).

## Notes

Methods diagnostic: VI vs IEKS optimisation comparison. Inline plotting; source data is computed at render time. No external JSONs required.

## Build log

- output: copied vi_ieks_diagnostic.pdf
- script: copied experiments/figures/vi_ieks_diagnostic.py

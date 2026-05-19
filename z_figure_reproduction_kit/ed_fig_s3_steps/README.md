# ed_fig_s3_steps

**Paper label**: `\ref{fig:c4-steps}` (SUPP)

## Output figure(s)
- `output/fig_c4_s22_steps.pdf` — used as `figures/fig_c4_s22_steps.pdf` in the .tex

## Generator
- `render.py` (copy of `experiments/figures/render_fig_c4_s22_steps.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/figures/render_fig_c4_s22_steps.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/ed_fig_s3_steps
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/clements_c4_n60` ← `outputs/clements_c4_n60`

## Notes

Optimiser step-count distribution by prior mode (paired Wilcoxon evidence that FAB converges with fewer VI updates). Same data source as ed_fig_s2.

## Build log

- output: copied fig_c4_s22_steps.pdf
- script: copied experiments/figures/render_fig_c4_s22_steps.py
- symlinked dir → ed_fig_s3_steps/source_data/clements_c4_n60 → outputs/clements_c4_n60

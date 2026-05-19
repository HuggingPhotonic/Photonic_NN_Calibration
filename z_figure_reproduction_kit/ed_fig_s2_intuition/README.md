# ed_fig_s2_intuition

**Paper label**: `\ref{fig:c4-intuition}` (SUPP)

## Output figure(s)
- `output/fig_c4_s22_intuition.pdf` — used as `figures/fig_c4_s22_intuition.pdf` in the .tex

## Generator
- `render.py` (copy of `experiments/figures/render_fig_c4_s22_intuition.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/figures/render_fig_c4_s22_intuition.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/ed_fig_s2_intuition
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/clements_c4_n60` ← `outputs/clements_c4_n60`

## Notes

§2.2 intuition: per-parameter prior σ + per-seed θ-block posterior σ vs flat controls. Source data is the same 8-mode Clements n=60 identifiability sweep used by Fig 3 (main).

## Build log

- output: copied fig_c4_s22_intuition.pdf
- script: copied experiments/figures/render_fig_c4_s22_intuition.py
- symlinked dir → ed_fig_s2_intuition/source_data/clements_c4_n60 → outputs/clements_c4_n60

# fig3_identifiability

**Paper label**: `\ref{fig:results2}` (MAIN)

## Output figure(s)
- `output/fig_c4_s22_identifiability.pdf` — used as `figures/fig_c4_s22_identifiability.pdf` in the .tex

## Generator
- `render.py` (copy of `experiments/figures/render_fig_c4_s22_identifiability.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/figures/render_fig_c4_s22_identifiability.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/fig3_identifiability
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/clements_c4_n60` ← `outputs/clements_c4_n60`

## Notes

Section 2.2 identifiability test (8-mode Clements, n=60). Source data is per-seed JSONs with VI traces + posterior diagnostics. Recomputable from `experiments/clements_pilot/run_section22.sh`.

## Build log

- output: copied fig_c4_s22_identifiability.pdf
- script: copied experiments/figures/render_fig_c4_s22_identifiability.py
- symlinked dir → fig3_identifiability/source_data/clements_c4_n60 → outputs/clements_c4_n60

# fig1_overview

**Paper label**: `\ref{fig:overview}` (MAIN)

## Output figure(s)
- `output/FIG1_overview.pdf` — used as `figures/fig1/FIG1_overview.pdf` in the .tex

## Generator
- `render.py` (copy of `docs/fig1_overview/scripts/render_fig1_overview.py`)
- `scripts/panel_a_overview.py` (copy of `experiments/figures/fig1/panel_a_overview.py`)
- `scripts/panel_c_algorithm.py` (copy of `experiments/figures/fig1/panel_c_algorithm.py`)
- `scripts/panel_d_mechanism.py` (copy of `experiments/figures/fig1/panel_d_mechanism.py`)
- `scripts/panel_e_preview.py` (copy of `experiments/figures/fig1/panel_e_preview.py`)
- `scripts/compose_fig1.py` (copy of `experiments/figures/fig1/compose_fig1.py`)
- `scripts/_common.py` (copy of `experiments/figures/fig1/_common.py`)
- `scripts/extract_cross_arch_summary.py` (copy of `docs/fig1_overview/scripts/extract_cross_arch_summary.py`)
- `scripts/extract_hero_trajectory.py` (copy of `docs/fig1_overview/scripts/extract_hero_trajectory.py`)
- `scripts/render_task_icons.py` (copy of `docs/fig1_overview/scripts/render_task_icons.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 docs/fig1_overview/scripts/render_fig1_overview.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/fig1_overview
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📄 copy `source_data/cross_arch_recovery.json` ← `docs/fig1_overview/source_data/cross_arch_recovery.json`
- 📄 copy `source_data/hero_trajectory_clem_fashion_sig020.json` ← `docs/fig1_overview/source_data/hero_trajectory_clem_fashion_sig020.json`

## Notes

Composite overview figure (5 panels: motivation, prior, loop, generality, effect). Driven by `render_fig1_overview.py` + per-panel scripts. Source data is the cross-arch summary JSON + the hero seed trajectory.

## Build log

- output: copied FIG1_overview.pdf
- script: copied docs/fig1_overview/scripts/render_fig1_overview.py
- sub-script: copied experiments/figures/fig1/panel_a_overview.py
- sub-script: copied experiments/figures/fig1/panel_c_algorithm.py
- sub-script: copied experiments/figures/fig1/panel_d_mechanism.py
- sub-script: copied experiments/figures/fig1/panel_e_preview.py
- sub-script: copied experiments/figures/fig1/compose_fig1.py
- sub-script: copied experiments/figures/fig1/_common.py
- sub-script: copied docs/fig1_overview/scripts/extract_cross_arch_summary.py
- sub-script: copied docs/fig1_overview/scripts/extract_hero_trajectory.py
- sub-script: copied docs/fig1_overview/scripts/render_task_icons.py
- copied file → fig1_overview/source_data/cross_arch_recovery.json
- copied file → fig1_overview/source_data/hero_trajectory_clem_fashion_sig020.json

# fig7_section25_w50_trajectory

**Paper label**: `\ref{fig:section25-w50}` (MAIN)

## Output figure(s)
- `output/section25_w50_trajectory.png` — used as `figures/section25_w50_trajectory.png` in the .tex

## Generator
- `render.py` (copy of `experiments/pin_motion_pilot/_plot_w50_trajectory.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/pin_motion_pilot/_plot_w50_trajectory.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/fig7_section25_w50_trajectory
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/pin_motion_v2_section25_W50` ← `_remote_data/pin_motion_v2_section25_W50`

## Notes

PIN motion-generation §2.5 confirmatory: 30 paired runs (5 seeds × 3 actions × 2 conds) at ε=20, W=50. Trajectory panels for high arm wave / forward punch / side kick. Independent experiment, not affected by cross-arch alignment.

## Build log

- output: copied section25_w50_trajectory.png
- script: copied experiments/pin_motion_pilot/_plot_w50_trajectory.py
- symlinked dir → fig7_section25_w50_trajectory/source_data/pin_motion_v2_section25_W50 → _remote_data/pin_motion_v2_section25_W50

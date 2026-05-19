# ed_fig_s9_section25_eps_scan

**Paper label**: `\ref{fig:section25-eps-scan}` (SUPP)

## Output figure(s)
- `output/section25_eps_scan.png` — used as `figures/section25_eps_scan.png` in the .tex

## Generator
- `render.py` (copy of `experiments/figures/section25_eps_scan.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/figures/section25_eps_scan.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/ed_fig_s9_section25_eps_scan
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/pin_motion_v2_eps_scan` ← `_remote_data/pin_motion_v2_eps_scan`
- 📁 symlink `source_data/pin_motion_v2_section25_W50` ← `_remote_data/pin_motion_v2_section25_W50`

## Notes

ε-robustness sweep at W=15, monotone decay from +0.485 (ε=5) to +0.339 (ε=30) above PASS_T1=0.30 threshold. ε=20 point sourced from the W=50 confirmatory run for tighter bounds.

## Build log

- output: copied section25_eps_scan.png
- script: copied experiments/figures/section25_eps_scan.py
- symlinked dir → ed_fig_s9_section25_eps_scan/source_data/pin_motion_v2_eps_scan → _remote_data/pin_motion_v2_eps_scan
- symlinked dir → ed_fig_s9_section25_eps_scan/source_data/pin_motion_v2_section25_W50 → _remote_data/pin_motion_v2_section25_W50

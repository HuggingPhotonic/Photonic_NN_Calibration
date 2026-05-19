# ed_fig_s8_section25_K_mechanism

**Paper label**: `\ref{fig:section25-mechanism}` (SUPP)

## Output figure(s)
- `output/section25_K_mechanism.png` — used as `figures/section25_K_mechanism.png` in the .tex

## Generator
- `render.py` (copy of `experiments/pin_motion_pilot/_plot_K_mechanism.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/pin_motion_pilot/_plot_K_mechanism.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/ed_fig_s8_section25_K_mechanism
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/pin_motion_v2_K_sweep` ← `_remote_data/pin_motion_v2_K_sweep`
- 📁 symlink `source_data/pin_motion_v2_section25_W50` ← `_remote_data/pin_motion_v2_section25_W50`

## Notes

K_GN = 5 vs 10 ablation mechanism: probe-MSE vs MPJPE decoupling under cos/sin-folded nonlinear regime (ρ_nonlin(ε=20)=0.68). Six panels (probe MSE, MPJPE, over-fit ratio, joint scatter, pooled recovery, final-window MPJPE).

## Build log

- output: copied section25_K_mechanism.png
- script: copied experiments/pin_motion_pilot/_plot_K_mechanism.py
- symlinked dir → ed_fig_s8_section25_K_mechanism/source_data/pin_motion_v2_K_sweep → _remote_data/pin_motion_v2_K_sweep
- symlinked dir → ed_fig_s8_section25_K_mechanism/source_data/pin_motion_v2_section25_W50 → _remote_data/pin_motion_v2_section25_W50

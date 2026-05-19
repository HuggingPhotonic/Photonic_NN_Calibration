# ed_fig_s5_memristive_K_sweep

**Paper label**: `\ref{fig:ed_K_sweep}` (SUPP)

## Output figure(s)
- `output/memristive_K_sweep.pdf` — used as `figures/memristive_K_sweep.pdf` in the .tex

## Generator
- `render.py` (copy of `experiments/memristive_pilot/make_K_figure.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/memristive_pilot/make_K_figure.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/ed_fig_s5_memristive_K_sweep
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/Ksweep_K32` ← `outputs/memristive_pilot_p1_Ksweep_K32`
- 📁 symlink `source_data/Ksweep_K64` ← `outputs/memristive_pilot_p1_Ksweep_K64`
- 📁 symlink `source_data/Ksweep_K128` ← `outputs/memristive_pilot_p1_Ksweep_K128`
- 📁 symlink `source_data/Ksweep_K256` ← `outputs/memristive_pilot_p1_Ksweep_K256`
- 📁 symlink `source_data/Ksweep_K512` ← `outputs/memristive_pilot_p1_Ksweep_K512`

## Notes

Cross-substrate exploratory PCM check (aihwkit). 2-layer MLP on PCM tile at amplified drift/program/read scales. Source data is one trajectories.json per probe-budget K (K∈{32,64,128,256,512}) under outputs/memristive_pilot_p1_Ksweep_K<K>/.

## Build log

- output: copied memristive_K_sweep.pdf
- script: copied experiments/memristive_pilot/make_K_figure.py
- symlinked dir → ed_fig_s5_memristive_K_sweep/source_data/Ksweep_K32 → outputs/memristive_pilot_p1_Ksweep_K32
- symlinked dir → ed_fig_s5_memristive_K_sweep/source_data/Ksweep_K64 → outputs/memristive_pilot_p1_Ksweep_K64
- symlinked dir → ed_fig_s5_memristive_K_sweep/source_data/Ksweep_K128 → outputs/memristive_pilot_p1_Ksweep_K128
- symlinked dir → ed_fig_s5_memristive_K_sweep/source_data/Ksweep_K256 → outputs/memristive_pilot_p1_Ksweep_K256
- symlinked dir → ed_fig_s5_memristive_K_sweep/source_data/Ksweep_K512 → outputs/memristive_pilot_p1_Ksweep_K512

# ed_fig_s7_n25_fab_weak

**Paper label**: `\ref{fig:n25_fab_weak}` (SUPP)

## Output figure(s)
- `output/clem_n25_fab_weak_acc_trajectory.pdf` — used as `figures/clem_n25_fab_weak_acc_trajectory.pdf` in the .tex

## Generator
- `render.py` (copy of `experiments/task_recovery_pilot/analyse_clem_n25_fab_weak.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/task_recovery_pilot/analyse_clem_n25_fab_weak.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/ed_fig_s7_n25_fab_weak
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/clem_n25_fashion_s23_remote` ← `outputs/clem_n25_fashion_s23_remote`

## Notes

N-scaling check: 25-mode Clements vs 16-mode baseline. FAB holds ~65% across deployment, matches the n=16 baseline within 1pp. Source is the n=25 Fashion sidecar sweep.

## Build log

- output: copied clem_n25_fab_weak_acc_trajectory.pdf
- script: copied experiments/task_recovery_pilot/analyse_clem_n25_fab_weak.py
- symlinked dir → ed_fig_s7_n25_fab_weak/source_data/clem_n25_fashion_s23_remote → outputs/clem_n25_fashion_s23_remote

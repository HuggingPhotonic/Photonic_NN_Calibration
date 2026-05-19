# ed_fig_s6_cross_arch_mnist

**Paper label**: `\ref{fig:cross_arch_mnist}` (SUPP)

## Output figure(s)
- `output/section23_unified_recovery_mnist.png` — used as `figures/section23_unified_recovery_mnist.png` in the .tex

## Generator
- `render.py` (copy of `experiments/figures/section23_unified_recovery.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 experiments/figures/section23_unified_recovery.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/ed_fig_s6_cross_arch_mnist
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/clem_class_mnist_remote` ← `outputs/task_recovery_s23sidecar_remote`
- 📁 symlink `source_data/reck_class_mnist_remote` ← `outputs/task_recovery_reck_s23sidecar_mnist_remote`
- 📁 symlink `source_data/clem_recon_mnist_remote` ← `outputs/task_recovery_s23sidecar_mnist_recon_remote`
- 📁 symlink `source_data/reck_recon_mnist_remote` ← `outputs/task_recovery_reck_s23sidecar_mnist_recon_remote`
- 📁 symlink `source_data/mrr_class_mnist_remote` ← `outputs/mrr_nandi_abl_remote`
- 📁 symlink `source_data/mrr_recon_mnist_remote` ← `outputs/mrr_recon_abl_dual50w_mnist_remote`
- 📁 symlink `source_data/pin_class_mnist` ← `experiments/pin_pilot/artifacts/nandi_prior_abl_20260424_1504`
- 📁 symlink `source_data/pin_recon_mnist_24` ← `experiments/pin_pilot/artifacts/nandi_mnist_recon_24_bugfix_20260426_0134`

## Notes

MNIST companion to Fig 4 (cross-architecture recovery). Same render script as Fig 4, different dataset half. Aligned to strict n=12 on 2026-05-17.

## Build log

- output: copied section23_unified_recovery_mnist.png
- script: copied experiments/figures/section23_unified_recovery.py
- symlinked dir → ed_fig_s6_cross_arch_mnist/source_data/clem_class_mnist_remote → outputs/task_recovery_s23sidecar_remote
- symlinked dir → ed_fig_s6_cross_arch_mnist/source_data/reck_class_mnist_remote → outputs/task_recovery_reck_s23sidecar_mnist_remote
- symlinked dir → ed_fig_s6_cross_arch_mnist/source_data/clem_recon_mnist_remote → outputs/task_recovery_s23sidecar_mnist_recon_remote
- symlinked dir → ed_fig_s6_cross_arch_mnist/source_data/reck_recon_mnist_remote → outputs/task_recovery_reck_s23sidecar_mnist_recon_remote
- symlinked dir → ed_fig_s6_cross_arch_mnist/source_data/mrr_class_mnist_remote → outputs/mrr_nandi_abl_remote
- symlinked dir → ed_fig_s6_cross_arch_mnist/source_data/mrr_recon_mnist_remote → outputs/mrr_recon_abl_dual50w_mnist_remote
- symlinked dir → ed_fig_s6_cross_arch_mnist/source_data/pin_class_mnist → experiments/pin_pilot/artifacts/nandi_prior_abl_20260424_1504
- symlinked dir → ed_fig_s6_cross_arch_mnist/source_data/pin_recon_mnist_24 → experiments/pin_pilot/artifacts/nandi_mnist_recon_24_bugfix_20260426_0134

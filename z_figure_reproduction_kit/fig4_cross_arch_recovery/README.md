# fig4_cross_arch_recovery

**Paper label**: `\ref{fig:cross_arch}` (MAIN)

## Output figure(s)
- `output/section23_unified_recovery_fashion.png` — used as `figures/section23_unified_recovery_fashion.png` in the .tex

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
cd z_figure_reproduction_kit/fig4_cross_arch_recovery
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/clem_class_fashion_remote` ← `outputs/task_recovery_s23sidecar_fashion_remote`
- 📁 symlink `source_data/reck_class_fashion_remote` ← `outputs/task_recovery_reck_s23sidecar_fashion_remote`
- 📁 symlink `source_data/clem_recon_fashion_remote` ← `outputs/task_recovery_s23sidecar_fashion_recon_remote`
- 📁 symlink `source_data/reck_recon_fashion_remote` ← `outputs/task_recovery_reck_s23sidecar_fashion_recon_remote`
- 📁 symlink `source_data/mrr_class_fashion_remote` ← `outputs/mrr_nandi_abl_fashion_remote`
- 📁 symlink `source_data/mrr_recon_fashion_remote` ← `outputs/mrr_recon_abl_dual50w_remote`
- 📁 symlink `source_data/pin_class_fashion` ← `experiments/pin_pilot/artifacts/nandi_fashion_prior_abl_20260425_0036_n12`
- 📁 symlink `source_data/pin_recon_fashion_24` ← `experiments/pin_pilot/artifacts/nandi_fashion_recon_24_bugfix_20260426_0123`

## Notes

Cross-architecture deployment recovery on Fashion-MNIST (4 arch × 2 tasks). 16 cells × 3 prior arms × 12 paired drift seeds. Source data is per-cell seed JSONs across Clements/Reck class+recon, MRR class+recon, PIN class+recon. The same `render.py` also writes the MNIST companion figure (ED, see fig_cross_arch_mnist/). Aligned to strict n=12 on 2026-05-17 after Phase 4/5 race-recovery; cross-listed in Table 1 (z_paper_writing/tables/cross_arch_recovery.tex).

## Build log

- output: copied section23_unified_recovery_fashion.png
- script: copied experiments/figures/section23_unified_recovery.py
- symlinked dir → fig4_cross_arch_recovery/source_data/clem_class_fashion_remote → outputs/task_recovery_s23sidecar_fashion_remote
- symlinked dir → fig4_cross_arch_recovery/source_data/reck_class_fashion_remote → outputs/task_recovery_reck_s23sidecar_fashion_remote
- symlinked dir → fig4_cross_arch_recovery/source_data/clem_recon_fashion_remote → outputs/task_recovery_s23sidecar_fashion_recon_remote
- symlinked dir → fig4_cross_arch_recovery/source_data/reck_recon_fashion_remote → outputs/task_recovery_reck_s23sidecar_fashion_recon_remote
- symlinked dir → fig4_cross_arch_recovery/source_data/mrr_class_fashion_remote → outputs/mrr_nandi_abl_fashion_remote
- symlinked dir → fig4_cross_arch_recovery/source_data/mrr_recon_fashion_remote → outputs/mrr_recon_abl_dual50w_remote
- symlinked dir → fig4_cross_arch_recovery/source_data/pin_class_fashion → experiments/pin_pilot/artifacts/nandi_fashion_prior_abl_20260425_0036_n12
- symlinked dir → fig4_cross_arch_recovery/source_data/pin_recon_fashion_24 → experiments/pin_pilot/artifacts/nandi_fashion_recon_24_bugfix_20260426_0123

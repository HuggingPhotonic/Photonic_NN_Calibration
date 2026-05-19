# Figure reproduction kit

Self-contained per-figure subdirectories collecting the **latest rendered figure**, the **generator script(s)** that produced it, and **symlinks/copies of the source data** it consumes. Built 2026-05-17 from the post-Phase-5 strict-n=12 state.

## Layout

```
z_figure_reproduction_kit/
├── README.md                    ← this file (master index)
├── _build_kit.py                ← rebuild script
└── <fig_slug>/
    ├── README.md                ← per-figure pointer + how to re-render
    ├── render.py                ← copy of the generator script
    ├── output/<file>.{pdf,png}  ← copy of the rendered figure
    └── source_data/             ← symlinks into the repo's data dirs
```

**Symlink convention**: large data dirs (sigma/probe sweeps, recon-seed bundles) are symlinked to the repo's original paths so the kit stays under ~20 MB. Small JSONs (fig1 source-data summary, etc.) are copied. The per-figure README marks each entry as 📁 symlink or 📄 copy.

## Master index

| Slug | Label | Loc | Output(s) | Source data root(s) | Notes |
|---|---|---|---|---|---|
| `fig1_overview` | `fig:overview` | main | `FIG1_overview.pdf` | `cross_arch_recovery.json`, `hero_trajectory_clem_fashion_sig020.json` | Composite overview figure (5 panels: motivation, prior, loop, generality, eff... |
| `fig2_arch_drift_overview` | `fig:main_gap` | main | `FIG2.pdf` | — | Schematic + curated panels manually composed (no single Python generator) |
| `fig3_identifiability` | `fig:results2` | main | `fig_c4_s22_identifiability.pdf` | `clements_c4_n60` | Section 2 |
| `fig4_cross_arch_recovery` | `fig:cross_arch` | main | `section23_unified_recovery_fashion.png` | `task_recovery_s23sidecar_fashion_remote`, `task_recovery_reck_s23sidecar_fashion_remote`, `task_recovery_s23sidecar_fashion_recon_remote`, `task_recovery_reck_s23sidecar_fashion_recon_remote`, `mrr_nandi_abl_fashion_remote`, `mrr_recon_abl_dual50w_remote`, `nandi_fashion_prior_abl_20260425_0036_n12`, `nandi_fashion_recon_24_bugfix_20260426_0123` | Cross-architecture deployment recovery on Fashion-MNIST (4 arch × 2 tasks) |
| `fig5_rank_anisotropy` | `fig:rank_aniso` | main | `section23_rank_vs_fabweak_correlation.png` | — | Rank-anisotropy alignment criterion (8 classification cells) |
| `fig6_stability` | `fig:stability` | main | `section23_stability.png` | `clem_sigma_sweep_remote`, `clem_probe_sweep_fashion_remote` | Section 2 |
| `fig7_section25_w50_trajectory` | `fig:section25-w50` | main | `section25_w50_trajectory.png` | `pin_motion_v2_section25_W50` | PIN motion-generation §2 |
| `fig8_vi_ieks_diagnostic` | `fig:vi_ieks_diagnostic` | main | `vi_ieks_diagnostic.pdf` | — | Methods diagnostic: VI vs IEKS optimisation comparison |
| `ed_fig_s1_prior_derivation` | `fig:c4-prior-deriv` | supp | `fig_c4_prior_derivation.pdf` | `fabricated_prior` | Per-control-parameter FAB-prior derivation: varFDTD LUT for θ_cpl, push-forwa... |
| `ed_fig_s2_intuition` | `fig:c4-intuition` | supp | `fig_c4_s22_intuition.pdf` | `clements_c4_n60` | §2 |
| `ed_fig_s3_steps` | `fig:c4-steps` | supp | `fig_c4_s22_steps.pdf` | `clements_c4_n60` | Optimiser step-count distribution by prior mode (paired Wilcoxon evidence tha... |
| `ed_fig_s4_per_arch_gap` | `fig:ed_per_arch_gap` | supp | `ed_per_arch_a.pdf`, `ed_per_arch_b.pdf`, `ed_per_arch_c.pdf`, `ed_per_arch_d.pdf` | — | Per-architecture deployment-gap evidence (4 sub-panels: MRR classifier MNIST,... |
| `ed_fig_s5_memristive_K_sweep` | `fig:ed_K_sweep` | supp | `memristive_K_sweep.pdf` | `memristive_pilot_p1_Ksweep_K32`, `memristive_pilot_p1_Ksweep_K64`, `memristive_pilot_p1_Ksweep_K128`, `memristive_pilot_p1_Ksweep_K256`, `memristive_pilot_p1_Ksweep_K512` | Cross-substrate exploratory PCM check (aihwkit) |
| `ed_fig_s6_cross_arch_mnist` | `fig:cross_arch_mnist` | supp | `section23_unified_recovery_mnist.png` | `task_recovery_s23sidecar_remote`, `task_recovery_reck_s23sidecar_mnist_remote`, `task_recovery_s23sidecar_mnist_recon_remote`, `task_recovery_reck_s23sidecar_mnist_recon_remote`, `mrr_nandi_abl_remote`, `mrr_recon_abl_dual50w_mnist_remote`, `nandi_prior_abl_20260424_1504`, `nandi_mnist_recon_24_bugfix_20260426_0134` | MNIST companion to Fig 4 (cross-architecture recovery) |
| `ed_fig_s7_n25_fab_weak` | `fig:n25_fab_weak` | supp | `clem_n25_fab_weak_acc_trajectory.pdf` | `clem_n25_fashion_s23_remote` | N-scaling check: 25-mode Clements vs 16-mode baseline |
| `ed_fig_s8_section25_K_mechanism` | `fig:section25-mechanism` | supp | `section25_K_mechanism.png` | `pin_motion_v2_K_sweep`, `pin_motion_v2_section25_W50` | K_GN = 5 vs 10 ablation mechanism: probe-MSE vs MPJPE decoupling under cos/si... |
| `ed_fig_s9_section25_eps_scan` | `fig:section25-eps-scan` | supp | `section25_eps_scan.png` | `pin_motion_v2_eps_scan`, `pin_motion_v2_section25_W50` | ε-robustness sweep at W=15, monotone decay from +0 |
| `ed_fig_s10_fab_vs_residual` | `fig:fab_vs_residual` | supp | `fab_vs_residual_K_sweep.pdf` | `clem_sigma_sweep` | Bayesian (FAB) vs software-only correctors (output-residual ridge, MLP correc... |

## How to rebuild this kit

From the repo root:
```bash
python3 z_figure_reproduction_kit/_build_kit.py
```

Idempotent: it rm -rfs each per-figure subdir before rebuilding (the master README and the _build_kit.py itself are preserved).

## How to regenerate a specific figure

1. `cd` into the figure's subdir, read its README.md for the exact command
2. Run the generator from the **repo root** (the data symlinks resolve relative to repo paths)
3. Compare `output/*.png|pdf` against your new render

## Data-currency markers

- **Post-Phase-5 (2026-05-17)**: fig4, fig5, ed_s6 — strict n=12, race-condition-clean
- **Independent experiments (unchanged)**: fig6 (sigma/probe sweeps), fig7/ed_s8/ed_s9 (PIN motion), ed_s5 (PCM), ed_s7 (n=25 N-scaling), ed_s10 (FAB-vs-residual)
- **Manually composed (no Python regenerator)**: fig2, ed_s4 (per-arch evidence panels)

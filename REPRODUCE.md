# Reproducing the submitted results

The public repository contains the method implementation and the exact analysis
and rendering scripts. The fixed numerical records are supplied separately in
the Figshare archive `photonic_bayesian_calibration_v6` and are not duplicated
in GitHub.

## Environment

Python 3.10--3.12 is supported. From the repository root:

```bash
conda env create -f environment.yml
conda activate pnn-bayes
```

or:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## End-to-end calibration check

This deterministic check runs without external data:

```bash
python experiments/reproduction/run_representative_calibration.py
```

It constructs a fabrication-structured prior, simulates deployment drift and
noisy sparse probes, estimates the latent state, applies posterior-shrinkage
control and verifies the reduction in optical error on held-out inputs.

## Complete figure and table run

Extract the Figshare archive, then point the master entry point to its root:

```bash
PNN_DATA_ROOT=/path/to/photonic_bayesian_calibration_v6 ./run
```

The command regenerates every submitted data-derived figure for which the
underlying records can be redistributed and checks the two tables generated
directly from seed-level records. Results are written to `results/` locally and
to `/results` inside Code Ocean.

Fig. 1 is a conceptual schematic. Supplementary Fig. 6 is supplied as PDF/SVG
with its analysis script, but its third-party interferometer records are not
redistributed because permission has not been granted. The processed motion
array used in Fig. 2 is included; regenerating that array from raw MSR-Action3D
requires the external Yan-model implementation and checkpoint.

## Commands executed by `run`

### Main figures

```bash
python experiments/figures/fig2_deployment_gap.py
python experiments/figures/render_fig_c4_s22_identifiability.py
python experiments/figures/render_main_fig4_fig5.py
python experiments/pin_motion_pilot/_plot_w50_trajectory.py
```

These commands reproduce Figs. 2--6; the Fig. 4 and Fig. 5 panels are generated
by the same script.

### Extended Data figures

```bash
python experiments/figures/ed_per_arch_a.py
python experiments/figures/ed_per_arch_b.py
python experiments/figures/ed_per_arch_c.py
python experiments/figures/ed_per_arch_d.py
python experiments/figures/render_fig_c4_s22_intuition.py
python experiments/baselines/figure_fab_vs_residual_K_sweep.py
python experiments/figures/section23_stability_composite.py
```

### Supplementary figures

```bash
python scripts/render_fig_c4_prior_derivation.py
python experiments/figures/render_fig_c4_s22_steps.py
python experiments/task_recovery_pilot/analyse_clem_n25_fab_weak.py
python experiments/pin_motion_pilot/_plot_K_mechanism.py
python experiments/figures/section25_eps_scan.py
```

### Tables

```bash
python experiments/figures/regen_cross_arch_pairwise.py --check
python experiments/clements_pilot/sprint2/aggregate_ekf_kbudget.py --check
```

## Display-to-data map

| Display | Fixed records in the Figshare archive |
|---|---|
| Fig. 2; Extended Data Fig. 1 | `experiments/figures/_ed_*.npz`, `_fig2_motion.npz` |
| Fig. 3; Extended Data Fig. 2; Supplementary Fig. 2 | `outputs/clements_c4_n60*` |
| Fig. 4; Extended Data Table 1 | `source_data/fig4_terminal_contrasts.csv`, `clean_e1_analysis.json`, `clean_e1_raw_tests.csv` |
| Fig. 5 | `source_data/fig5_isotropized_interventions.csv`, `fig5_all_seedwise_effects.csv`, `fig5_reck_mnist_analysis.json` |
| Fig. 6 | `_remote_data/pin_motion_v2_section25_W50` |
| Extended Data Fig. 3 | `source_data/fab_vs_residual_K_sweep_summary.json` |
| Extended Data Fig. 4 | `source_data/section23_stability_seedwise.npz` |
| Supplementary Fig. 1 | `fabricated_prior/` |
| Supplementary Fig. 3 | `source_data/clem_n25_seedwise_trajectories.npz` |
| Supplementary Figs. 4 and 5 | `_remote_data/pin_motion_v2_*` |
| Supplementary Table 12 | `outputs/clem_fashion_ekf_mm_47670_remote`, `source_data/ekf_kbudget_summary.json` |

The archive reproduces the submitted displays from fixed experimental records.
It does not claim to rerun every task-scale simulation from random initialization.

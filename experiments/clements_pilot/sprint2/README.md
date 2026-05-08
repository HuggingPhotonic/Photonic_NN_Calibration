# Sprint 2 — Model-mismatch stress tests + vanilla EKF baseline

This directory holds the two reviewer-driven Sprint 2 experiments planned
during the methodology audit on 2026-05-06.

## Reviewer concern (Issue 1)

> "Inverse crime: the prior LUT and the deployment digital twin both come
> from the same Lumerical eigensolver."

The framework is already validated on three implicit mismatch axes
(AR(1) vs Brownian drift, σ_step sweep beyond chip rates, cross-domain
memristive instantiation). The reviewer is right that none of those
axes attacks the prior-side / deployment-side EM symmetry. Sprint 2
adds five orthogonal axes:

| # | Axis | Mechanism | Threat to FAB |
|---|------|-----------|----|
| 1 | LUT MC-seed mismatch | deployment LUT re-derived from independent MC seed | tests prior-likelihood asymmetry |
| 2 | LUT geometric bias | deployment LUT shifted +2σ on (gap, Lc) | tests systematic fab-distribution shift |
| 3 | Heavy-tailed drift | student-t df=3 innovations vs canonical Gaussian | tests Gaussian process-noise assumption |
| 4 | 8-bit DAC quantization | control u_w discretized to 8-bit grid | tests actuator non-ideality |
| 5 | AR(1) readout noise | observation noise correlated across windows | tests independent-likelihood assumption |

## Files

- `run_model_mismatch.py` — single-call driver with mismatch flags
- `sweep_mismatch.sh` — SLURM script running the 6-cell matrix
- `run_vanilla_ekf.py` — vanilla EKF baseline (state-space inference, no FAB)
- `sweep_ekf.sh` — SLURM script for EKF baseline matrix (same drift seeds as FAB)
- `analyze_mismatch.py` — paired-difference statistics + ED Table generator
- `analyze_ekf.py` — FAB-vs-EKF paired analysis

## Pre-specified hypotheses (held out before unblinding)

**H_M1**: Under each individual mismatch axis, the FAB-vs-MM gap on the
canonical 16-mode Clements Fashion-MNIST cell at $w=49$ is
$\Delta \geq +0.50 \times \Delta_{\text{baseline}}$ (i.e. retains ≥50% of
the canonical advantage). Tested by paired Wilcoxon on per-seed
differences across the 8 paired drift seeds.

**H_M2 (combined worst-case)**: Under simultaneous activation of all
four axes, FAB-vs-MM gap remains $\Delta > 0$ (one-sided Wilcoxon).
This is the strongest stress test.

**H_E1 (vanilla EKF baseline)**: With identical drift seeds, observation
noise and probe budget, FAB outperforms vanilla EKF (no FAB prior, only
Kalman state-space inference) by $\Delta \geq +10$ pp at $w=49$ (paired
Wilcoxon $p < 0.05$).

## Resource estimate

- Mismatch matrix: 6 cells × 8 seeds × 3 priors × 50 windows ≈ 1000 CPU-h
- EKF matrix:      4 cells × 8 seeds × 50 windows ≈ 100 CPU-h

Both fit on Nandi `nodes` partition (16 cores × 16 nodes available).
Wall-clock: 4–6 hours for mismatch, ≈1 hour for EKF.

## Submission (Aston Nandi)

```
ssh fengf1@nandi.campus.aston.ac.uk
cd /users/fengf1/projects/photonic_neural_network_deployment_reliability
git pull   # ensure latest sprint2/ scripts are present
sbatch experiments/clements_pilot/sprint2/sweep_mismatch.sh
sbatch experiments/clements_pilot/sprint2/sweep_ekf.sh
```

Monitor via `/tmp/monitor_pnn.sh` (already adapted to detect
`clem_mismatch` and `clem_ekf` patterns).

## Output integration

Each cell writes `trajectories.json` compatible with downstream
`analyze.py`. `analyze_mismatch.py` consumes the 6-cell directory and
produces:

- `outputs/.../mismatch_results.csv` — per-axis FAB-MM gap, retention %
- `outputs/.../mismatch_table.tex`   — Extended Data table (LaTeX)

Insert into supplementary as ED Table S5 (model-mismatch retention).
The Discussion §4.6 paragraph already pre-announces this experiment;
update its language from "in preparation" to "complete" when results
land.

# `src/` — Library

Reusable, architecture-independent components of the framework. Application drivers live under `experiments/` and reach into this library.

## Module map

| Module | Role | Key public objects |
|---|---|---|
| `priors/` | FAB (fabrication-scale) prior construction from Lumerical look-up tables; isotropic moment-matched (MM) and weakly informative (NO) controls; AR(1) drift kernels | `FABPrior`, `MomentMatchedPrior`, `WeaklyInformativePrior`, `AR1DriftKernel` |
| `likelihood/` | Photonic forward maps `h(z, x)` for the four primitives (Clements / Reck MZI mesh, MRR crossbar, hybrid PIN); Gaussian observation models; Jacobian-vector products via PyTorch forward-mode autodiff | `ClementsForwardMap`, `ReckForwardMap`, `MRRForwardMap`, `PINHybridForwardMap`, `GaussianObservation` |
| `inference/` | Per-window inner loops: mean-field VI (Adam + reparameterisation trick) for the static-drift regime, Hessian-free Gauss--Newton with Levenberg--Marquardt damping (IEKF) for the cos/sin-folded nonlinear regime | `VariationalInference`, `IteratedEKF`, `LMConfig` |
| `calibrator/` | Per-architecture wrappers that compose prior + likelihood + inference + control into a `fit_window(probe, response)` interface; the closed-loop driver of Algorithms 1--2 in the manuscript | `ClementsCalibrator`, `ReckCalibrator`, `MRRBankCalibrator`, `PINHybridCalibrator` |
| `probes/` | Probe-bank construction and adaptive (Fisher-information-driven) probe selection; supports the `K`-budget sweep of Section 2.3 | `ProbeBank`, `GreedyAdaptiveProbeSelector` |
| `stats/` | Recovery metrics, paired Wilcoxon / paired-t tests, Holm correction, bootstrap CIs, Cohen's $d$ | `recovery_ratio`, `paired_wilcoxon`, `bootstrap_ci_lower`, `cohens_d_paired`, `holm_adjust` |
| `tasks/` | Pretrained classifier and reconstruction-network adapters (MNIST / Fashion-MNIST classifiers across the four primitives; Yan motion-classifier and motion-generator on MSR-Action3D) | `load_classifier`, `load_reconstructor`, `load_yan_motion_backbone` |
| `viz/` | Publication-figure style helpers (colour palette, font and spine conventions, multi-panel layouts) for matplotlib-based figure regeneration | `apply_publication_style`, `PALETTE` (see `figure_style.py`) |

## Conventions

- **Type hints** on every public function. The library is `from __future__ import annotations`-ready.
- **Pure-PyTorch** computations on the inner loop so the library can be transferred to GPU as a single `.to(device)` call.
- **Forward-mode autodiff** (`torch.func.jvp`) for Jacobian-vector products in IEKF; never assemble the explicit Jacobian.
- **Random seeds** are passed as explicit arguments, never read from global state. Each public entry point accepts a `seed: int` keyword argument.
- **No I/O in inner loops.** Disk reads happen at calibrator construction; per-window logs are returned as Python dictionaries that the experiment driver writes out.

## Adding a new architecture

1. Implement the forward map under `likelihood/` (subclass `BaseForwardMap`).
2. Implement the FAB prior under `priors/` if the architecture introduces new device parameters.
3. Add a calibrator wrapper under `calibrator/` composing the new likelihood with the existing inference loops; reuse `VariationalInference` or `IteratedEKF` rather than writing a new inner loop.
4. Add unit tests under `tests/` mirroring the test patterns of `tests/test_clements_calibrator.py`.

# `porttrack` — Photonic Neural Network Calibration from Sparse Measurements

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg" alt="PyTorch 2.1+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
  <a href="REPRODUCE.md"><img src="https://img.shields.io/badge/CPU%20Demo-%3C5s-brightgreen.svg" alt="CPU Demo <5s"></a>
</p>

<p align="center">
  <b>English</b> | <a href="README_ZH.md">中文文档</a> | <a href="REPRODUCE.md">Reproduction Guide</a> | <a href="CITATION.cff">Citation</a>
</p>

Reference Python package and reproduction guide accompanying:

> **Photonic Neural Network Calibration from Sparse Measurements**  
> Fan Feng\*, Jaroslaw E. Prilepsky, Pedro Freire, and Sergei K. Turitsyn  
> *Aston Institute of Photonic Technologies, Aston University* (`f.feng1@aston.ac.uk`)

---

## Overview

Packaged photonic neural networks can contain thousands of thermally drifting phase shifters and resonators behind only a few dozen external optical ports. `porttrack` implements recursive external-port state tracking: in each calibration window, the controller injects a brief burst of known unlabeled probes while heater settings stay fixed, compares measured output intensities against a differentiable circuit forward model, and uses propagated uncertainty to apply a single heater update in constant memory.

Across simulations grounded in 1,520 silicon-on-insulator wafer spectra (`SiEPIC/openEBL-2024-10`), 70 free-running photodiode traces from a fiber-coupled eight-mode photonic processor, and a 24-hour silicon-nitride microresonator trace, the manuscript evaluates four photonic circuit families spanning 129 to 11,088 tunable parameters across image classification, reconstruction, and iterative 3D human motion refinement:

1. **Sparse external probes preserve most calibration gain through cross-window uncertainty memory (Figure 1).** Across our 240- to 11,088-parameter circuits, a single probe burst resolves only 2.7% to 27.1% of single-step drift variance. On a 16-mode Mach–Zehnder interferometer (MZI) mesh ($r_Q = 4.45$, $n = 24$ fresh seeds), cutting probes from 46 to 20 retains **80.6%** of the accuracy gain (**62.9% vs. 68.6%** over a 39.3% uncalibrated floor), and even 10 underdetermined probes (160 readings for 240 parameters) add **+15.7 pp**. Preserving coordinate-wise uncertainty across windows supplies **83%** of the gain from scalar-reset filtering (36.8%) to the foundry prior (67.4%).
2. **Calibration inputs reverse optical retuning and electronic readout refitting (Figure 2).** On a 16-mode mesh ($n = 24$, half-window optical delay), 46 multi-mode optical probes exciting all 16 modes raise transfer-matrix unitary fidelity from **0.441 to 0.974** and favor optical two-block EKF (**73.7%**, vs. 44.3% uncalibrated and 44.3% probe-driven electronic refitting at $r_Q = 19.04$; +14.2 pp over fixed task-image electronic refitting at **59.5%**). Switching to 46 unlabeled task images with stored reference outputs concentrates 99% of energy into 7 modes, driving optical fidelity down to **0.253** and reversing the ranking (**36.0% optical vs. 59.5% electronic**, **61.2%** refreshed). This input-driven reversal holds across all six anisotropic, isotropic, and spatially correlated drift regimes ($p_\mathrm{H} < 1.2 \times 10^{-4}$). Offline full-state visibility ($1 - \eta_{\perp,\mathrm{SNR}}$) ranks candidate optical probe layouts before deployment (Spearman $\rho = +0.90$, $p \le 10^{-5}$).
3. **Computational accuracy recovers even as physical parameters move farther from trained settings (Figure 3).** In a 15-layer, 11,088-parameter nonlinear photonic integrated network (PIN) refining 3D human motion, persistent half-gain feedback ($\gamma^\ast = 0.5$, zero simulated inter-window latency) from 16 unlabeled disjoint probes per window cuts late-10-window mean per-joint position error (MPJPE) by **39.6%** (**0.1835 to 0.1109** in normalized 3D pose coordinates across **15 independent drift realizations**, 45 trajectories, $p = 0.00018$, against a 0.021 drift-free baseline). Over the same runs, cumulative historical heater writes push full parameter distance above uncalibrated drift on all 45/45 trajectories (**15.94 uncalibrated → 18.77 pre-write → 18.98 post-write**, **1.19×** mean, concentrated in the 10,080 MZI phases at **1.22×** while the 1,008 Kerr gains stay at **1.01×**). At the reference state, those probes resolve only **2.7%** of unweighted drift variance yet **92.6%** weighted by joint-position sensitivity.
4. **Model mismatch, optical nonlinearity, long-horizon drift, and solve latency define deployment bounds (Figure 4, Table 1).** Passive directional-coupler errors disrupt tracking near **37–39 mrad** unless removed by a 3.2-s startup fit (62.1 to 30 mrad RMS, lifting tracking from −17.8 to +22.5 pp). Averaging $M = 100$ bursts cuts detector noise tenfold yet shortens nonlinear median lock life from **88.5 to 30.0 windows** (while exact tangent linearization holds **12/12** locked through 320 windows). Normalized innovation squared (NIS) $\theta$-freezing recovers mean-reverting AR(1) tracking (**58.3%–60.4%** vs. 51.2% uncalibrated), whereas unbounded Brownian drift requires attenuating $\theta$ steps rather than freezing (**11/12** locked at 320 windows for $r_Q = 5$, **12/12** through 1,000 windows for $r_Q = 19.04$). Single-window Clements-16 EKF solves in **62.6–150 ms** (inside the 1.77-s median optical phase correlation time), whereas the 11,088-D PIN requires **171 s** median on an 8-thread CPU.

<p align="center">
  <img src="assets/fig1_overview.png" width="96%" alt="External-port state tracking, foundry priors, probe-budget recovery, and drift degradation">
</p>
<p align="center">
  <em><b>Figure 1.</b> Four-stage recursive port-tracking cycle (A), silicon foundry lookup prior (B), nested probe-budget sweep on Fashion-MNIST (C), uncorrected MNIST drift degradation (D), and thermal detuning curves (E).</em>
</p>

---

## Key Quantitative Summary

### 1. Circuit Inventory, Observability, and Runtime (Table S1)

| Circuit | Parameters ($d$) | Probes ($K$) | Readings ($D$) | Full-state resolved ($1-\eta_{\perp,\mathrm{SNR}}$) | Task-weighted resolved ($1-\eta_{\perp,\mathrm{task}}^{\mathrm{SNR}}$) | Median CPU time | Tracked outcome |
|---|---:|---:|---:|---:|---:|---:|---|
| **Clements-16 MZI** | 240 | 46 | 736 | 19.6% | 23.7% | 150 ms (62.6 ms M4) | 73.7% ($r_Q=19.04$ EKF); 68.6% / 62.9% ($K=46 / 20$, $r_Q=4.45$) |
| **Reck-16 MZI** | 240 | 46 | 736 | 20.9% | 20.6% | 162 s (MF-VI) | 69.8% (checked MF-VI) |
| **MRR-1024 weight bank** | 1,024 | 16 | 1,024 | 27.1% | 78.2% | 0.98 s (probes only) | 81.5% (probes only); 76.2%–78.8% on 24-h SiN replay |
| **Compact Kerr PIN** | 129 | 64 | 256 | 56.3% | >99.9% | 20.2 s (probes only) | 87.0% (probes only); 87.1% (task-assisted) |
| **3D Motion Dynamic PIN** | 11,088 | 16 | 960 | **2.7%** | **92.6%** | 171 s (73–295 s) | **0.1109** MPJPE (**−39.6%** vs. 0.1835 uncal., norm. units; $n=15$ clusters, $p=0.00018$) |

<p align="center">
  <img src="assets/fig2_inputs_reversal.png" width="96%" alt="Calibration inputs reverse optical retuning and electronic readout refitting">
</p>
<p align="center">
  <em><b>Figure 2.</b> Matched 46-input reversal at $r_Q=19.04$ (A), singular-mode excitation spectra (B), six-regime anisotropic/isotropic/correlated drift stress test (C), and pre-deployment probe screening across 15 layouts ($\rho=+0.90$, D).</em>
</p>

<p align="center">
  <img src="assets/fig3_motion_decoupling.png" width="96%" alt="11,088-parameter Dynamic PIN functional recovery vs parameter error">
</p>
<p align="center">
  <em><b>Figure 3.</b> 15-layer, 11,088-parameter Kerr-MZI motion network (A), persistent half-gain MPJPE across 15 independent drift realizations (B), local state vs. task visibility (C), paired trajectory heatmaps (D), MZI vs. Kerr distance decomposition (E), and within-window $B=0$ benchmark (F).</em>
</p>

<p align="center">
  <img src="assets/fig4_deployment_limits.png" width="96%" alt="Deployment operating boundaries: mismatch, nonlinear lock loss, safeguards, and latency">
</p>
<p align="center">
  <em><b>Figure 4.</b> Initial static phase-offset limits (A), unmodeled mismatch and 3.2-s startup coupler fit (B), $M=1,10,100$ Kaplan–Meier lock survival vs. tangent linearization (C), 320-/1,000-window NIS $\theta$-freezing and reduced-$\theta$ actuation (D), and CPU solve times vs. measured phase correlation time $\tau=1.77\text{ s}$ (E).</em>
</p>

---

## Installation

### Option A: `pip` (Recommended, Python $\ge 3.10$)

```bash
git clone https://github.com/HuggingPhotonic/Photonic_NN_Calibration.git
cd Photonic_NN_Calibration
pip install -e .                  # Core package (numpy, scipy, torch)
pip install -e ".[viz,dev]"       # Adds matplotlib + pytest + ruff
```

### Option B: Conda Environment

```bash
conda env create -f environment.yml
conda activate porttrack
```

### Quick CPU Verification (<5 s)

```bash
porttrack-demo --mode optical
pytest -v
```

No GPU, external datasets, or commercial FDTD licenses are required for the reference package, examples, or test suite.

---

## Python Usage

### 1. Clements MZI Tracking and Pre-Deployment Observability (Equations 1–6)

```python
import torch
from porttrack import (
    ClementsMesh,
    PortTracker,
    build_photonic_fab_prior,
    compute_observability,
    phase_invariant_fidelity,
    random_optical_probes,
)

# 8-mode Clements MZI mesh (d = 56: 28 splitting angles theta + 28 phase arms phi)
torch.manual_seed(0)
mesh = ClementsMesh(n_modes=8, sigma_read=0.02, shot_coeff=0.004)
z_ref = 0.4 * torch.randn(mesh.state_dim, dtype=torch.float64)
U_ref = mesh.unitary(z_ref)
probes = random_optical_probes(n_probes=16, n_modes=8, seed=0)

# Silicon foundry two-block prior (sigma_theta = 0.095 rad, sigma_phi = pi/sqrt(3) rad)
prior = build_photonic_fab_prior(mesh.n_mzi, z_ref=z_ref, mode="FAB")

# Pre-deployment observability ranking metric (Equation 6)
J_ref = mesh.jacobian(z_ref, probes)
obs = compute_observability(
    J_ref,
    sigma_obs=0.02,
    step_var=prior.process_std.square(),
    block_slices=mesh.block_slices,
)
print(f"Full-state visibility = {1.0 - obs.eta_perp_snr:.3f}, blocks = {obs.eta_blocks}")

# 25-window closed-loop tracking via 64-bit whitened-SVD EKF (Equation S3)
drift = mesh.sample_drift_trajectory(n_windows=25, sigma_theta_step=0.02, sigma_phi_step=0.10, seed=1)
tracker = PortTracker(mesh, prior, z_ref=z_ref, solver="ekf")
result = tracker.rollout(
    probes,
    drift,
    metric_fn=lambda z_cal, _: {"fidelity": phase_invariant_fidelity(mesh.unitary(z_cal), U_ref)},
)
print(f"Late-10 fidelity: {result.summary['late10_fidelity']:.3f} ({result.summary['median_cpu_ms']:.2f} ms/win)")
```

### 2. Offline Probe Screening and Pivoted-QR Selection

```python
import torch
from porttrack import ClementsMesh, greedy_qr_probe_selection, random_optical_probes, screen_probe_banks

mesh = ClementsMesh(n_modes=8)
z_ref = 0.4 * torch.randn(mesh.state_dim, dtype=torch.float64)
candidates = random_optical_probes(n_probes=40, n_modes=8, seed=42)

per_probe_jacs = [mesh.jacobian(z_ref, candidates[i : i + 1]) for i in range(40)]
selected_idx = greedy_qr_probe_selection(per_probe_jacs, n_select=12)
best_probes = candidates[selected_idx]

step_var = torch.cat([torch.full((mesh.n_mzi,), 0.02**2), torch.full((mesh.n_mzi,), 0.10**2)]).double()
ranked = screen_probe_banks(
    {"QR-selected": mesh.jacobian(z_ref, best_probes), "First-12": mesh.jacobian(z_ref, candidates[:12])},
    sigma_obs=0.02,
    step_var=step_var,
)
```

### 3. Long-Horizon Safeguards and Fractional-Gain Control

```python
from porttrack import (
    FractionalGainController,
    NISFreezeController,
    PhaseDominatedController,
)

# Label-free NIS theta-freezing for mean-reverting AR(1) drift (Figure 4D)
nis_ctrl = NISFreezeController(
    freeze_slice=mesh.block_slices["theta"],
    nis_threshold=2.5,
    consecutive_limit=2,
    median_threshold=2.0,
)

# Observability-weighted reduced-theta actuation for unbounded Brownian drift (Figure 4D)
pd_ctrl = PhaseDominatedController(
    theta_slice=mesh.block_slices["theta"],
    tau_theta=100.0,
    tau_phi=0.1,
)

# Fractional half-gain control for 15-layer Kerr-MZI motion refinement (Figure 3B)
pin_ctrl = FractionalGainController(gain=0.5)
```

### 4. Label-Free Electronic Readout Refitting and Brownian-Bridge Delay

```python
from porttrack import ExponentialRidgeReadoutRefit, sample_brownian_bridge

refit = ExponentialRidgeReadoutRefit(in_dim=16, out_dim=10, ridge_alpha=0.5, forgetting_factor=0.85)
bridge = sample_brownian_bridge(drift_std=prior.process_std, step_total=drift[0], nodes=(0.0, 0.5, 1.0), seed=0)
```

---

## Package Layout

```text
Photonic_NN_Calibration/
├── pyproject.toml                       # PEP 621 package spec & `porttrack-demo` CLI
├── environment.yml / requirements.txt   # Reproducible Conda & pip environments
├── README.md / README_ZH.md             # English & Chinese documentation
├── REPRODUCE.md                         # Display-by-display manuscript reproduction guide
├── CITATION.cff / LICENSE               # Citation metadata & MIT License
├── assets/                              # Four main manuscript figures (Figures 1–4)
├── data/foundry_priors/                 # Bundled 1,550 nm Lumerical varFDTD/EME prior JSONs
├── src/porttrack/
│   ├── tracker.py                       # High-level PortTracker loop (Algorithm S1)
│   ├── cli.py                           # `porttrack-demo` standalone <5 s CPU CLI
│   ├── core/
│   │   ├── types.py                     # Typed dataclasses (PriorSpec, PosteriorState, ...)
│   │   ├── ekf.py                       # 64-bit whitened-SVD EKF (Eq. S3), IEKF, NIS, Eq. S4 risk
│   │   ├── observability.py             # Eq. 6 visibility, probe screening, pivoted QR
│   │   ├── priors.py                    # Foundry two-block, equal-RMS, and wide prior builders
│   │   └── controllers.py               # Unity/fractional gain, NIS freeze, reduced-theta actuation
│   ├── architectures/
│   │   ├── base.py                      # Circuit forward-model interface
│   │   ├── clements.py                  # Clements MZI mesh (Eq. 1, Eq. S1)
│   │   ├── reck.py                      # Reck triangular MZI mesh
│   │   ├── mrr_bank.py                  # Dual-bank Lorentzian MRR weight bank (Eq. S2)
│   │   └── pin_kerr.py                  # Kerr-nonlinear Photonic Integrated Network
│   └── baselines/
│       └── electronic_refit.py          # Label-free exponential-ridge refit + Brownian bridge
├── examples/                            # Fast CPU mechanism demonstrations
├── scripts/reproduce_paper_benchmarks.py # Unified CPU verification script
└── tests/                               # pytest unit & regression test suite
```

---

## Reproducing the Manuscript

This repository provides the lightweight reference implementation (`porttrack` v1.0.2), bundled foundry prior summaries, and fast CPU mechanism demos. Full multi-seed manuscript experiment drivers (including MF-VI, BD-VI, 15-cluster 11,088-parameter Dynamic PIN replication, 768-trajectory probe-budget and six-condition correlated-drift suites, startup passive-coupler fitting, and model-free SPSA/CMA-ES/GP-BO baselines), trained checkpoints, Ansys Lumerical lookup tables, and per-realization source data are available through the editorial office upon request during peer review and will be archived in a permanent open repository with a persistent DOI (CC BY 4.0) upon acceptance.

See **[`REPRODUCE.md`](REPRODUCE.md)** for the complete mapping of **Figures 1–4**, **Table 1**, **Figures S1–S7**, **Tables S1–S2**, **Algorithm S1**, and **Equations 1–6**.

---

## Citation

```bibtex
@article{feng2026photonic,
  title   = {Photonic Neural Network Calibration from Sparse Measurements},
  author  = {Feng, Fan and Prilepsky, Jaroslaw E. and Freire, Pedro and Turitsyn, Sergei K.},
  journal = {Advanced Science},
  year    = {2026},
  note    = {Submitted; code at https://github.com/HuggingPhotonic/Photonic\_NN\_Calibration}
}
```

## License

- **Code**: [MIT License](LICENSE).
- **Checkpoints, lookup tables, and source-data archives**: Available through the editorial office upon request during peer review; permanent DOI archive (CC BY 4.0) upon acceptance.

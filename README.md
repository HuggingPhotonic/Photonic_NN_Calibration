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

Packaged photonic neural networks can contain thousands of thermally drifting phase shifters and resonators behind only a few dozen external optical ports. `porttrack` implements recursive external-port state tracking: in each calibration window, the controller injects a brief burst of known unlabeled probes while heater settings stay fixed, compares measured output intensities against a differentiable circuit forward model, and uses propagated drift uncertainty to apply a single heater update in constant memory.

Across simulations grounded in 1,520 silicon-on-insulator wafer spectra (`SiEPIC/openEBL-2024-10`), 70 free-running fiber-interferometer traces, and a 24-hour silicon-nitride microresonator trace, the manuscript examines four photonic circuit families spanning 129 to 11,088 tunable parameters:

1. **Computation recovers without full-state reconstruction.** In a 15-layer, 11,088-parameter nonlinear photonic network performing iterative 3D human motion refinement, persistent half-gain feedback ($\gamma^\ast = 0.5$) from 16 unlabeled disjoint probes per window cuts late-10-window mean per-joint position error (MPJPE) by **52.8%** (**19.86 to 9.38 cm**, 14/15 evaluation trajectories passing the stability criterion), even though overall physical parameter error is **8%–25% higher** than without feedback on every trajectory. At the reference operating point, the probes resolve **2.1%–3.1%** of total single-step drift variance yet **91.2%–94.3%** (92.6% mean) when drift is weighted by its effect on predicted joint positions.
2. **Filter memory and device-specific drift priors play distinct roles.** On 16-mode Mach–Zehnder interferometer (MZI) meshes, carrying posterior uncertainty across windows supplies **83%** of the **+30.6 pp** gain from reset uniform filtering (36.8%) to the foundry prior (67.4%). Device-specific two-block drift priors separating faster-drifting heated phase arms ($\varphi$) from quieter splitting angles ($\theta$) give their clearest gain under large, asymmetric phase steps (**+3.8 to +8.6 pp** over equal-budget scalar EKF across $r_Q = 2.75\text{–}19$, $p_\mathrm{H} \le 0.038$).
3. **Calibration inputs govern observability and stability.** On 16-mode MZI meshes under strong anisotropic drift and a half-window optical update delay ($n = 24$), 46 dedicated probes that excite all 16 modes evenly favor optical two-block EKF over electronic readout refitting (**73.7% vs. 44.3%** held-out Fashion-MNIST accuracy), whereas 46 fixed unlabeled task images reverse that ranking (**36.0% optical vs. 59.5% electronic**; **61.2%** with refreshed images). Offline full-state visibility flags poor probe layouts before deployment (Spearman $\rho = +0.90$, $p \le 10^{-5}$). Over 320–1,000 windows, reducing shot noise tenfold by averaging $M = 100$ bursts shortens nonlinear median lock lifetime from **88.5 to 30.0 windows** (whereas exact tangent linearization stays locked on **12/12** runs); startup coupler fitting (62.1 to 30 mrad RMS), prediction-residual (NIS) $\theta$-freezing, and phase-dominated actuation address static mismatch and long-horizon lock loss.

<p align="center">
  <img src="assets/fig1_overview.png" width="96%" alt="External-port state tracking, prior drift attribution, and thermal degradation">
</p>
<p align="center">
  <em><b>Figure 1.</b> Four-stage external-port tracking cycle (A), silicon foundry lookup-table prior (B), single-detector Bayesian attribution (C), uncorrected MZI drift degradation (D), and thermal detuning curves (E).</em>
</p>

---

## Key Quantitative Summary

### 1. Drift Variance Resolved by One Probe Burst (Table 1) & Runtime (Table S1)

| Circuit | Parameters | Probes ($K$) | Readings ($D$) | Full-state resolved ($1-\eta_{\perp,\mathrm{SNR}}$) | Task-weighted resolved ($1-\eta_{\perp,\mathrm{task}}^{\mathrm{SNR}}$) | Median CPU time | Tracked result |
|---|---:|---:|---:|---:|---:|---:|---|
| **Clements-16 MZI** | 240 | 46 | 736 | 19.6% | 23.7% | 150 ms (62.6 ms M4) | 73.7% ($r_Q=19.04$ direct EKF); 67.4% (checked BD-VI) |
| **Reck-16 MZI** | 240 | 46 | 736 | 20.9% | 20.6% | 162 s (MF-VI) | 69.8% (checked MF-VI) |
| **MRR-1024 weight bank** | 1,024 | 16 | 1,024 | 27.1% | 78.2% | 0.98 s (probes only) | 81.5% (probes only); 76.2%–78.8% on 24-h SiN replay |
| **Compact Kerr PIN** | 129 | 64 | 256 | 56.3% | >99.9% | 20.2 s (probes only) | 87.0% (probes only); 87.1% (task-assisted) |
| **3D Motion Dynamic PIN** | 11,088 | 16 | 960 | **2.7%** | **92.6%** | 159–177 s (GN-IEKF) | **9.38 cm** MPJPE (**−52.8%** vs. 19.86 cm uncalibrated) |

<p align="center">
  <img src="assets/fig2_motion_decoupling.png" width="96%" alt="11,088-parameter Dynamic PIN functional recovery vs parameter error">
</p>
<p align="center">
  <em><b>Figure 2.</b> 11,088-parameter Kerr-MZI motion-refinement network (A), persistent half-gain and within-window MPJPE (B), paired pose error saved vs. full-state error increase (C), full-state vs. task-weighted visibility (D), and terminal window-49 error across actions (E).</em>
</p>

### 2. Matched 46-Input Optical Retuning vs. Electronic Readout Refitting (Figure 4A, Table S2E)

Evaluated on $n = 24$ independent drift realizations on Clements-16 ($r_Q = 19.04$, half-window optical delay $\eta_\mathrm{lat} = 0.50$, electronic delay scaled to solver runtime, time-weighted Fashion-MNIST accuracy over windows 40–49):

| Calibration Input (46 unlabeled inputs/window) | Optical Two-Block EKF | Electronic Readout Refit | Winner |
|---|---:|---:|---|
| Dedicated multi-port probes (16 modes evenly excited) | **73.7%** | 44.3% | Optical (+29.4 pp, 24/24) |
| Fixed unlabeled task images (99% energy in 7 modes) | 36.0% | **59.5%** (61.2% refreshed) | Electronic (+23.6 pp, 24/24) |

<p align="center">
  <img src="assets/fig4_optical_vs_electronic.png" width="96%" alt="Optical vs electronic compensation, mode excitation, probe screening, and solve times">
</p>
<p align="center">
  <em><b>Figure 4.</b> Input-dependent reversal between optical retuning and electronic readout refitting (A), mode-excitation spectra (B), pre-deployment probe screening across 15 layouts ($\rho=+0.90$, C), and single-window CPU solve times vs. median thermal correlation time $\tau=1.77\text{ s}$ (D).</em>
</p>

### 3. Operating Regimes and Calibration Choices (Table 2)

| Tested Condition | Calibration Choice | Manuscript Evidence |
|---|---|---|
| Mild phase steps (tested at $\le 44.5\text{ mrad}$) | Use one tuned drift variance | Section 2.3, Table S2 |
| Phase steps $\approx 100\text{ mrad}$, $r_Q = 2.75\text{–}19$ | Set separate phase and splitter variances | Fig. 3C,D |
| Multiple candidate probe banks | Rank banks by full-state visibility ($1-\eta_{\perp,\mathrm{SNR}}$) | Fig. 4C |
| 46 probes exciting all modes evenly | Retune optical heaters | Fig. 4A,B |
| 46 unlabeled or 2,500 labeled task images | Refit electronic readout | Fig. 4A, Table S2 |
| Static passive-coupler mismatch | Fit coupler angles at startup before tracking | Fig. 5B |
| Sustained large residuals under mean reversion | Freeze splitter updates on NIS alerts | Fig. 5D |
| Brownian drift, $r_Q = 19.04$ | Attenuate splitter corrections (phase-dominated) | Fig. 5D |
| Closed-loop 3D motion prediction | Apply half the estimated correction ($\gamma^\ast=0.5$) | Fig. 2B,C |

<p align="center">
  <img src="assets/fig5_stability_bounds.png" width="96%" alt="Fabrication tolerances, noise-induced lock loss, and long-horizon safeguards">
</p>
<p align="center">
  <em><b>Figure 5.</b> Static phase-offset limits (A), forward-model mismatch and startup coupler fit (B), $M=1,10,100$ Kaplan–Meier lock survival vs. tangent linearization (C), and 320-/1,000-window NIS freezing and phase-dominated actuation (D).</em>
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

### 1. Clements MZI Tracking and Pre-Deployment Observability (Eqs. 1–6)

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

# Pre-deployment observability diagnostic (Eq. 6)
J_ref = mesh.jacobian(z_ref, probes)
obs = compute_observability(
    J_ref,
    sigma_obs=0.02,
    step_var=prior.process_std.square(),
    block_slices=mesh.block_slices,
)
print(f"Full-state visibility = {1.0 - obs.eta_perp_snr:.3f}, blocks = {obs.eta_blocks}")

# 25-window closed-loop tracking via 64-bit whitened-SVD EKF (Eq. S3)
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
    PortTracker,
)

# Label-free NIS theta-freezing for mean-reverting drift (Fig. 5D)
nis_ctrl = NISFreezeController(
    freeze_slice=mesh.block_slices["theta"],
    nis_threshold=2.5,
    consecutive_limit=2,
    median_threshold=2.0,
)

# Observability-weighted phase-dominated actuation for Brownian drift (Fig. 5D)
pd_ctrl = PhaseDominatedController(
    theta_slice=mesh.block_slices["theta"],
    phi_slice=mesh.block_slices["phi"],
    tau_theta=100.0,
    tau_phi=0.1,
)

# Fractional half-gain control for 15-layer Kerr-MZI motion refinement (Fig. 2B)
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
├── assets/                              # Main manuscript figures embedded in README
├── data/foundry_priors/                 # Bundled 1,550 nm Lumerical varFDTD/EME prior JSONs
├── src/porttrack/
│   ├── tracker.py                       # High-level PortTracker loop (Algorithm S1)
│   ├── cli.py                           # `porttrack-demo` standalone <5 s CPU CLI
│   ├── core/
│   │   ├── types.py                     # Typed dataclasses (PriorSpec, PosteriorState, ...)
│   │   ├── ekf.py                       # 64-bit whitened-SVD EKF (Eq. S3), IEKF, NIS, Eq. S4 risk
│   │   ├── observability.py             # Eq. 6 visibility, probe screening, pivoted QR
│   │   ├── priors.py                    # Foundry two-block, equal-RMS, and wide prior builders
│   │   └── controllers.py               # Unity/fractional gain, NIS freeze, phase-dominated projection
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

This repository provides the lightweight reference implementation (`porttrack` v1.0.2) and fast CPU mechanism demos. Full multi-seed manuscript experiment drivers (including MF-VI, BD-VI, 11,088-parameter Dynamic PIN motion refinement, startup passive-coupler fitting, and model-free SPSA/CMA-ES/GP-BO baselines), trained checkpoints, Ansys Lumerical lookup tables, and per-realization source data are archived on Zenodo (**DOI: [10.5281/zenodo.25213238](https://doi.org/10.5281/zenodo.25213238)**; private peer-review access via the editorial system; CC BY 4.0 upon acceptance).

See **[`REPRODUCE.md`](REPRODUCE.md)** for the complete mapping of **Figs. 1–5**, **Tables 1–2**, **figs. S1–S6**, **Tables S1–S2**, **Algorithm S1**, and **Eqs. 1–6**.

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
- **Checkpoints, lookup tables, and source-data archives**: Zenodo ([10.5281/zenodo.25213238](https://doi.org/10.5281/zenodo.25213238), CC BY 4.0 upon acceptance).

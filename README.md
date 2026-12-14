# `porttrack` — Physics-Informed Sparse Tracking of Drifting Analog Neural Networks

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg" alt="PyTorch 2.1+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
  <a href="REPRODUCE.md"><img src="https://img.shields.io/badge/CPU%20Demo-%3C5s-brightgreen.svg" alt="CPU Demo <5s"></a>
</p>

<p align="center">
  <b>English</b> | <a href="README_ZH.md">中文文档</a> | <a href="REPRODUCE.md">Reproduction Guide</a> | <a href="CITATION.cff">Citation</a>
</p>

Reference Python package and reproduction suite accompanying:

> **Physics-informed sparse tracking of drifting analog neural networks**  
> Fan Feng\*, Jaroslaw E. Prilepsky, Pedro Freire, and Sergei K. Turitsyn  
> *Aston Institute of Photonic Technologies, Aston University* (`f.feng1@aston.ac.uk`)

---

## Motivation & Scientific Significance

Analog neural network accelerators—including integrated Mach–Zehnder interferometer (MZI) meshes, microring resonator (MRR) weight banks, Kerr-nonlinear photonic integrated networks (PINs), and phase-change memory (PCM) crossbars—slash AI inference energy by computing directly inside physical phases or conductances. In real deployments, however, thermo-optic drift, crosstalk, fabrication offsets, and amorphous chalcogenide conductance relaxation continuously move those internal parameters away from their trained target $z_\mathrm{ref}$.

Three hardware realities make sustaining analog accuracy fundamentally different from standard digital recalibration:

1. **Internal monitors do not scale.** Placing photodetectors or read taps inside dense meshes costs footprint, insertion loss, and routing overhead; large arrays must be tracked strictly from their **external input/output ports**, which leave **73%–99.4%** of single-step physical drift variance unresolved.
2. **Output rescaling cannot undo nonlinear internal mixing.** Once internal phases or multi-layer conductances scramble inter-channel interference ahead of square-law detectors or ReLU/Kerr nonlinearities, scalar output correction (such as read-only Global Drift Compensation, GDC) or fixed-probe readout fitting cannot restore the original mapping.
3. **Physics determines what an external observer can and cannot fix.** `porttrack` fuses sparse, unlabeled boundary probes with a **physics-informed Gaussian state-space prior** in $O(1)$ memory, revealing three cross-platform scientific findings:
   - **Functional recovery decouples from full physical state recovery.** On an 11,088-parameter nonlinear photonic network, continuous half-gain write-back cuts 3D motion-generation pose error nearly in half (**−48.9%**, 14/15 trajectories bounded) even as the full-state parameter error increases by **5%–23%** on every single trajectory (`0/15` below uncalibrated state norm).
   - **Different hardware substrates rely on different prior moments.** On anisotropic photonic meshes, **covariance splitting** (two-block prior separating slow splitting angles $\theta$ from fast external phases $\varphi$) shields stable elements from coupled port noise (**+3.8 to +8.6 pp** over equal-budget scalar EKF). On four-month IBM PCM crossbars, **first-moment mean decay prediction** drives nearly the entire gain (**+9.0 to +10.5 pp**, 88%–100% captured by a single online scalar decay factor $\hat{a}_w$).
   - **Calibration has quantifiable, computable operating boundaries.** Probe geometry ($1 - \eta_{\perp,\mathrm{SNR}}$, Spearman $\rho = +0.90$), calibration-input distribution (probes vs. unlabeled task images), slow-mode open-loop budgets (320–1,000 windows), and post-write PCM relaxation-clock physics (age-preserving incremental trims vs. melt-quench resets) define exact engineering regimes where physical write-back wins or loses.

<p align="center">
  <img src="assets/fig1_overview.png" width="96%" alt="Framework overview, two-moment priors, and dual-substrate recovery">
</p>
<p align="center">
  <em><b>Figure 1.</b> Closed-loop Bayesian port tracking from unlabeled boundary probes (A), silicon foundry Monte Carlo prior derivation (B), posterior geometry of mean shift vs. covariance damping (C), headline optical MZI and four-month IBM PCM recovery (D), and hardware scope spanning five architectures from 129 to 11,088 parameters (E).</em>
</p>

---

## Key Quantitative Results

> All closed-loop benchmarks below come from hardware-calibrated physical circuit simulations (with empirical silicon wafer tolerances from SiEPIC/openEBL-2024-10, measured free-running interferometer and 24-h SiN resonator drift records, and IBM `aihwkit` PCM conductance-drift models).

### 1. Cross-Architecture Hardware Inventory, Observability, Runtime & Recovery (Table 1)

| Architecture | State dim $d$ (Analog %) | Probes $K$ ($D$ reads) | Unresolved share $\eta_{\perp,\mathrm{SNR}}$ (state / task) | Online solver (labels/win) | Median CPU time | $t / \tau$ ($\tau \approx 1.8\text{ s}$) | Tracked performance | Baseline performance |
|---|---:|---:|:---:|---|---:|---:|---:|---:|
| **Clements-16 MZI** (19.04×, $\eta_\mathrm{lat}=0.50$) | 240 (58.5%) | 46 (736) | 0.792 / **0.487** | 2-block EKF (direct, 0) | **150 ms** (62.6 ms M4) | **0.08** | **73.73%** | 59.52% elec. (images) |
| **Clements-16 MZI** (5× baseline) | 240 (58.5%) | 46 (736) | 0.804 / **0.763** | EKF chk. (2.5k) / BD-VI (chk./dir.) | 288 ms / 111–114 s | **0.16** / 62–63 | 62.9% / 67.4% / 58.1% | 36.9% uncal. / 73.86% logit (2.5k labels) |
| **Reck-16 MZI** | 240 (58.5%) | 46 (736) | 0.791 / **0.794** | MF-VI (chk., 2.5k) | 162 s | 90.2 | **69.8%** | 63.0% MM |
| **MRR-1024 bank** | 1,024 (60.6%) | 16 (512) | 0.729 / 0.218 | 1-step IEKF (opt. / +task) | **0.98 s** / 3.53 s | **0.54** / 1.96 | **81.5%** / 80.8% | 74.8% / 76.2% WEAK (24-h SiN: 78.8% vs 15.9%) |
| **Compact PIN** (Kerr) | 129 (100%) | 64 (256) | 0.437 / 0.000 | MF-VI (opt. / +task) | 20.2 s / 68.0 s | 11.2 / 37.8 | **87.0%** / 87.1% | 86.8% MM |
| **Dynamic PIN** (15-layer Kerr) | **11,088** (100%) | 16 (960) | 0.977 / **0.054** | GN-IEKF ($\gamma^\ast = 0.5$, 0) | 151–171 s | 83.6–94.7 | **0.1016 m** MPJPE (**−48.9%**, 14/15) | 0.1986 m uncal. (0/15 state norm < 1×) |
| **IBM PCM crossbar** (ideal write) | 416 (100%) | 12 (120) | 0.994 / **0.925** | EKF (direct, 0) | **3.6 ms** | — | **75.0%** | 61.4% read-only GDC |
| **IBM PCM crossbar** (IBM write noise, 4 mo) | 416 (100%) | 12 (120) | 0.994 / **0.925** | EKF selective ($1.5\sigma_\mathrm{prog}$, ret. / rst.) | **3.6 ms** | — | **70.59%** / 56.37% | 56.44% GDC |

---

### 2. Physical Write-Back vs. Electronic Readout Refitting Under Update Delay (Fig. 5C & Tables S51–S52)

Evaluated on $n = 24$ fresh independent drift realizations on Clements-16 (46 unlabeled calibration inputs/window, half-window intra-window Brownian bridge delay $\eta_\mathrm{lat} = 0.50$, time-weighted late-10 accuracy, equal tuning grids):

| Method & Calibration Input | 4.45× Anisotropy | 19.04× Anisotropy | Key Takeaway |
|---|---:|---:|---|
| Uncalibrated drifted mesh | 38.21% | 44.26% | Severe drift scrambling |
| Electronic affine refit — fixed optical probes | 38.25% | 44.34% | Probes lack task coverage for readout regression |
| Electronic affine refit — fixed unlabeled task images | 58.03% | 59.52% | Strong label-free electronic baseline |
| Electronic affine refit — refreshed unlabeled task images | 59.46% | 61.16% | Slight gain from fresh images |
| Scalar EKF write-back — designed optical probes | 59.99% | 68.72% | Physical write-back beats electronic at 19.04× |
| **Two-block EKF write-back — designed optical probes** | **68.07%** | **73.73%** | **+10.04 / +14.21 pp** vs. fixed-image electronic ($p_\mathrm{H} = 4.8\times 10^{-7}$) |
| Two-block EKF write-back — unlabeled task images | 32.49% | 35.98% | Reversal: task images poorly excite optical phase Jacobian |

> **Calibration-input duality:** Electronic readout refitting needs task-representative inputs, whereas internal physical tracking requires well-conditioned phase probes. When abundant labels are available (2,500 labeled images/window), supervised logistic readout refitting reaches **73.86%** vs. **67.43%** for checked BD-VI ($p_\mathrm{H} = 0.0098$).

<p align="center">
  <img src="assets/fig5_efficiency_electronic.png" width="96%" alt="Probe budget efficiency, latency, and electronic vs physical write-back">
</p>
<p align="center">
  <em><b>Figure 5.</b> Probe-budget efficiency (A), host CPU compute latency relative to thermal drift timescales (B), and label-free physical write-back versus electronic readout refitting under intra-window update delay (C).</em>
</p>

---

### 3. Long-Horizon Stability & High-Dimensional Task–State Decoupling (Figs. 6–7)

<p align="center">
  <img src="assets/fig6_stability_envelope.png" width="96%" alt="Static offset envelope, long-horizon lock loss, NIS freezing, and mismatch bounds">
</p>
<p align="center">
  <em><b>Figure 6.</b> Static offset tolerance (A), 320- and 1,000-window lock loss vs. phase-dominated actuation (B), label-free NIS prediction-residual $\theta$-freezing (C), static forward-model mismatch tolerance with startup port calibration (D), and stress tests (E, F).</em>
</p>

<p align="center">
  <img src="assets/fig7_highdim_decoupling.png" width="96%" alt="11,088-parameter Dynamic PIN task recovery vs internal state decoupling">
</p>
<p align="center">
  <em><b>Figure 7.</b> 11,088-parameter Kerr-nonlinear dynamic PIN: boundary probes resolve only 1.5%–3.1% of full-state variance yet 90.2%–97.3% of task-subspace sensitivity (A), cutting 3D motion MPJPE by 48.9% (B–D) at $\gamma^\ast = 0.5$ even though full-state error rises to 1.05×–1.23× on all 15 independent trajectories (F).</em>
</p>

---

### 4. Four-Month IBM PCM Crossbar Maintenance & Aging-Clock Boundary (Fig. 8F & Table S47)

Evaluated across $n = 24$ independent realizations from $20\text{ s}$ to $10^7\text{ s}$ ($\approx 4$ months) on the 832-cell differential IBM mushroom-PCM crossbar with fixed $1.5\sigma_\mathrm{prog}$ write threshold and 7-node **physical time-weighted accuracy**:

| Write Strategy | Physical Time-Weighted Acc. | Gain vs. GDC | Active Device Write Rate | Notes |
|---|---:|---:|---:|---|
| Ideal noiseless full write-back | 74.69% | +18.25 pp | 100.0% | Upper bound without write noise |
| **Age-preserving selective refresh ($1.5\sigma_\mathrm{prog}$)** | **70.59%** | **+14.15 pp** ($p_\mathrm{H}=4.8\times 10^{-7}$) | **7.29%** | Best realistic strategy when incremental trims preserve aged clock |
| Age-preserving full write-back | 64.37% | +7.93 pp | 100.0% | Over-writing injects unnecessary programming noise |
| Read-only GDC (scalar rescaling) | 56.44% | — | 0.0% | Zero writes; cannot invert multi-layer dispersion |
| Melt-quench clock-reset selective refresh | 56.37% | −0.07 pp ($p_\mathrm{H}=0.95$) | 40.84% | Rebounds to 65.55% post-write, then rapidly re-decays |
| Melt-quench clock-reset full write-back | 55.71% | −0.73 pp | 100.0% | Rapid early decay erases interval-averaged benefit |

<p align="center">
  <img src="assets/fig8_cross_substrate_pcm.png" width="96%" alt="Optical drift anisotropy, probe screening, and PCM 4-month tracking">
</p>
<p align="center">
  <em><b>Figure 8.</b> Optical drift anisotropy sweep comparing equal-budget two-block vs. scalar EKF (A), offline probe-geometry screening (B, $\rho=+0.90$), coupler-prior stability (C), 4-month IBM PCM trajectories (D), first- vs. second-moment decomposition (E), and physical time-weighted selective refresh vs. aging-clock reset (F).</em>
</p>

---

### 5. Pre-Deployment Operating Boundaries & Control Rules (Table 2)

| Physical Regime | Computable Diagnostic | Empirical Boundary | Recommended Rule |
|---|---|---|---|
| **Directional drift (PCM)** | Mean shift $\mu_w^- \neq z_\mathrm{ref}$ | $20\text{ s}\text{–}10^7\text{ s}$ ($\eta_{\perp,\mathrm{SNR}} = 0.994$) | Mean decay law (`PHYS` or online scalar $\hat{a}_w$) |
| **Mild / isotropic optical drift** | Ratio $r_Q$, step $\sigma_\varphi$ | $\sigma_\varphi \le 44.5\text{ mrad}$ or $r_Q = 1\times$ | Retain recursive $\Sigma_w$; narrow scalar $Q$ suffices |
| **Anisotropic optical drift** | Ratio $r_Q = \sigma_\varphi / \sigma_\theta$ | $r_Q \ge 2.75\times$ ($\sigma_\varphi \approx 100\text{ mrad}$) | Two-block $Q$ (+3.8–8.6 pp vs. scalar; online $\ge 10\times$) |
| **Electronic vs. write-back** | Input type, labels/win, $\eta_\mathrm{lat}$ | 46 unlabeled inputs vs. 2,500 labels/win | Probed 2-block EKF if label-free; logistic readout if abundant labels |
| **Static coupler mismatch** | $\sigma_{\theta,\mathrm{split}}, \kappa, \ell$ | $\sigma_{\theta,\mathrm{split}} \gtrsim 27\text{–}49\text{ mrad}$ ($\kappa \le 0.24$, $\ell \le 0.31\text{ dB}$) | Run startup port splitter fit (16–128 configs $\to$ 30 mrad residual) |
| **Probe layout design** | Observed share $1 - \eta_{\perp,\mathrm{SNR}}$ | Pre-deployment $J(z_\mathrm{ref})$ screening | Maximize $1 - \eta_{\perp,\mathrm{SNR}}$ via pivoted QR ($\rho = +0.90$) |
| **Long-horizon lock loss** | Consecutive $\mathrm{NIS}_w > \tau$; open-loop $\theta$ budget | 320–1,000 windows ($\theta$ limit $\approx 0.46\text{ rad}$) | `NISFreezeController` or `PhaseDominatedController` |
| **High-D Kerr feedback** | Retention $\rho_\mathrm{MZI}$ | $d = 11{,}088$, $\rho_\mathrm{MZI} = 0.9917$ | Fractional gain `FractionalGainController(gain=0.5)` |
| **PCM write safety** | Estimated shift $|\hat{\delta}_j|$ | $|\hat{\delta}_j| > 1.5\sigma_\mathrm{prog}$ | `PCMSelectiveRefreshController` (requires age-preserving trim) |

---

## Installation

### Option A: `pip` (Recommended, Python ≥ 3.10)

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

### Verify Installation (<5 s CPU-Only Demo)

```bash
porttrack-demo
# or run the standalone script directly:
python examples/quickstart_cpu_demo.py --mode all
# run the unit & regression test suite:
pytest
```

No GPU, external datasets, or commercial FDTD licenses are required to run `porttrack-demo`, the `examples/`, or `pytest`.

---

## Python Module Usage

### 1. Clements MZI Port Tracking & Boundary Observability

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

# Build an 8-mode Clements MZI mesh (d = 56: 28 theta + 28 phi)
torch.manual_seed(0)
mesh = ClementsMesh(n_modes=8, sigma_read=0.02, shot_coeff=0.004)
z_ref = 0.4 * torch.randn(mesh.state_dim, dtype=torch.float64)
U_ref = mesh.unitary(z_ref)
probes = random_optical_probes(n_probes=16, n_modes=8, seed=0)

# Build foundry-calibrated two-block prior (sigma_theta=0.095 rad, sigma_phi=pi/sqrt(3) rad)
prior = build_photonic_fab_prior(mesh.n_mzi, z_ref=z_ref, mode="FAB")

# Pre-deployment observability diagnostic (Eq. 12)
J_ref = mesh.jacobian(z_ref, probes)
obs = compute_observability(
    J_ref,
    sigma_obs=0.02,
    step_var=prior.process_std.square(),
    block_slices=mesh.block_slices,
)
print(f"d_eff = {obs.d_eff:.1f}/{obs.state_dim}, eta_perp = {obs.eta_perp_snr:.3f}, blocks = {obs.eta_blocks}")

# Run 25-window closed-loop O(1)-memory tracking via 64-bit whitened-SVD EKF
drift = mesh.sample_drift_trajectory(n_windows=25, sigma_theta_step=0.02, sigma_phi_step=0.10, seed=1)
tracker = PortTracker(mesh, prior, z_ref=z_ref, solver="ekf")
result = tracker.rollout(
    probes,
    drift,
    metric_fn=lambda z_cal, _: {"fidelity": phase_invariant_fidelity(mesh.unitary(z_cal), U_ref)},
)
print(f"Late-10 fidelity: {result.summary['late10_fidelity']:.3f} ({result.summary['median_cpu_ms']:.2f} ms/win)")
```

### 2. Offline Probe Screening & Pivoted-QR Selection (Algorithm S1)

```python
import torch
from porttrack import ClementsMesh, greedy_qr_probe_selection, random_optical_probes, screen_probe_banks

mesh = ClementsMesh(n_modes=8)
z_ref = 0.4 * torch.randn(mesh.state_dim, dtype=torch.float64)
candidates = random_optical_probes(n_probes=40, n_modes=8, seed=42)

# Select K = 12 maximally informative probes from P = 40 candidates
per_probe_jacs = [mesh.jacobian(z_ref, candidates[i : i + 1]) for i in range(40)]
selected_idx = greedy_qr_probe_selection(per_probe_jacs, n_select=12)
best_probes = candidates[selected_idx]

# Rank competing probe layouts offline before deployment
step_var = torch.cat([torch.full((mesh.n_mzi,), 0.02**2), torch.full((mesh.n_mzi,), 0.10**2)]).double()
ranked = screen_probe_banks(
    {"QR-selected": mesh.jacobian(z_ref, best_probes), "First-12": mesh.jacobian(z_ref, candidates[:12])},
    sigma_obs=0.02,
    step_var=step_var,
)
```

### 3. Long-Horizon NIS Prediction-Residual Freezing & Fractional-Gain Control

```python
from porttrack import FractionalGainController, NISFreezeController, PortTracker

# Label-free Schmidt-Kalman theta-freeze for 320-1,000 window MZI runs (Fig. 6B, C)
nis_ctrl = NISFreezeController(
    freeze_slice=mesh.block_slices["theta"],
    nis_threshold=2.5,
    consecutive_limit=2,
    median_threshold=2.0,
)
tracker = PortTracker(mesh, prior, z_ref=z_ref, controller=nis_ctrl)

# Or damped fractional-gain control (gamma* = 0.5 for high-D Kerr PINs, Fig. 7F)
pin_ctrl = FractionalGainController(gain=0.5)
```

### 4. Four-Month IBM PCM Crossbar Tracking & Selective Refresh

```python
import numpy as np
import torch
from porttrack import (
    PCMCrossbar,
    PCMDriftWorld,
    PCMLikeDevice,
    PCMSelectiveRefreshController,
    pcm_log_timestamps,
    whitened_svd_ekf,
)

crossbar = PCMCrossbar(in_dim=16, hidden_dim=16, out_dim=10, device_model=PCMLikeDevice())
z_ref = (torch.randn(crossbar.state_dim, dtype=torch.float64) * 8.0).clamp(-22.0, 22.0)
probes = torch.randn(12, 16, dtype=torch.float64)
times = pcm_log_timestamps(20.0, 1.0e7, n_windows=30)

# Exact folded-normal MGF drift factors (Eq. 5) & selective write gate (1.5 sigma_prog)
a_phys, q_std = crossbar.build_physics_transition(z_ref, times[0], times[1])
sigma_prog = torch.from_numpy(crossbar.device_model.sigma_prog(np.abs(z_ref.numpy()))).double()
ctrl = PCMSelectiveRefreshController(sigma_prog=sigma_prog, threshold_sigma=1.5)

world = PCMDriftWorld(z_ref, crossbar.device_model, prog_noise=True, seed=0)
z_true = world.advance(float(times[1] - times[0]))
y_obs = crossbar.forward_probes(z_true, probes)
mu_pred = a_phys * z_ref
post = whitened_svd_ekf(
    crossbar.jacobian(mu_pred, probes),
    crossbar.forward_probes(mu_pred, probes),
    y_obs,
    crossbar.adc_sigma,
    mu_pred,
    q_std,
)
action = ctrl.compute_action(post, z_ref)
write_frac = world.apply_write(action.delta_u, write_mode="age_preserving", write_mask=~action.frozen_mask)
```

### 5. Label-Free Electronic Readout Refitting & Brownian-Bridge Delay

```python
from porttrack import ExponentialRidgeReadoutRefit, sample_brownian_bridge

# Compare against label-free affine readout refit under intra-window delay eta_lat = 0.50
refit = ExponentialRidgeReadoutRefit(in_dim=16, out_dim=10, ridge_alpha=0.5, forgetting_factor=0.85)
bridge = sample_brownian_bridge(drift_std=prior.process_std, step_total=drift[0], nodes=(0.0, 0.5, 1.0), seed=0)
```

See the runnable **small-scale synthetic mechanism demonstrations** in [`examples/`](examples/) (designed to verify the physical mechanisms in seconds on any laptop CPU; full 16-mode Fashion-MNIST and 11,088-parameter Dynamic PIN experiment drivers, checkpoints, and per-realization source data are archived in the Zenodo Review Archive — see [`REPRODUCE.md`](REPRODUCE.md)):
- [`examples/quickstart_cpu_demo.py`](examples/quickstart_cpu_demo.py) — `<5 s` optical MZI + PCM CPU mechanism demo
- [`examples/optical_two_block_vs_electronic.py`](examples/optical_two_block_vs_electronic.py) — 8-mode synthetic comparison of two-block EKF vs. scalar EKF vs. electronic refit under a unified 5-node Brownian-bridge delay protocol + offline probe screening
- [`examples/pcm_four_month_refresh.py`](examples/pcm_four_month_refresh.py) — 20-interval synthetic IBM PCM mechanism demo comparing ideal vs. age-preserving selective vs. clock-reset refresh vs. GDC

---

## Package Architecture

```text
Photonic_NN_Calibration/
├── pyproject.toml                       # PEP 621 package spec & `porttrack-demo` CLI
├── environment.yml / requirements.txt   # Reproducible Conda & pip environments
├── README.md / README_ZH.md             # English & Chinese documentation
├── REPRODUCE.md                         # Display-by-display manuscript reproduction guide
├── CITATION.cff / LICENSE               # Citation metadata & MIT License
├── assets/                              # Publication figure plates embedded in README
│   ├── fig1_overview.png
│   ├── fig5_efficiency_electronic.png
│   ├── fig6_stability_envelope.png
│   ├── fig7_highdim_decoupling.png
│   └── fig8_cross_substrate_pcm.png
├── data/foundry_priors/                 # Bundled 1,550 nm Lumerical varFDTD/MODE prior JSONs
├── src/porttrack/
│   ├── tracker.py                       # High-level PortTracker orchestrator (O(1) loop)
│   ├── cli.py                           # `porttrack-demo` standalone <5 s CPU CLI
│   ├── core/
│   │   ├── types.py                     # Typed dataclasses (PriorSpec, PosteriorState, ...)
│   │   ├── ekf.py                       # 64-bit whitened-SVD EKF, IEKF, NIS, Proposition 1 risk
│   │   ├── observability.py             # Eq. (12) eta_{perp,SNR}, probe screening, pivoted QR
│   │   ├── priors.py                    # FAB/MM/WEAK/two-block shaping & Eq. (10) recursion
│   │   └── controllers.py               # Unity/fractional gain, NIS freeze, phase-dom., PCM selective
│   ├── architectures/
│   │   ├── base.py                      # AnalogCircuit abstract interface
│   │   ├── clements.py                  # Clements MZI mesh (Eq. 1) + shot/read noise + drift
│   │   ├── reck.py                      # Reck triangular MZI mesh
│   │   ├── mrr_bank.py                  # Signed/unsigned Lorentzian MRR bank + thermal crosstalk (Eq. 2)
│   │   ├── pin_kerr.py                  # Kerr-nonlinear Photonic Integrated Network (Eq. 3)
│   │   └── pcm_crossbar.py              # IBM PCMLike & Hermes2 PCM crossbar + aging-clock simulator (Eq. 5)
│   └── baselines/
│       └── electronic_refit.py          # Label-free exponential-ridge refit + Brownian bridge
├── examples/                            # Self-contained CPU runnable scripts
├── scripts/reproduce_paper_benchmarks.py # Unified CPU benchmark & JSON summary exporter
└── tests/                               # pytest unit & end-to-end regression suite
```

---

## Reproducing the Manuscript

`porttrack` is the clean, lightweight **reference implementation** of the core tracking, observability, risk, and controller algorithms plus fast synthetic CPU mechanism demonstrations. Full manuscript multi-seed experiment scripts (including MF-VI, BD-VI, 15-layer 11,088-parameter Dynamic PIN motion generation, and black-box baselines), trained model checkpoints, Ansys Lumerical lookup tables, and machine-readable per-realization source-data records are archived on Zenodo (**DOI: [10.5281/zenodo.25213238](https://doi.org/10.5281/zenodo.25213238)**; restricted during peer review with a private reviewer link provided in the manuscript and cover letter, public under CC BY 4.0 upon acceptance).

For the exact display-by-display mapping of **Figures 1–8**, **Tables 1–2**, **Supplementary Figures S1–S8**, **Tables S1–S52**, and **Algorithms S1–S5**, see **[`REPRODUCE.md`](REPRODUCE.md)**.

Quick CPU verification of core reference primitives and mechanism demos:

```bash
python scripts/reproduce_paper_benchmarks.py --suite all --out outputs/cpu_verification.json
```

### Publicly Reused External Data & Models
- **IBM `aihwkit` PCM models** (commit `86681d9`): `PCMLikeNoiseModel` and `HermesNoiseModel` (coefficients built into `porttrack.architectures.pcm_crossbar`).
- **SiEPIC/openEBL-2024-10**: Open 220-nm SOI EBL probe-station spectra used to validate foundry tolerance spreads.
- **Dacha et al. (2025)** (`doi:10.5281/zenodo.17144471`, CC BY 4.0): 24-hour free-running silicon-nitride microresonator drift trace.
- **Benchmarks**: MNIST, Fashion-MNIST, and MSR-Action3D.

---

## Citation

If you use `porttrack` or the benchmark protocols in your research, please cite:

```bibtex
@article{feng2026porttrack,
  title   = {Physics-informed sparse tracking of drifting analog neural networks},
  author  = {Feng, Fan and Prilepsky, Jaroslaw E. and Freire, Pedro and Turitsyn, Sergei K.},
  journal = {Science Advances},
  year    = {2026},
  note    = {Manuscript submitted; code at https://github.com/HuggingPhotonic/Photonic\_NN\_Calibration}
}
```

## License

- **Code**: Released under the [MIT License](LICENSE).
- **Precomputed foundry prior summaries, checkpoints, and source-data archives**: Deposited at Zenodo ([10.5281/zenodo.25213238](https://doi.org/10.5281/zenodo.25213238), released publicly under CC BY 4.0 upon acceptance).

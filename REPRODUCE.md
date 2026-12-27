# REPRODUCE.md: Display-by-Display Manuscript Reproduction Guide

This guide defines the scope of the public `porttrack` reference package (v1.0.2) and maps every main figure (**Figures 1 to 4**), main table (**Table 1**), Supporting Information figure (**Figures S1 to S7**), Supporting Information table (**Tables S1 and S2**), algorithm (**Algorithm S1**), and main-text equation (**Equations 1 to 6**) in *Photonic Neural Network Calibration from Sparse Measurements* to its code and archived data sources.

---

## 1. Three-Tier Reproducibility Scope

To keep the public GitHub repository lightweight and runnable on any laptop CPU while maintaining full auditability for peer review, artifacts are organized into three tiers:

| Tier | Contents | Where Hosted | Runtime / Hardware |
|---|---|---|---|
| **Tier 1: Reference Library (`porttrack`)** | Architecture-agnostic 64-bit whitened-SVD EKF (`D >= d` and `D < d`), damped IEKF, pre-deployment observability $\eta(G)$ (Equation 6), one-step excess-risk decomposition (Equation S4), 64-bit column-pivoted QR probe selection, NIS $\theta$-freeze and block observability-weighted reduced-$\theta$ actuation controllers, photonic circuit forward models (Clements, Reck, MRR, Kerr PIN), and exponentially weighted affine ridge electronic refitting with Brownian-bridge latency | This GitHub repository (`src/porttrack/`) | CPU, milliseconds per step |
| **Tier 2: Small-Scale CPU Mechanism Demos** | Self-contained synthetic demonstrations reproducing the core physical mechanisms (8-mode Clements FAB vs. MM vs. WEAK, 8-mode two-block vs. scalar vs. electronic refitting under Brownian-bridge delay, excess-risk decomposition, and NIS $\theta$-freeze trigger) | This GitHub repository (`porttrack-demo`, `examples/`, `scripts/reproduce_paper_benchmarks.py`) | Laptop CPU, <10 s total, zero downloads |
| **Tier 3: Full Manuscript Benchmarks and Source Data** | Full multi-seed experiment drivers (including MF-VI, BD-VI, 15-cluster 11,088-parameter Dynamic PIN iterative 3D motion refinement, 768-trajectory probe-budget and six-condition correlated-drift suites, startup passive-coupler fitting, and model-free SPSA/CMA-ES/GP-BO comparators), trained model checkpoints, Ansys Lumerical varFDTD/EME lookup tables, and machine-readable per-realization JSON/CSV records producing every main and Supporting Information number | **Supporting Research Data Package** (available from the corresponding author upon request during peer review; permanent DOI archive under CC BY 4.0 upon acceptance) | Multi-core CPU / GPU workstation |

---

## 2. Fast CPU Verification (Tiers 1 and 2, <10 s on Any Laptop)

```bash
# 1. Install package and test tools
pip install -e ".[viz,dev]"

# 2. Run unit and regression tests (whitened-SVD EKF vs. Cholesky for D>=d and D<d,
#    NIS identity, excess-risk split, Eq. 6 observability, NIS freeze vs. reduced-theta
#    projection controllers, hardware circuit models, end-to-end rollout)
pytest -v

# 3. Standalone <5 s CPU demonstration
porttrack-demo --mode optical

# 4. Mechanism demo: Brownian-bridge delay comparison (8-mode synthetic optical vs. electronic)
python examples/optical_two_block_vs_electronic.py

# 5. Export structured JSON verification (optical tracking, excess risk, triggered NIS freeze)
python scripts/reproduce_paper_benchmarks.py --suite all --out outputs/cpu_verification.json
```

---

## 3. Mapping of Equations, Algorithm S1, and Reference Modules

| Manuscript Component | Location in Paper | Public `porttrack` Module | Full Multi-Seed Implementation (Supporting Package) |
|---|---|---|---|
| **Equations 1 to 5** (MZI readout, observation model, EKF update, feedback law, state propagation) | Methods 4.1 and 4.2 | `porttrack.core.ekf.whitened_svd_ekf`, `porttrack.tracker.PortTracker` | `02_drivers_and_analysis/` (diagonal marginal variance recursion on Clements-16 / MRR-1024; exact covariance-form diagonal at underdetermined $K=10$; $0.8\times$ diagonal contraction on 11,088-D PIN) |
| **Equation 6** (Unified unresolved drift share $\eta(G)$ for $G \in \{I, G_T\}$) | Methods 4.3 | `porttrack.core.observability.compute_observability` | `02_drivers_and_analysis/` |
| **Equations S1 and S2** (MZI cell matrix and dual-bank MRR crosstalk / Lorentzian model) | Supporting Information S1.1 | `porttrack.architectures.{clements,reck,mrr_bank}` | `02_drivers_and_analysis/` |
| **Equation S3** (64-bit whitened-SVD EKF update and NIS identity) | Supporting Information S2.1 | `porttrack.core.ekf.whitened_svd_ekf` | `02_drivers_and_analysis/` |
| **Equation S4** (One-step excess control risk decomposition) | Supporting Information S2.2 | `porttrack.core.ekf.compute_excess_control_risk` | `02_drivers_and_analysis/` |
| **Equation S5** (Exponentially weighted affine electronic readout ridge objective) | Supporting Information S4 | `porttrack.baselines.ExponentialRidgeReadoutRefit` | `02_drivers_and_analysis/` |
| **Algorithm S1** (Unified physics-informed external-port calibration loop) | Supporting Information S3 | `porttrack.tracker.PortTracker` (`step`, `rollout`) | Per-architecture drivers in `02_drivers_and_analysis/` (1-step SVD-EKF, 1-/3-step IEKF, 5-step matrix-free CG-GN-IEKF, MF-VI, BD-VI) |
| **Offline 64-bit pivoted-QR probe selection and screening** | Methods 4.2 and 4.3; Algorithm S1 | `porttrack.core.observability.{greedy_qr_probe_selection,screen_probe_banks}` | `02_drivers_and_analysis/` (500 random unit-norm complex candidates projected onto the 95% task-gradient basis; reference-Jacobian nested subsets $S_{10}\subset S_{20}\subset S_{46}$) |
| **NIS $\theta$-freeze controller** | Methods 4.3; Figure 4D; Algorithm S1 | `porttrack.core.controllers.NISFreezeController` (`freeze_state_estimate=True`) | Consecutive-window ($\tau_\mathrm{NIS} = 3$ matched, $\tau_\mathrm{NIS} = 2$ isotropic and wafer-based foundry prior) and 5-window sliding-median ($> 2.0$) arms |
| **Reduced-$\theta$ actuation** | Methods 4.3; Figure 4D; Algorithm S1 | `porttrack.core.controllers.PhaseDominatedController` (`freeze_state_estimate=False`) | Joint $(\theta, \varphi)$ estimation with block observability-weighted projection ($\tau_\theta = 100$, $\tau_\varphi = 0.1$) |
| **Label-free electronic readout refitting and Brownian-bridge delay** | Methods 4.4; Figure 2A,C; Supporting Information S4 | `porttrack.baselines.{ExponentialRidgeReadoutRefit,sample_brownian_bridge}` | Exponentially weighted ridge regression toward pretrained readout $\Theta_\mathrm{ref}$ using stored reference outputs with 6-node Brownian-bridge integration ($\tau \in \{0, 0.083, 0.25, 0.50, 0.75, 1\}$) |

---

## 4. Display-by-Display Provenance Map (Main and Supporting Information)

### Main Manuscript Displays (Figures 1 to 4 and Table 1)

| Display | Scientific Content | Public `porttrack` Module(s) | Full Quantitative Source Data and Scripts (Supporting Package) |
|---|---|---|---|
| **Figure 1** | Four-stage recursive tracking loop (A), 220-nm SOI foundry lookup prior (B), nested probe-budget sweep $K=10, 20, 46$ on Fashion-MNIST (C), uncorrected MNIST drift degradation (D), and thermal detuning curves (E) | `tracker`, `core.{priors,ekf}`, `architectures.{clements,mrr_bank}` | `01_checkpoints_and_luts/`, `03_per_seed_results_and_tables/`, `04_source_data_figures/fig1/` |
| **Figure 2** | Matched 46-input optical retuning vs. electronic readout refitting reversal at $r_Q=19.04$ (A), singular-mode excitation spectra (B), six-regime anisotropic/isotropic/correlated drift stress test (C), and 15-layout pre-deployment probe screening ($\rho = +0.90$, D) | `core.{ekf,observability}`, `baselines.{ExponentialRidgeReadoutRefit,sample_brownian_bridge}` | `03_per_seed_results_and_tables/`, `04_source_data_figures/fig2/` |
| **Figure 3** | 15-layer, 11,088-parameter Dynamic PIN motion-refinement network (A), persistent half-gain MPJPE across 15 independent drift realizations (B, zero simulated compute latency), local state vs. task visibility (C), paired trajectory heatmaps (D), MZI vs. Kerr distance decomposition (E), and within-window $B=0$ benchmark (F) | `architectures.pin_kerr`, `core.controllers.FractionalGainController`, `core.observability` | `02_drivers_and_analysis/` (`x4_closed_loop_disjoint.py`, `l1_pin_motion.py`), `03_per_seed_results_and_tables/`, `04_source_data_figures/fig3/` |
| **Figure 4** | Initial static phase-offset retention bounds (A), forward-model mismatch tolerances and 3.2-s startup coupler fit (B), $M = 1, 10, 100$ Kaplan–Meier lock survival and exact tangent-linearized control (C), 320-/1,000-window NIS $\theta$-freezing vs. reduced-$\theta$ actuation (D), and single-window CPU solve times vs. measured phase correlation time $\tau = 1.77\text{ s}$ (E) | `core.controllers.{NISFreezeController,PhaseDominatedController}`, `architectures.clements` | `03_per_seed_results_and_tables/`, `04_source_data_figures/fig4/` |
| **Table 1** | Practical calibration playbook mapping deployment scenarios, estimators, compensation routes, freezing/attenuation rules, and operating boundaries | `core.{observability,controllers,priors}` | Synthesized from `03_per_seed_results_and_tables/` |

### Supporting Information Displays (Figures S1 to S7 and Tables S1 to S2)

| Display | Scientific Content | Supporting Package Path |
|---|---|---|
| **Table S1** | Circuit inventory, single-window drift visibility, drift parameters, initial prior widths, and median CPU solve times across all four photonic circuit families | `03_per_seed_results_and_tables/` |
| **Table S2** | Consolidated paired contrasts, BCa 95% CIs, Holm-adjusted $p_\mathrm{H}$, probe-budget/correlated-drift results, Dynamic PIN 15-cluster replication & paired $B=I$ vs. $B=0$ controls, and long-horizon lock counts | `03_per_seed_results_and_tables/` |
| **Figure S1** | Coupled-mode TE$_0$ leakage simulation (A), passive-coupler Jacobian rotation $\Delta\theta_J$ (B), and 20-joint MSR-Action3D skeleton progression (C) | `04_source_data_figures/figs1/` |
| **Figure S2** | Cross-architecture 50-window recovery across four photonic platforms (A), 24-h SiN microresonator drift replay on MRR-1024 (B), and 16-task paired contrasts (C–F) | `04_source_data_figures/figs2/` |
| **Figure S3** | Unresolved state vs. task drift map (A), pooled mixed- vs. uniform-device contrasts (B), causal isotropic-drift swap (C, D), and checked BD-VI memory decomposition (E) | `04_source_data_figures/figs3/` |
| **Figure S4** | Free-running interferometer drift trace and $1/f^2$ PSD (A, B) and 16- to 25-mode mesh scaling (C, D) | `04_source_data_figures/figs4/` |
| **Figure S5** | Phase-invariant unitary fidelity across anisotropy (A), 8-mode open-loop low-SNR phase residuals and VI convergence (B, C), coupler-width robustness (D), and Dynamic PIN ST-GCN FID / diversity curves (E) | `04_source_data_figures/figs5/` |
| **Figure S6** | Checked BD-VI cross-window covariance retention ablation (A), SiEPIC/openEBL-2024-10 wafer coupler and phase-spread validation (B), direct-EKF drift anisotropy sweep $r_Q \in [1, 19]$ (C), and $r_Q = 19$ trajectories including online two-block adaptation (D) | `04_source_data_figures/figs6/` |
| **Figure S7** | Proposed eight-mode silicon-photonic chip-in-the-loop validation bench and end-to-end single-window latency budget | `04_source_data_figures/figs7/` |

---

## 5. External Datasets, Third-Party Restrictions, and Compute Notes

| Resource | License / Access | Usage in Manuscript |
|---|---|---|
| **Foundry prior summaries** | CC BY 4.0 (`data/foundry_priors/` in GitHub; full Lumerical LUTs and samples in Supporting Package) | MZI coupler ($\sigma_\theta = 0.095\text{ rad}$), wrapped phase ($\sigma_\varphi = \pi/\sqrt{3} \approx 1.81\text{ rad}$), and MRR detuning ($\sigma_{\Delta\lambda} \approx 1.74\text{ nm}$) |
| **SiEPIC/openEBL-2024-10** | Open silicon-photonic wafer probe-station spectra | Empirical validation of 220-nm SOI fabrication dispersion (Figure S6B, SI S1.2) |
| **Dacha et al. (2025)** | CC BY 4.0 (`doi:10.5281/zenodo.17144471`) | 24-hour free-running SiN microresonator drift replay on MRR-1024 (Figure S2B) |
| **Elmas et al. (2025)** | *Appl. Opt.* 64, 3995 (**third-party, not redistributed**; available from those authors on reasonable request) | Free-running MZI volatility ($0.15\text{--}0.25\text{ rad}\,\text{s}^{-1/2}$, median $\tau = 1.77\text{ s}$; Figure 4E, Figure S4A,B) |
| **MNIST / Fashion-MNIST / MSR-Action3D** | Public ML benchmarks | Classification, 16-to-784 reconstruction, and 200-frame iterative 3D human motion refinement |

### Compute Budget and Single-Window Reproducibility Note
- **Laptop CPU (Tiers 1 and 2)**: All `porttrack` unit tests (`pytest`), `porttrack-demo`, and `examples/` run in <10 s on any CPU.
- **Workstation / Cluster (Tier 3)**: Multi-seed BD-VI / MF-VI runs and 50-window 11,088-parameter Dynamic PIN rollouts (171 s median, range 73–295 s/window on 8-thread AMD EPYC CPUs; simulated without inter-window compute-delay penalty) are stored with full per-realization JSON/NPZ outputs in Tier 3 so every reported statistic can be verified directly without weeks of compute.
- **Exact single-window Dynamic PIN verification**: Closed-loop Dynamic PIN probes are sampled strictly from MSR-Action3D sequence files disjoint from the held-out evaluation sequence (subject 10, episode 1; 952, 748, and 528 eight-frame contexts for High wave, Forward punch, and Side kick; zero overlap across 36,000 primary and 60,000 earlier draws). All MPJPE values use Yan et al.'s normalized $[0, 1]$ 3D pose coordinates (where human body height spans $\sim 0.38\text{--}0.41$ units). Because floating-point rounding and thread-reduction differences across CPU architectures are plausible contributors to up to 0.0767 single-trajectory late-10 MPJPE differences in identical-configuration reruns (while cohort means agreed within −0.0044, $p=0.75$), conclusions rely on cluster-level statistics across the 15 independent drift realizations, preserved in full in Tier 3.

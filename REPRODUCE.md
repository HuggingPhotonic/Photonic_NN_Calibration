# REPRODUCE.md — Display-by-Display Manuscript Reproduction Guide

This guide defines the exact scope of the public `porttrack` reference package and maps every main figure (**Figs. 1–8**), main table (**Tables 1–2**), supplementary figure (**Figs. S1–S8**), supplementary table (**Tables S1–S52**), and algorithm (**Algorithms S1–S5**) in *Physics-informed sparse tracking of drifting analog neural networks* to its code and data sources.

---

## 1. Three-Tier Reproducibility Scope

To keep the public GitHub repository lightweight (~2.3 MB) and immediately runnable on any CPU while maintaining full auditability for peer review, artifacts are organized into three explicit tiers:

| Tier | Contents | Where Hosted | Runtime / Hardware |
|---|---|---|---|
| **Tier 1 — Reference Library (`porttrack`)** | Architecture-agnostic 64-bit whitened-SVD EKF (`D >= d` and `D < d`), damped IEKF, exact Eq. (12) observability $\eta_{\perp,\mathrm{SNR}}$, Proposition 1 excess-risk decomposition, 64-bit pivoted-QR probe selection, Schmidt–Kalman NIS $\theta$-freeze vs. phase-dominated actuation, PCM selective refresh, 5 circuit forward models, and exponential-ridge electronic refitting + Brownian bridge | This GitHub repository (`src/porttrack/`) | CPU, milliseconds per step |
| **Tier 2 — Small-Scale CPU Mechanism Demos** | Self-contained synthetic demonstrations reproducing the qualitative mechanisms (Clements-8 FAB vs. MM vs. WEAK, 8-mode two-block vs. scalar vs. electronic refit under unified Brownian-bridge delay, 20-interval IBM PCM selective refresh vs. clock reset, Proposition 1 split, and Schmidt–Kalman NIS freeze trigger) | This GitHub repository (`porttrack-demo`, `examples/`, `scripts/reproduce_paper_benchmarks.py`) | Laptop CPU, <10 s total, zero downloads |
| **Tier 3 — Full Manuscript Benchmarks & Source Data** | Full multi-seed experiment drivers (including MF-VI, BD-VI, 15-layer 11,088-parameter Dynamic PIN motion generation, and black-box SPSA/CMA-ES/GP-BO baselines), trained model checkpoints, Ansys Lumerical varFDTD/MODE lookup tables, and machine-readable per-realization JSON records producing every exact table/figure number (e.g., Tables S1–S52) | **Zenodo Archive** ([10.5281/zenodo.25213238](https://doi.org/10.5281/zenodo.25213238); restricted during peer review via private link in the manuscript/cover letter; public CC BY 4.0 upon acceptance) | Multi-core CPU / GPU workstation |

---

## 2. Fast CPU Verification (Tiers 1 & 2, <10 s on Any Laptop)

```bash
# 1. Install package + test tools
pip install -e ".[viz,dev]"

# 2. Run unit & regression tests (EKF == Cholesky for D>=d & D<d, NIS identity,
#    Proposition 1 risk split, Eq. 12 observability, Schmidt-Kalman vs. phase-dominated
#    controllers, 5 hardware circuit models, end-to-end rollout)
pytest -v

# 3. Standalone <5 s CPU demonstration (8-mode Clements MZI + 832-cell IBM PCM)
porttrack-demo --mode all

# 4. Mechanism demo: unified Brownian-bridge delay comparison (8-mode synthetic)
python examples/optical_two_block_vs_electronic.py

# 5. Mechanism demo: 4-month IBM PCM selective refresh vs. clock reset (synthetic)
python examples/pcm_four_month_refresh.py

# 6. Export structured JSON verification (optical, PCM, Proposition 1, triggered NIS freeze)
python scripts/reproduce_paper_benchmarks.py --suite all --out outputs/cpu_verification.json
```

---

## 3. Exact Mapping of Supplementary Algorithms S1–S5

Each algorithm in Supplementary Text Section S8 (`_supp_body_sciadv.tex`) maps as follows:

| Manuscript Algorithm | Exact Title in Supplementary Materials | Public `porttrack` Reference Implementation | Full Manuscript Multi-Seed Code (Zenodo Review Archive) |
|---|---|---|---|
| **Algorithm S1** | Closed-loop deployment calibration over a deployment horizon of $W$ windows | `porttrack.tracker.PortTracker` (`step`, `rollout`) | `experiment_code/src/tasks/utils/window_loop.py` & per-round runners |
| **Algorithm S2** | Variational inference with mean-field Gaussian posterior (smooth regime) | *Full variational solvers archived in Tier 3* | `experiment_code/src/inference/vi.py` (MF-VI) & `vi_structured.py` (BD-VI) |
| **Algorithm S3** | Five-step Hessian-free Gauss–Newton iterated extended Kalman filter (IEKF, no backward smoothing across windows, with Levenberg–Marquardt damping) | Dense damped IEKF reference: `porttrack.core.ekf.iterated_ekf` | 11,088-D matrix-free CG-GN-IEKF: `experiment_code/src/tasks/generation/pin_motion_calibrator.py` |
| **Algorithm S4** | Bayesian shrinkage state-feedback control law | `porttrack.core.controllers.{UnityGainController,FractionalGainController}` | `experiment_code/src/calibrator/base.py` & per-architecture pilots |
| **Algorithm S5** | Greedy Fisher-information adaptive probe selection (plus one-time 64-bit pivoted-QR task-gradient probe bank) | Offline pivoted-QR & probe screening: `porttrack.core.observability.{greedy_qr_probe_selection,screen_probe_banks}` | Adaptive A-optimal probe selector: `experiment_code/src/probes/adaptive.py` |

### Additional Reference Primitives in `porttrack` (Methods & Sections S10–S12)

| Manuscript Component | Public `porttrack` Module | Role |
|---|---|---|
| **64-bit whitened-SVD 1-step EKF** (complementary-projector variance for $D \ge d$ and $D < d$) | `porttrack.core.ekf.whitened_svd_ekf` | Sub-second Clements-16 (62.6–150 ms) and IBM PCM (3.6 ms) solver |
| **Proposition 1 excess control risk decomposition** | `porttrack.core.ekf.compute_excess_control_risk` | Separates first-moment loss vs. second-moment Kalman-gain coupling |
| **Threshold-free boundary observability $\eta_{\perp,\mathrm{SNR}}$** (Eq. 12) | `porttrack.core.observability.compute_observability` | Computes $d_\mathrm{eff}$, $\eta_{\perp,\mathrm{SNR}}$, block shares, and $\eta_{\perp,\mathrm{task}}^\mathrm{SNR}$ |
| **Schmidt–Kalman NIS $\theta$-freezing** (Fig. 6B,C; Table S43C) | `porttrack.core.controllers.NISFreezeController` (`freeze_state_estimate=True`) | Freezes both $\theta$ state-estimate updates and $\theta$ actuation once NIS triggers |
| **Phase-dominated actuation** (Fig. 6B / AS Fig. 5B; `OBS_PROJ_PHI_T100`) | `porttrack.core.controllers.PhaseDominatedController` (`freeze_state_estimate=False`) | Retains $\theta$ and $\varphi$ in joint state estimation while applying block observability-weighted projection ($\tau_\theta = 100$, $\tau_\varphi = 0.1$) |
| **PCM noise-gated selective refresh** (Fig. 8F; Table S47) | `porttrack.core.controllers.PCMSelectiveRefreshController` + `PCMDriftWorld` | Gates writes by $|\hat{\delta}_j| > 1.5\sigma_\mathrm{prog}$; simulates retained vs. reset aging clocks |
| **Label-free electronic readout refit + Brownian-bridge latency** (Fig. 5C; Tables S48–S52) | `porttrack.baselines.{ExponentialRidgeReadoutRefit,sample_brownian_bridge}` | Exponentially weighted affine ridge refit and exact intra-window delay bridge |

---

## 4. Display-by-Display Provenance Map (Figs. 1–8 & Tables 1–2)

| Display | Scientific Content | Public `porttrack` Mechanism Module(s) | Full Quantitative Source Data & Scripts (Zenodo Review Archive) |
|---|---|---|---|
| **Fig. 1** | Closed-loop pipeline, foundry prior ($\sigma_\theta = 0.095\text{ rad}, \sigma_\varphi = \pi/\sqrt{3}$), posterior geometry, dual-substrate headline | `tracker`, `core.{priors,ekf}`, `architectures.{clements,pcm_crossbar}` | `foundry_priors/`, `source_data/fair_2block_q/`, `source_data/pcm_e5/` |
| **Fig. 2** | Foundry Monte Carlo validation vs. SiEPIC/openEBL-2024-10 ($1{,}520$ TE traces); thermal drift & IBM PCM power-law modeling | `core.priors.load_foundry_prior_summary`, `architectures.pcm_crossbar` | `foundry_priors/` (Lumerical varFDTD/MODE tables & samples), IBM `aihwkit` `86681d9` |
| **Fig. 3** | Cross-architecture 50-window recovery across Clements-16, Reck-16, MRR-1024 (+ 24-h SiN replay), and Compact PIN | `architectures.{clements,reck,mrr_bank,pin_kerr}`, `core.ekf.iterated_ekf` | `experiment_code/src/inference/{vi,vi_structured}.py`, `checkpoints/`, Dacha et al. 24-h SiN trace |
| **Fig. 4** | Boundary observability $\eta_{\perp,\mathrm{SNR}}$, task vs. state sensitivity, and FAB–MM subspace alignment controls | `core.observability.compute_observability`, `core.ekf.compute_excess_control_risk` | `source_data/expB_stabilization/` & archival alignment records |
| **Fig. 5** | Probe-budget ($K$) scaling, CPU timing vs. $\tau \approx 1.8\text{ s}$, and label-free physical write-back vs. electronic readout refit under latency | `core.ekf.whitened_svd_ekf`, `baselines.{ExponentialRidgeReadoutRefit,sample_brownian_bridge}` | `source_data/phase2_elec_latency/` (Tables S48–S50), `source_data/phase2b_taskdist_elec/` (Tables S51–S52), `source_data/expB_stabilization/` (Table S46C) |
| **Fig. 6** | Static phase offset tolerance, 320/1,000-window lock loss, NIS $\theta$-freeze, phase-dominated actuation, forward mismatch + startup port calibration | `core.controllers.{NISFreezeController,PhaseDominatedController}`, `architectures.clements` | `source_data/expB_stabilization/` (Table S46A), `source_data/supp4_calib_pcm_grid_snr/`, `source_data/fair_2block_q/` (Table S43C) |
| **Fig. 7** | 11,088-parameter Dynamic PIN 3D motion generation: task recovery (−48.9% MPJPE) decoupled from full-state error ($1.05\times\text{–}1.23\times$) | `architectures.pin_kerr`, `core.controllers.FractionalGainController` | `experiment_code/src/tasks/generation/pin_motion_*.py`, `source_data/phase1_pin_pcm/` (Table S40B) |
| **Fig. 8** | Optical anisotropy ($r_Q \in [1\times, 19\times]$), 15-layout probe screening ($\rho = +0.90$), coupler sensitivity, and 4-month IBM PCM selective refresh vs. clock reset | `core.observability.screen_probe_banks`, `architectures.pcm_crossbar.PCMDriftWorld`, `core.controllers.PCMSelectiveRefreshController` | `source_data/fair_2block_q/` (Table S43), `source_data/pcm_e5/` (Tables S31–S33), `source_data/phase1_pin_pcm/` (Table S47, $n=24$ 7-node time-weighted accuracy) |
| **Table 1** | Hardware inventory, observability, runtime, and headline outcomes across all 5 architectures | All `porttrack` modules | Synthesized across all Review Archive suites (Tables S1–S52) |
| **Table 2** | Computable pre-deployment diagnostics, empirical operating boundaries, and control rules | `core.{observability,controllers,priors}` | Synthesized from Tables S33–S52 in the Review Archive |

---

## 5. External Datasets, Third-Party Restrictions & Compute Budget

| Resource | License / Access | Usage in Manuscript |
|---|---|---|
| **Foundry prior summaries** | CC BY 4.0 (`data/foundry_priors/` in GitHub; full LUTs & samples in Review Archive) | Eq. (6) MZI coupler ($\sigma_\theta = 0.0953\text{ rad}$), wrapped phase ($\sigma_\varphi = \pi/\sqrt{3}$), MRR detuning ($\sigma_{\Delta\lambda} \approx 1.74\text{ nm}$) |
| **IBM `aihwkit` PCM models** | Apache 2.0 (commit `86681d9`, coefficients in `pcm_crossbar.py`) | Mushroom (`PCMLikeDevice`) and two-device (`Hermes2Device`) power-law drift + $1/f$ noise |
| **SiEPIC/openEBL-2024-10** | Open silicon-photonic wafer probe-station spectra | Empirical validation of 220-nm SOI fabrication dispersion (Fig. 2, Table S28) |
| **Dacha et al. (2025)** | CC BY 4.0 (`doi:10.5281/zenodo.17144471`) | 24-hour free-running SiN microresonator drift replay on MRR-1024 (Fig. 3B, Table S26) |
| **Elmas et al. (2025)** | *Appl. Opt.* 64, 3995 (**third-party — not redistributed**, available from those authors on reasonable request) | Free-running MZI volatility ($0.15\text{–}0.25\text{ rad}\,\text{s}^{-1/2}$, $\tau \approx 1.77\text{ s}$) |
| **MNIST / Fashion-MNIST / MSR-Action3D** | Public ML benchmarks | Classification, 784-px reconstruction, and 120-frame 3D skeleton generation |

- **Laptop CPU (Tier 1 & 2)**: All unit tests (`pytest`), `porttrack-demo`, and `examples/` run in <10 s total on any modern CPU.
- **Workstation / Cluster (Tier 3)**: Full multi-seed BD-VI / MF-VI sweeps and 50-window 11,088-parameter Dynamic PIN rollouts (151–171 s/window on 8-thread CPU) are archived with precomputed per-realization outputs and analysis scripts in the Zenodo Review Archive so reviewers can verify every statistic without re-running weeks of compute.

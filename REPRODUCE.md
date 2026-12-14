# REPRODUCE.md — Display-by-Display Manuscript Reproduction Guide

This guide maps every main figure (**Figs. 1–8**), main table (**Tables 1–2**), supplementary figure (**Figs. S1–S8**), supplementary table (**Tables S1–S52**), and algorithm (**Algorithms S1–S5**) in *Physics-informed sparse tracking of drifting analog neural networks* to the corresponding `porttrack` modules, standalone CPU demonstrations, external measured datasets, and full multi-seed experimental protocols.

---

## 1. Fast CPU Verification (<10 s on Any Laptop)

Every core mathematical identity and cross-substrate mechanism can be verified on a standard CPU with zero external downloads:

```bash
# 1. Install package + test tools
pip install -e ".[viz,dev]"

# 2. Run full unit & regression test suite (EKF == Cholesky for D>=d & D<d,
#    NIS identity, Proposition 1 risk split, Eq. 12 observability, 5 hardware models)
pytest

# 3. Standalone <5 s CPU demonstration (8-mode Clements MZI + 832-cell IBM PCM)
porttrack-demo --mode all

# 4. Electronic readout refit vs. two-block EKF under half-window latency + probe screening
python examples/optical_two_block_vs_electronic.py

# 5. Four-month IBM PCM crossbar refresh: ideal vs. age-preserving selective vs. reset clock
python examples/pcm_four_month_refresh.py

# 6. Export structured JSON summary of core CPU verification suites
python scripts/reproduce_paper_benchmarks.py --suite all --out outputs/cpu_verification.json
```

---

## 2. Main Figures & Tables Provenance Map

| Display | Scientific Content | Core `porttrack` Module(s) | Full Paper Protocol & Cohort |
|---|---|---|---|
| **Fig. 1** | Closed-loop pipeline, foundry prior ($\sigma_\theta = 0.095\text{ rad}, \sigma_\varphi = \pi/\sqrt{3}$), posterior geometry, dual-substrate headline | `porttrack.tracker`, `core.priors`, `core.ekf`, `architectures.clements`, `architectures.pcm_crossbar` | Clements-16 ($n=12$, $19.04\times$); IBM PCM ($n=12$, $20\text{ s}\text{–}10^7\text{ s}$); `data/foundry_priors/*.json` |
| **Fig. 2** | Foundry Monte Carlo validation vs. SiEPIC/openEBL-2024-10 spectra ($1{,}520$ TE traces); thermal drift & PCM power-law modeling | `core.priors.load_foundry_prior_summary`, `architectures.pcm_crossbar` | SiEPIC/openEBL-2024-10 (36 DC, 102 MZI, 73 replicates); Elmas et al. (2025) $\tau \approx 1.77\text{ s}$; IBM `aihwkit` `86681d9` |
| **Fig. 3** | Cross-architecture 50-window recovery across Clements-16, Reck-16, MRR-1024 (+ 24-h SiN replay), and Compact PIN | `architectures.{clements,reck,mrr_bank,pin_kerr}`, `core.ekf.iterated_ekf` | 16 architecture $\times$ task $\times$ dataset cells ($n=12$, MNIST & Fashion-MNIST); Dacha et al. (2025) 24-h SiN trace |
| **Fig. 4** | Boundary observability $\eta_{\perp,\mathrm{SNR}}$, task vs. state sensitivity, and FAB–MM subspace alignment controls | `core.observability.compute_observability`, `core.ekf.compute_excess_control_risk` | Eq. (12) + Proposition 1 + Theorem 1 + isotropic-swap negative controls ($n=12$) |
| **Fig. 5** | Probe-budget ($K$) scaling, 8-thread CPU timing vs. $\tau \approx 1.8\text{ s}$, and label-free physical write-back vs. electronic readout refit under latency | `core.ekf.whitened_svd_ekf`, `baselines.ExponentialRidgeReadoutRefit`, `baselines.sample_brownian_bridge` | Two disjoint $n=24$ fresh-realization cohorts (Tables S48–S52; fixed probes vs. fixed/refreshed unlabeled images; $\eta_\mathrm{lat}\in[0,0.75]$); plus 2,500-label/win logistic control ($n=12$, Table S46C) |
| **Fig. 6** | Static phase offset tolerance, 320/1,000-window lock loss, NIS $\theta$-freezing, phase-dominated actuation, static mismatch + startup port calibration | `core.controllers.{NISFreezeController,PhaseDominatedController}`, `architectures.clements` | 320- and 1,000-window Brownian & AR(1) suites ($n=12$, Tables S43C, S44B, S46A); splitter/crosstalk/loss sweeps + startup port fit |
| **Fig. 7** | 11,088-parameter Dynamic PIN 3D motion generation: task recovery (−48.9% MPJPE) decoupled from full-state error (1.05×–1.23×) | `architectures.pin_kerr`, `core.controllers.FractionalGainController` | MSR-Action3D (3 actions $\times$ 5 fresh independent drift realizations = 15 trajectories; pooled $n=30$; $\gamma^\ast = 0.5$; Table S40B) |
| **Fig. 8** | Optical drift anisotropy ($r_Q \in [1\times, 19\times]$), 15-layout probe screening ($\rho = +0.90$), coupler-width stability, and 4-month IBM PCM selective refresh vs. aging-clock reset | `core.observability.screen_probe_banks`, `architectures.pcm_crossbar.PCMDriftWorld`, `core.controllers.PCMSelectiveRefreshController` | Equal-budget 16-cand. optical anisotropy ($n=12$, Table S43); 15 probe layouts ($n=12$); $n=24$ fresh PCM selective-refresh realizations scored by 7-node physical time-weighted accuracy (Table S47) |
| **Table 1** | Hardware inventory, observability, runtime, and headline outcomes across all 5 architectures | All `porttrack` modules | Synthesized from Tables S1–S52 (see `README.md` Table 1) |
| **Table 2** | Computable pre-deployment diagnostics, empirical operating boundaries, and control rules | `core.{observability,controllers,priors}` | Synthesized from Tables S33–S52 (see `README.md` Table 5) |

---

## 3. Algorithms S1–S5 Implementation Mapping

| Manuscript Algorithm | Description | Location in `porttrack` |
|---|---|---|
| **Algorithm S1** | 64-bit column-pivoted greedy QR unlabeled probe selection | `porttrack.core.observability.greedy_qr_probe_selection` |
| **Algorithm S2** | Closed-loop Bayesian port tracking (`observe -> infer -> actuate -> predict`) | `porttrack.tracker.PortTracker` |
| **Algorithm S3** | 64-bit whitened-SVD one-step EKF with complementary-projector variance ($D \ge d$ and $D < d$) | `porttrack.core.ekf.whitened_svd_ekf` |
| **Algorithm S4** | Damped Gauss-Newton / Iterated EKF (`IEKF`) | `porttrack.core.ekf.iterated_ekf` |
| **Algorithm S5** | Long-horizon NIS prediction-residual $\theta$-freezing & PCM noise-gated selective refresh | `porttrack.core.controllers.{NISFreezeController,PCMSelectiveRefreshController}` |

---

## 4. Datasets, External Hardware Traces & Archival Checkpoints

| Resource | License / Source | Usage in Manuscript |
|---|---|---|
| **Foundry prior summaries** | CC BY 4.0 (bundled in `data/foundry_priors/`) | Eq. (6) MZI coupler ($\sigma_\theta = 0.0953\text{ rad}$), wrapped phase ($\sigma_\varphi = \pi/\sqrt{3}$), MRR detuning ($\sigma_{\Delta\lambda} \approx 1.74\text{ nm}$) |
| **IBM `aihwkit` PCM models** | Apache 2.0 (commit `86681d9`, coefficients in `pcm_crossbar.py`) | Mushroom (`PCMLikeDevice`) and two-device (`Hermes2Device`) power-law drift + $1/f$ noise |
| **SiEPIC/openEBL-2024-10** | Open silicon-photonic wafer probe-station spectra | Empirical validation of 220-nm SOI fabrication dispersion (Fig. 2, Table S28) |
| **Dacha et al. (2025)** | CC BY 4.0 (`doi:10.5281/zenodo.17144471`) | 24-hour free-running SiN microresonator drift replay on MRR-1024 (Fig. 3B, Table S26) |
| **Elmas et al. (2025)** | *Appl. Opt.* 64, 3995 (third-party on request) | Free-running MZI volatility ($0.15\text{–}0.25\text{ rad}\,\text{s}^{-1/2}$, $\tau \approx 1.77\text{ s}$) |
| **MNIST / Fashion-MNIST / MSR-Action3D** | Public ML benchmarks | Classification, 784-px reconstruction, and 120-frame 3D skeleton generation |
| **Pretrained checkpoints & per-realization archives** | CC BY 4.0 (Zenodo DOI minted upon acceptance) | Full 12- and 24-realization confirmatory sweeps, Ansys Lumerical LUTs, and source-data files |

---

## 5. Compute Requirements

- **Fast CPU demos, unit tests, and Clements-16 / PCM EKF rollouts**: Any modern multi-core laptop CPU (e.g., Apple M4 Max runs Clements-16 2-block EKF in **62.6 ms/window** and IBM PCM EKF in **3.6 ms/window**; AMD EPYC 9334 runs Clements-16 in **150 ms/window**).
- **Full multi-seed variational (BD-VI / MF-VI) & 11,088-parameter Dynamic PIN sweeps**: Recommended on a multi-core CPU node or CUDA GPU workstation (PyTorch 2.1+); full 50-window Dynamic PIN trajectories take ~151–171 s/window on 8-thread CPU or proportionally faster on GPU.
- **Regenerating raw FDTD lookup tables**: Optional; requires an Ansys Lumerical installation (`lumapi`). All closed-loop benchmarks read the precomputed summaries bundled in `data/foundry_priors/`.

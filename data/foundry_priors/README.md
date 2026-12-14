# Foundry Prior Provenance Summaries

Pre-computed silicon-photonic fabrication tolerance summaries propagated through 1,550 nm Ansys Lumerical varFDTD and MODE lookup tables (30,000 MZI Monte Carlo draws; 20,000 MRR draws; waveguide width $\sigma_w = 4\text{ nm}$, height $\sigma_h = 2\text{ nm}$, coupler gap $\sigma_g = 10\text{ nm}$):

| File | Physical quantity | Gaussian summary (Eq. 6) |
|---|---|---|
| `theta_cpl_prior_fit.json` | MZI directional-coupler splitting spread | $\sigma_\theta = 0.0953\text{ rad}$ |
| `mesh_phi_prior_summary.json` | Wrapped MZI external thermo-optic phase spread | $\sigma_\varphi = \pi/\sqrt{3} \approx 1.814\text{ rad}$ |
| `mrr_prior_summary.json` | MRR resonance detuning & round-trip phase spread | $\sigma_{\Delta\lambda} \approx 1.74\text{ nm}$, $\sigma_{\varphi_\mathrm{rt}} \approx 0.183\text{ rad}$ |
| `mrr_prior_summary_si_ng4p2.json` | Dispersion-corrected silicon MRR tier ($n_g = 4.2$) | $\mathrm{FSR} \approx 28.8\text{ nm}$ |

Regenerating raw FDTD lookup tables requires an Ansys Lumerical installation (`lumapi`); all closed-loop benchmarks in `porttrack` consume these lightweight JSON summaries directly.

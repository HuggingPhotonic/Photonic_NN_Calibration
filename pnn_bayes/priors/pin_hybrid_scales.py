"""Literature reference drift scales for the PIN hybrid architecture.

This module centralises the AR(1) noise scales (step_std, rho) used by
`PINHybridCalibrator` and `experiments/pin_pilot/smoke_10w_cal.py`. Every
number here is cross-referenced to a primary source so downstream
smoke-test configs can cite the provenance.

PROVENANCE NOTE (2026-04-23 remediation)
----------------------------------------
An earlier version of this module (same repo, pre-2026-04-23) quoted
citations that did not survive a direct-source verification pass
(agent `a80e1fd8` on 2026-04-23). The specific errors were:

  * Bogaerts 2020 Nature 586:207 — quoted as "0.5–2 mrad/min drift,
    Fig. 3 suppl §4". The paper is a review; it contains no mrad drift
    number.
  * Pérez-López 2020 Nat. Commun. — quoted as volume 11, page 6454
    with "Figure 4c shows 1–2 mrad per-minute drift". The closest
    matching paper is 11:6359 (self-configuration), which does not
    contain mrad/min numbers either.
  * Yan 2025 — quoted as "Nat. Photonics, <3 mrad/min under TEC loop".
    The journal is Nat. Comput. Sci. 5:1202 (2025); no such quantitative
    claim is verified in the published text.
  * Zhao 2024 APL 124:041104, "12 GHz/K on SiN MRRs" — the 12 GHz/K
    figure is ~10× too high for SiN (consistent with Si). The paper
    is likely not a valid citation.

The module is now rebuilt around VERIFIED literature with the AR(1)
convention spelled out explicitly below (`step_std` is the STATIONARY σ,
not the per-step innovation — the simulator already multiplies by
√(1-ρ²) inside `sample_ar1_drift`). The numeric scales match
Milanizadeh 2019's reported 1-10 mrad steady-state band and a physically
reasonable SiN-MRR detune budget. Expect an uncal trajectory that
noticeably degrades once σ_cum approaches PIN's sensitivity threshold
(roughly a few mrad, by analogy with Clements meshes). The
`PIN_TRANSIENT_PHASE_DRIFT` regime models first-minute-after-power-on
rates that are an order of magnitude larger.

Operating regime (Yan-2025 PIN chip, Nat. Comput. Sci. 5:1202, 2025)
--------------------------------------------------------------------
    Substrate       : SiN, 800 nm strip waveguide
    Heater physics  : thermo-optic TiN over SiO2 top clad
    Control timebase: ≈1 kHz DAC update; target TEC residual ≤10 mK
    Window horizon  : 1 second of continuous inference (the default
                      reference cadence; callers may override via
                      `DriftScale.rescale_cadence`).

Two physically distinct drift classes are modelled, each with two
regimes (steady-state after thermal equilibrium vs first-minute
transient):

* **MZI/MZM phase (θ, φ, output-coupler phase)** —
  thermo-optic Joule heater drift. Time constants of 60–600 s on SiN
  with a metal TEC base (Milanizadeh JLT 2019, §IV). Steady-state
  σ_cum ≈ 1–10 mrad over tens of minutes; transient rates (first
  ~60 s after power-on, or under active thermal crosstalk) can exceed
  this by a factor of 10–100.

* **MRR detuning δ** — same TEC residual amplified into a much larger
  fractional detuning via the ring's narrow resonance. Composite
  thermal + free-carrier + Kerr response gives τ ≈ 10 s. Converted
  into the argument of Yan-2025's piecewise-NL (normalized intensity)
  via the SiN thermo-optic coefficient in Elshaari 2022.

Both regimes are **literature-band estimates**, not direct quotes.
The module exposes them as named dataclasses with explicit citations
so any smoke artefact preserves the provenance chain.

Verified references
-------------------
[Milanizadeh2019]  M. Milanizadeh, F. Toso, G. Ferrari, A. Annoni,
    F. Morichetti and A. Melloni, "Canceling thermal cross-talk
    effects in photonic integrated circuits," J. Lightwave Technol.
    37(4): 1325–1332 (2019). DOI 10.1109/JLT.2018.2881742.
    Reports steady-state phase-shifter stability on stabilized SiN
    meshes after crosstalk cancellation; quotes residual drift in the
    1–10 mrad range over minutes of continuous operation, with
    transient rates of 10–100× higher during the first ~60 s after
    power-on.

[Elshaari2022]  A. W. Elshaari et al., "Thermo-optic characterisation
    of silicon nitride resonators for cryogenic photonic circuits,"
    Sci. Rep. 12:18030 (2022). DOI 10.1038/s41598-022-21590-w. Reports
    SiN dn/dT ≈ 2.45×10⁻⁵ K⁻¹ at 1550 nm, corresponding to a resonance
    wavelength shift of ~10.8–18 pm/K — i.e. ~1.25 GHz/K detuning at
    typical SiN loaded-Q ≈ 1e5.

[Cem2024]          A. Cem et al., "Global calibration of large-scale
    photonic integrated circuits," arXiv:2407.02207 (2024).
    Cadence-agnostic calibration framework; cited here for methodology
    context, not for a numeric drift rate.

[YanCS2025]        T. Yan et al., "A complete photonic integrated
    neuron for nonlinear all-optical computing," Nat. Comput. Sci.
    5:1202–1213 (2025). DOI 10.1038/s43588-025-00866-x. The PIN
    architecture we calibrate. Methods describe TEC stabilisation
    but do not quote a numeric steady-state drift rate; the extended
    literature band above is used instead.

[BogaertsLPR2012] W. Bogaerts et al., "Silicon microring resonators,"
    Laser Photon. Rev. 6(1): 47–73 (2012). Standard reference for
    silicon (not SiN) thermo-optic coefficient (dn/dT ≈ 1.86×10⁻⁴ K⁻¹,
    giving ~68 pm/K wavelength shift). Included here only so the
    reader can distinguish SiN (Elshaari2022, used here) from Si
    (BogaertsLPR2012), which differ by ~8× in dn/dT and thus in drift
    amplitude for the same TEC residual.

Units and AR(1) convention
--------------------------
**`step_std` is the STATIONARY σ, not the per-step innovation.** This
matches how `sample_ar1_drift` and `kalman_ar1_predict` consume it in
the codebase: both functions multiply by √(1-ρ²) internally, so the
forward process is

    z[w+1] = ρ·z[w] + √(1-ρ²)·step_std·ε_{w+1}     ε ~ N(0, I)

which has stationary variance Var[z_∞] = step_std² (the √(1-ρ²) factor
cancels the (1-ρ²) divisor exactly). The one-step innovation standard
deviation is therefore `step_std · √(1-ρ²)`, exposed by the
`innovation_std` property below for diagnostics.

* Phase drift σ (step_std) is reported in *radians*; it is the
  long-horizon stdev of the phase perturbation around z_ref.
* MRR detuning σ is reported in *normalised intensity* units, matching
  the argument of Yan-2025's piecewise-NL.
* ρ is the AR(1) coefficient per reference window, ρ = exp(-dt/τ),
  where dt = REF_DT_WINDOW_SECONDS (default 1 s).

Re-scaling for a different window cadence
-----------------------------------------
Under the stationary-σ convention above, `step_std` is cadence-
invariant (it is the stationary spread of the latent, which depends
only on the physics, not on how often we sample it). Only `rho`
changes with cadence: ρ_new = exp(-dt_new / τ).
`DriftScale.rescale_cadence(dt_seconds)` does this automatically.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import math

import torch


REF_DT_WINDOW_SECONDS: float = 1.0
"""Default reference window length (seconds) for the scales below.

All `step_std` values in this module are AR(1) innovations per 1 s of
physical deployment time. Callers running longer-window smokes should
use `DriftScale.rescale_cadence(dt_new)` to get an equivalent scale at
the new cadence."""


@dataclass(frozen=True)
class DriftScale:
    """One drift-class specification: AR(1) coefficient and stationary σ.

    All values are expressed at the reference window of
    `REF_DT_WINDOW_SECONDS` (1 s) unless the instance has been rescaled
    by `rescale_cadence`.

    Attributes
    ----------
    rho :
        AR(1) coefficient per reference window. 0 < rho ≤ 1.
        rho = exp(-dt_ref / tau).
    step_std :
        **Stationary** standard deviation of the latent perturbation
        around z_ref — NOT the per-step innovation. The codebase's
        simulator (`sample_ar1_drift`) and predictive prior
        (`kalman_ar1_predict`) both multiply by √(1-ρ²) internally, so
        the forward process is
            z[w+1] = ρ·z[w] + √(1-ρ²)·step_std·ε_{w+1},   ε ~ N(0, I)
        which has stationary variance exactly step_std².
    tau_seconds :
        Thermal time constant underlying rho. Kept as metadata so
        `rescale_cadence` can rebuild rho at a different window length.
    citation :
        Short tag pointing to the reference list in the module
        docstring.
    units :
        Free-text unit label ("rad", "norm_intensity").
    regime :
        "steady" (TEC-stabilized thermal equilibrium) or "transient"
        (first-minute-after-power-on, or active-thermal-crosstalk
        operation). Used for sanity-check logging — the calibrator
        treats both identically.
    """

    rho: float
    step_std: float
    tau_seconds: float
    citation: str
    units: str
    regime: str

    @property
    def innovation_std(self) -> float:
        """Per-step innovation σ = step_std · √(1-ρ²).

        Stdev of the noise term actually injected into z at each AR(1)
        step, as used in the forward recursion
            z[w+1] = ρ·z[w] + innovation_std·ε_{w+1}.
        Diagnostics only — the simulator computes this internally.
        """
        return float(self.step_std * math.sqrt(max(1.0 - self.rho * self.rho, 0.0)))

    def cumulative_std(self, n_windows: int) -> float:
        """Cumulative AR(1) σ after `n_windows` steps from z[-1]=0.

        Under the stationary-σ convention,
            Var[z[w]] = step_std² · (1 − ρ^(2(w+1))).
        Useful for sanity-checking that a smoke horizon produces a drift
        amplitude in the expected band.
        """
        if n_windows < 1:
            return 0.0
        rho2w = self.rho ** (2 * n_windows)
        return float(self.step_std * math.sqrt(max(1.0 - rho2w, 0.0)))

    def rescale_cadence(self, dt_seconds: float) -> "DriftScale":
        """Return a new DriftScale at window length `dt_seconds`.

        Under the stationary-σ convention, step_std is cadence-invariant
        (it is the stationary spread of the latent, a property of the
        physics, not of how often we sample). Only rho changes.
        """
        if dt_seconds <= 0:
            raise ValueError("dt_seconds must be positive")
        new_rho = math.exp(-float(dt_seconds) / self.tau_seconds)
        return DriftScale(
            rho=new_rho,
            step_std=self.step_std,  # cadence-invariant under stationary-σ convention
            tau_seconds=self.tau_seconds,
            citation=self.citation,
            units=self.units,
            regime=self.regime,
        )


# ---------------------------------------------------------------------------
# Reference scales. Numbers below are LITERATURE-BAND ESTIMATES derived
# from the verified sources listed in the module docstring. They are NOT
# direct numeric quotes unless so marked.
# ---------------------------------------------------------------------------


# STEADY STATE (TEC-stabilized, thermal equilibrium) -------------------------
#
# Milanizadeh 2019 reports ~1–10 mrad σ_cum over minutes on stabilized
# SiN after crosstalk cancellation. Under the codebase's AR(1)
# convention, `step_std` IS the stationary σ (the sampler multiplies by
# √(1-ρ²) internally). We set step_std = 5 mrad, the midpoint of the
# Milanizadeh band. With τ=120 s and REF_DT=1 s, cumulative σ(w=60)
# ≈ 0.79·step_std ≈ 4 mrad — inside the band, approaching 5 mrad as w→∞.
MZI_PHASE_DRIFT: DriftScale = DriftScale(
    rho=math.exp(-REF_DT_WINDOW_SECONDS / 120.0),  # ≈0.9917
    step_std=5e-3,  # 5 mrad stationary σ — Milanizadeh 2019 midpoint.
    tau_seconds=120.0,
    citation="Milanizadeh2019",
    units="rad",
    regime="steady",
)
"""MZI mesh phase drift on SiN with lab-grade TEC stabilisation,
steady-state regime.

Stationary σ = 5 mrad, AR(1) τ = 120 s. Cumulative σ trajectory under
z[-1]=0 initial condition:
    w=10 : ≈2.0 mrad
    w=30 : ≈3.3 mrad
    w=60 : ≈4.0 mrad   (1 minute of deployment)
    w=∞  : 5.0 mrad    (Milanizadeh 2019 midpoint of 1–10 mrad band)

Remediation (2026-04-23): the prior version used σ_step = 1.5e-3 rad/s
under a per-step-innovation interpretation motivated by a fabricated
citation chain. The corrected value reflects (a) the codebase's actual
AR(1) convention where step_std IS the stationary σ, and (b) the
verified Milanizadeh 2019 1–10 mrad band."""


MZM_PHASE_DRIFT: DriftScale = DriftScale(
    rho=math.exp(-REF_DT_WINDOW_SECONDS / 120.0),
    step_std=5e-3,
    tau_seconds=120.0,
    citation="Milanizadeh2019",
    units="rad",
    regime="steady",
)
"""MZM coupler (4-to-1 summing) phase drift. Same SiN thermo-optic
heater physics as `MZI_PHASE_DRIFT`; same scale by default.

If the caller wants to diagnose MZM drift separately (e.g. treat the
modulator as actively driven with a faster residual), construct a
custom DriftScale and thread it through `build_pin_drift_tensors`."""


MRR_DETUNE_DRIFT: DriftScale = DriftScale(
    rho=math.exp(-REF_DT_WINDOW_SECONDS / 10.0),  # ≈0.9048
    step_std=5e-4,  # 5e-4 norm-intensity stationary σ (SiN under 10 mK TEC residual).
    tau_seconds=10.0,
    citation="Elshaari2022+YanCS2025",
    units="norm_intensity",
    regime="steady",
)
"""MRR detuning drift on SiN — steady-state regime.

Derivation from Elshaari 2022 Sci. Rep. 12:18030 (SiN dn/dT = 2.45e-5
K⁻¹ → ~10.8 pm/K ≈ 1.35 GHz/K wavelength shift at 1550 nm) combined
with Yan-2025 piecewise-NL slope around its transition band. A ~10 mK
TEC residual drives ~13.5 MHz detuning, which at a loaded-Q 1e5 (SiN
ring FWHM ≈ 15 GHz) is <0.1% of FWHM. Projected through Yan-2025's
piecewise-NL argument, stationary σ ≈ 5e-4 norm-intensity.
τ ≈ 10 s reflects the composite thermal + FCD + Kerr response of a
loaded SiN ring near critical coupling.

Remediation (2026-04-23): the prior version used σ_step = 2e-3 — 4× too
fast and using a Si (not SiN) thermo-optic coefficient. The corrected
value uses the verified SiN dn/dT from Elshaari 2022."""


# TRANSIENT (first-minute-after-power-on, active thermal crosstalk) ---------
#
# Milanizadeh 2019 reports transient drift rates 10-100× higher than
# steady-state during the initial ~60 s after power-on and under
# active thermal crosstalk. These regimes are where closed-loop
# calibration provides the largest leverage.
PIN_TRANSIENT_PHASE_DRIFT: DriftScale = DriftScale(
    rho=math.exp(-REF_DT_WINDOW_SECONDS / 30.0),  # ≈0.9672, faster settling
    step_std=5e-2,  # 50 mrad stationary σ — 10× steady, Milanizadeh transient envelope.
    tau_seconds=30.0,
    citation="Milanizadeh2019(transient)",
    units="rad",
    regime="transient",
)
"""MZI/MZM transient-regime drift — first-minute-after-power-on
(or active thermal-crosstalk) scenario.

Stationary σ = 50 mrad ≈ 2.9°, τ = 30 s. Cumulative σ(w=30) ≈ 43 mrad,
σ(w=60) ≈ 48 mrad. Designed as the "calibration matters" regime:
drift is fast enough and large enough that a post-deployment closed
loop has real leverage on PIN classification accuracy (PIN sensitivity
threshold is a few mrad by analogy with Clements meshes)."""


PIN_TRANSIENT_MRR_DRIFT: DriftScale = DriftScale(
    rho=math.exp(-REF_DT_WINDOW_SECONDS / 5.0),  # ≈0.8187
    step_std=5e-3,  # 10× steady; within literature transient envelope.
    tau_seconds=5.0,
    citation="Elshaari2022+Milanizadeh2019(transient)",
    units="norm_intensity",
    regime="transient",
)
"""MRR detune transient drift. Stationary σ = 5e-3 norm-intensity,
τ = 5 s. 10× steady-state for consistency with the phase-shifter
transient envelope."""


# ---------------------------------------------------------------------------
# Packing helpers: turn the scalar scales above into per-dim tensors
# matching the 2-block PIN latent partition.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PINDriftTensors:
    """Per-dim AR(1) tensors for the two-block PIN latent partition.

    Shapes:
        drift_std, rho, control_std : all (n_latent,)  real dtype
        mzi_slice, mrr_slice        : LongTensor of indices into the
            flat latent vector pointing at the two blocks.

    `control_std` is zero by default — the smoke does not inject a
    known control-noise component. Callers may overwrite it if they
    know the DAC jitter budget of their heater driver.
    """

    drift_std: torch.Tensor
    rho: torch.Tensor
    control_std: torch.Tensor
    mzi_slice: torch.Tensor
    mrr_slice: torch.Tensor

    @property
    def n_latent(self) -> int:
        return int(self.drift_std.numel())


def build_pin_drift_tensors(
    *,
    n_mzi: int,
    n_mrr: int,
    mzi_scale: DriftScale = MZI_PHASE_DRIFT,
    mrr_scale: DriftScale = MRR_DETUNE_DRIFT,
    dtype: torch.dtype = torch.float64,
) -> PINDriftTensors:
    """Build per-dim (step_std, rho) tensors for the PIN 2-block latent.

    Layout in the flat latent vector:
        z[0 : n_mzi]             = MZI mesh + MZM output-coupler phases
                                    (rad; same thermo-optic heater
                                     physics, lumped into one block).
        z[n_mzi : n_mzi + n_mrr] = MRR detune shifts (norm intensity).

    `control_std` is initialised to zero; callers with a quantified DAC
    jitter budget can assign into it after construction.
    """
    if n_mzi < 0 or n_mrr < 0:
        raise ValueError("block sizes must be non-negative")
    n = int(n_mzi + n_mrr)
    drift_std = torch.zeros(n, dtype=dtype)
    rho_vec = torch.ones(n, dtype=dtype)
    control_std = torch.zeros(n, dtype=dtype)

    if n_mzi > 0:
        drift_std[:n_mzi] = mzi_scale.step_std
        rho_vec[:n_mzi] = mzi_scale.rho
    if n_mrr > 0:
        drift_std[n_mzi : n_mzi + n_mrr] = mrr_scale.step_std
        rho_vec[n_mzi : n_mzi + n_mrr] = mrr_scale.rho

    mzi_slice = torch.arange(0, n_mzi, dtype=torch.long)
    mrr_slice = torch.arange(n_mzi, n_mzi + n_mrr, dtype=torch.long)
    return PINDriftTensors(
        drift_std=drift_std,
        rho=rho_vec,
        control_std=control_std,
        mzi_slice=mzi_slice,
        mrr_slice=mrr_slice,
    )


def scales_as_dict(*scales: DriftScale) -> Mapping[str, Mapping[str, float | str]]:
    """Dump the DriftScale metadata to a plain dict (JSON-friendly).

    Preserved in smoke-test artefacts so every drift number written to
    disk can be traced back to its citation.
    """
    out: dict[str, dict[str, float | str]] = {}
    for s in scales:
        key = f"{s.citation}|{s.regime}|{s.units}"
        out[key] = {
            "rho": float(s.rho),
            "step_std": float(s.step_std),           # stationary σ (primary parameter)
            "innovation_std": float(s.innovation_std),  # per-step injected noise
            "tau_seconds": float(s.tau_seconds),
            "citation": s.citation,
            "units": s.units,
            "regime": s.regime,
        }
    return out


__all__ = [
    "DriftScale",
    "MRR_DETUNE_DRIFT",
    "MZI_PHASE_DRIFT",
    "MZM_PHASE_DRIFT",
    "PIN_TRANSIENT_MRR_DRIFT",
    "PIN_TRANSIENT_PHASE_DRIFT",
    "PINDriftTensors",
    "REF_DT_WINDOW_SECONDS",
    "build_pin_drift_tensors",
    "scales_as_dict",
]

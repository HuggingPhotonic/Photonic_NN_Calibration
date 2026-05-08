"""σ unit translation between current MRR-bank latent θ and Tait heater_code.

Two matching conventions:
- abs_freq: same absolute frequency drift σ_freq (GHz) across the two frames
- rel_linewidth: same σ / HWHM ratio (preserves identifiability regime)

Run as a script to print the comparison table at common σ_θ values.
"""
from __future__ import annotations

from dataclasses import dataclass

NM_TO_GHZ_AT_1550 = 124.9192  # |dν/dλ| at λ=1550 nm, ν = c/λ


@dataclass(frozen=True)
class CurrentMRRSpec:
    detuning_scale_nm: float = 3.0
    q_factor: float = 9000.0
    center_wavelength_nm: float = 1550.0

    @property
    def hwhm_nm(self) -> float:
        return self.center_wavelength_nm / self.q_factor

    @property
    def hwhm_ghz(self) -> float:
        return self.hwhm_nm * NM_TO_GHZ_AT_1550

    @property
    def detuning_scale_ghz(self) -> float:
        return self.detuning_scale_nm * NM_TO_GHZ_AT_1550


@dataclass(frozen=True)
class TaitMRRSpec:
    heater_tuning_range_ghz: float = 80.0
    ring_linewidth_ghz: float = 12.5  # FWHM in Tait's Lorentzian convention

    @property
    def hwhm_ghz(self) -> float:
        return self.ring_linewidth_ghz / 2.0

    @property
    def hwhm_nm(self) -> float:
        return self.hwhm_ghz / NM_TO_GHZ_AT_1550


def theta_to_freq_ghz(sigma_theta: float, cur: CurrentMRRSpec | None = None) -> float:
    """σ_θ (small-θ tanh linearization) → σ_freq in GHz."""
    cur = cur or CurrentMRRSpec()
    return sigma_theta * cur.detuning_scale_ghz


def theta_to_code_abs_freq(
    sigma_theta: float,
    cur: CurrentMRRSpec | None = None,
    tait: TaitMRRSpec | None = None,
) -> float:
    """abs-freq match: same σ_freq (GHz) in both frames."""
    cur = cur or CurrentMRRSpec()
    tait = tait or TaitMRRSpec()
    return theta_to_freq_ghz(sigma_theta, cur) / tait.heater_tuning_range_ghz


def theta_to_code_rel_linewidth(
    sigma_theta: float,
    cur: CurrentMRRSpec | None = None,
    tait: TaitMRRSpec | None = None,
) -> float:
    """rel-linewidth match: same σ_freq / HWHM ratio (identifiability regime)."""
    cur = cur or CurrentMRRSpec()
    tait = tait or TaitMRRSpec()
    sigma_freq_curr = theta_to_freq_ghz(sigma_theta, cur)
    ratio = sigma_freq_curr / cur.hwhm_ghz
    sigma_freq_tait = ratio * tait.hwhm_ghz
    return sigma_freq_tait / tait.heater_tuning_range_ghz


def print_table(sigmas: tuple[float, ...] = (0.01, 0.03, 0.05, 0.10)) -> None:
    cur, tait = CurrentMRRSpec(), TaitMRRSpec()
    print(f"λ_c = {cur.center_wavelength_nm} nm; 1 nm ↔ {NM_TO_GHZ_AT_1550:.2f} GHz")
    print(f"  Current: HWHM = {cur.hwhm_nm:.3f} nm = {cur.hwhm_ghz:.2f} GHz "
          f"(Q={cur.q_factor:.0f}); ∂λ/∂θ|_0 = {cur.detuning_scale_nm} nm "
          f"= {cur.detuning_scale_ghz:.1f} GHz")
    print(f"  Tait:    HWHM = {tait.hwhm_nm:.3f} nm = {tait.hwhm_ghz:.2f} GHz "
          f"(Δν_FWHM={tait.ring_linewidth_ghz} GHz); "
          f"tuning_range = {tait.heater_tuning_range_ghz} GHz")
    print()
    header = (f"  {'σ_θ':>6}  {'σ_λ (nm)':>9}  {'σ_freq (GHz)':>13}  "
              f"{'σ/γ_curr':>9}  {'σ_code abs':>11}  {'σ_code lw':>10}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for s in sigmas:
        sf = theta_to_freq_ghz(s, cur)
        sl = sf / NM_TO_GHZ_AT_1550
        ratio = sf / cur.hwhm_ghz
        c_abs = theta_to_code_abs_freq(s, cur, tait)
        c_lw = theta_to_code_rel_linewidth(s, cur, tait)
        print(f"  {s:>6.3f}  {sl:>9.4f}  {sf:>13.2f}  "
              f"{ratio:>9.3f}  {c_abs:>11.4f}  {c_lw:>10.4f}")
    print()
    print(f"  Tait's own fab spec: fabrication_detuning_std_ghz=3.0 GHz "
          f"⇒ σ_code = {3.0 / tait.heater_tuning_range_ghz:.4f}")


if __name__ == "__main__":
    print_table()

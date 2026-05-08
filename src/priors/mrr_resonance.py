"""MRR resonance prior — fabrication MC pushforward to heater latent θ.

Mirror of the Clements DC-coupler `dc_theta_cpl_prior_fit.json` → `fab_std`
flow, adapted for the MRR add-drop forward model used by
:class:`src.calibrator.mrr_bank.MRRBankCalibrator`.

Forward model recap (see `mrr_bank.py`)::

    λ_res = λ_c + detuning_scale_nm · tanh(θ_eff)

so at θ = 0, dλ/dθ = detuning_scale_nm and a Gaussian prior on the
fabrication-induced *residual* λ_res shift translates first-order into a
Gaussian prior on θ.

Pushforward chain::

    fabrication MC samples (radius/width/height → λ_res via FDTD-derived
                            n_eff lookup, see fabricated_prior/n_eff_simulation_mrr.py)
        ↓
    fold delta_lambda into ±FSR/2 (in-comb fine-trim regime: each ring
                                   is first comb-aligned, the heater only
                                   compensates the residual)
        ↓
    σ_λ_residual (nm)
        ↓ divide by detuning_scale_nm (linearise tanh at θ=0)
    σ_θ broadcast across n_rings → prior_std_fab
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import torch

_REQUIRED_KEYS = ("radius_m", "neff", "lambda_res_m", "delta_lambda_m")


def load_mrr_prior_samples(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load fabrication MC pushforward samples produced by
    `fabricated_prior/n_eff_simulation_mrr.py`.

    Required keys: ``radius_m``, ``neff``, ``lambda_res_m``,
    ``delta_lambda_m``. The companion ``width_m``/``height_m``/``phi_rad``
    columns are loaded if present but not required.
    """
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"MRR samples not found: {path}")
    with np.load(path) as f:
        out = {k: np.asarray(f[k], dtype=np.float64) for k in f.files}
    missing = [k for k in _REQUIRED_KEYS if k not in out]
    if missing:
        raise KeyError(
            f"MRR samples at {path} missing required keys {missing}; "
            f"have {sorted(out.keys())}"
        )
    return out


def fsr_nm_from_nominal(
    *, lambda_c_nm: float, n_g: float, radius_m: float
) -> float:
    """Free spectral range ``FSR ≈ λ²/(2π·R·n_g)`` in nanometers.

    Group index ``n_g`` differs from ``n_eff`` by waveguide dispersion;
    for SiN around 1550 nm the difference is a few percent. The caller
    passes ``n_g`` explicitly so the assumption is visible — passing
    ``n_eff`` instead biases the FSR estimate by the dispersion ratio.
    """
    if radius_m <= 0 or n_g <= 0 or lambda_c_nm <= 0:
        raise ValueError(
            f"fsr inputs must be positive, got "
            f"lambda_c_nm={lambda_c_nm}, n_g={n_g}, radius_m={radius_m}"
        )
    lambda_m = lambda_c_nm * 1e-9
    fsr_m = lambda_m ** 2 / (2.0 * math.pi * radius_m * n_g)
    return fsr_m * 1e9


def _fold_to_fsr(samples: dict[str, np.ndarray], fsr_nm: float) -> np.ndarray:
    delta_nm = samples["delta_lambda_m"] * 1e9
    half = 0.5 * fsr_nm
    return (delta_nm + half) % fsr_nm - half


def lambda_residual_std_nm(
    samples: dict[str, np.ndarray],
    *,
    fsr_nm: float,
) -> float:
    """In-comb residual σ(λ_res) after folding into ±FSR/2.

    The raw ``delta_lambda_m`` distribution from the MC spans many
    free-spectral-ranges because fabrication shifts the absolute resonance
    by more than one FSR. In operation, each MRR is first comb-aligned
    (an integer order ``m`` is chosen so the active resonance lands within
    one FSR of the target wavelength) and the heater only fine-trims the
    residual. Folding implements that selection.
    """
    return float(np.std(_fold_to_fsr(samples, fsr_nm), ddof=1))


def lambda_residual_mean_nm(
    samples: dict[str, np.ndarray],
    *,
    fsr_nm: float,
) -> float:
    """Companion to :func:`lambda_residual_std_nm` — first moment of the
    folded distribution. A non-zero value reflects a systematic
    fabrication bias in the residual after comb alignment."""
    return float(np.mean(_fold_to_fsr(samples, fsr_nm)))


def theta_prior_std(
    sigma_lambda_nm: float,
    detuning_scale_nm: float,
) -> float:
    """Linearised σ_θ from σ_λ via the forward model at θ = 0.

    ``λ_res = λ_c + detuning_scale_nm · tanh(θ)`` ⇒ ``dλ/dθ |_{θ=0} =
    detuning_scale_nm``. So σ_θ ≈ σ_λ / detuning_scale_nm. This is
    first-order; near saturation (|θ| ≳ 1) the tanh nonlinearity makes
    the conversion conservative (under-predicts the heater range needed).
    """
    if detuning_scale_nm <= 0:
        raise ValueError(
            f"detuning_scale_nm must be positive, got {detuning_scale_nm}"
        )
    if sigma_lambda_nm < 0:
        raise ValueError(f"sigma_lambda_nm must be ≥ 0, got {sigma_lambda_nm}")
    return float(sigma_lambda_nm / detuning_scale_nm)


def theta_prior_mean(
    mu_lambda_nm: float,
    detuning_scale_nm: float,
) -> float:
    """Linearised μ_θ from μ_λ via the same θ=0 inversion as
    :func:`theta_prior_std`. Carries the systematic residual bias through
    the forward model so the moment-matched prior is faithful in both
    first and second moment, not only the second."""
    if detuning_scale_nm <= 0:
        raise ValueError(
            f"detuning_scale_nm must be positive, got {detuning_scale_nm}"
        )
    return float(mu_lambda_nm / detuning_scale_nm)


def build_mrr_fabrication_prior(
    n_params: int,
    samples: dict[str, np.ndarray] | str | Path,
    *,
    detuning_scale_nm: float,
    lambda_c_nm: float,
    n_g: float,
    radius_nominal_m: float,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    saturation_warn_threshold: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct ``(prior_mean_fab, prior_std_fab)`` for an MRR bank.

    Returns a single physics-derived ``(μ_θ, σ_θ)`` pair broadcast across
    all ``n_params`` rings. **Both moments come from the folded
    fabrication MC**, so the prior matches the empirical first AND second
    moment of the in-comb residual, not only the second. Ring-to-ring
    correlation is handled by the calibrator's ``thermal_kernel`` in the
    forward model, not by the prior.

    A ``UserWarning`` is emitted if σ_θ ≥ ``saturation_warn_threshold``
    (default 1.0) — at that scale the tanh in the MRR forward saturates
    and the linearisation here under-predicts the actual posterior width
    by a meaningful margin. Tighten geometry sigmas in the MC, increase
    ``detuning_scale_nm`` to match a realistic heater tuning range, or
    explicitly accept the saturation regime by raising the threshold.
    """
    if n_params <= 0:
        raise ValueError(f"n_params must be positive, got {n_params}")
    if not isinstance(samples, dict):
        samples = load_mrr_prior_samples(samples)
    fsr = fsr_nm_from_nominal(
        lambda_c_nm=lambda_c_nm, n_g=n_g, radius_m=radius_nominal_m
    )
    sigma_lambda = lambda_residual_std_nm(samples, fsr_nm=fsr)
    mu_lambda = lambda_residual_mean_nm(samples, fsr_nm=fsr)
    sigma_theta = theta_prior_std(sigma_lambda, detuning_scale_nm)
    mu_theta = theta_prior_mean(mu_lambda, detuning_scale_nm)
    if sigma_theta >= saturation_warn_threshold:
        warnings.warn(
            f"MRR θ prior σ={sigma_theta:.3g} ≥ {saturation_warn_threshold:.2g}; "
            f"tanh saturates (σ_λ_residual={sigma_lambda:.2f} nm vs "
            f"detuning_scale_nm={detuning_scale_nm:.3g} nm, FSR={fsr:.1f} nm). "
            "Increase detuning_scale_nm to match the actual heater tuning "
            "range, or tighten geometry sigmas in n_eff_simulation_mrr.py.",
            stacklevel=2,
        )
    if device is None:
        device = torch.device("cpu")
    mean = torch.full((n_params,), float(mu_theta), dtype=dtype, device=device)
    std = torch.full((n_params,), float(sigma_theta), dtype=dtype, device=device)
    return mean, std


__all__ = [
    "build_mrr_fabrication_prior",
    "fsr_nm_from_nominal",
    "lambda_residual_mean_nm",
    "lambda_residual_std_nm",
    "load_mrr_prior_samples",
    "theta_prior_mean",
    "theta_prior_std",
]

"""PCNN fab prior — FDTD MC pushforward to detune latent θ.

Mirrors the MRR pipeline (`src/priors/mrr_resonance.py`) but uses the
pre-computed `phi_rad` column of the MC samples directly.

PCNN forward model (see `src/calibrator/pcnn.py`):

    θ_i = 4π² · neff · R / λ_i + z_i           (detune_mode="theta")

At z_i = 0 the ring sits at its NOMINAL resonance; the calibrator's
latent z_i is therefore the detune *from nominal*. The fabrication
pushforward on z is simply the variance of θ_0 = 4π²·neff·R/λ when the
geometry (neff, R) is drawn from the FDTD MC. This is already
pre-computed in the `phi_rad` column of
`fabricated_prior/n_eff/mrr_prior_samples.npz`:

    phi_rad_j = 4π² · neff_j · R_j / λ_nominal      for sample j
    σ_θ_fab  = std(phi_rad_j - mean)                ≈ 0.183 rad (SiN)

All PCNN rings in a bank share the same (neff, R) because they sit on a
single chip — the per-ring wavelength spread is only 2 nm over 49 rings
so the 1/λ_i variation in σ_θ is < 0.2 % across the bank. We therefore
broadcast the scalar σ_θ_fab across `n_params` rather than building a
per-ring heterogeneous std (which would add no meaningful directional
information).

Prior mean is zero: the forward model already references the nominal
θ_0 = 4π²·neff_nominal·R_nominal/λ_i internally, so z = 0 corresponds to
the nominal device. The ~0.001 rad discrepancy between mean(phi_rad) and
the analytical θ_0 is sub-numerical and ignored.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

_REQUIRED_KEYS = ("phi_rad",)


def load_pcnn_prior_samples(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load fabrication MC pushforward samples (same file MRR consumes).

    Only the `phi_rad` column is required; the richer `(width_m, height_m,
    radius_m, neff, lambda_res_m, delta_lambda_m)` fields are loaded when
    present but not consumed by the PCNN pushforward.
    """
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"PCNN MC samples not found: {path}")
    with np.load(path) as f:
        out = {k: np.asarray(f[k], dtype=np.float64) for k in f.files}
    missing = [k for k in _REQUIRED_KEYS if k not in out]
    if missing:
        raise KeyError(
            f"MC samples at {path} missing required keys {missing}; "
            f"have {sorted(out.keys())}"
        )
    return out


def build_pcnn_fabrication_prior(
    n_params: int,
    samples: dict[str, np.ndarray] | str | Path,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct ``(prior_mean_fab, prior_std_fab)`` for a PCNN kernel bank.

    Returns an isotropic physics-derived ``(μ_θ, σ_θ)`` pair broadcast
    across all ``n_params`` rings. Zero-mean (the forward model references
    nominal θ_0 internally) and ``σ_θ = std(phi_rad)`` from the FDTD MC
    pushforward. For the SiN config in
    `fabricated_prior/n_eff/mrr_prior_config.json`, σ_θ ≈ 0.183 rad —
    6× the current drift-only σ_step=0.03 prior used as a default.
    """
    if n_params <= 0:
        raise ValueError(f"n_params must be positive, got {n_params}")
    if not isinstance(samples, dict):
        samples = load_pcnn_prior_samples(samples)
    phi = samples["phi_rad"]
    sigma_theta_fab = float(np.std(phi, ddof=1))
    if device is None:
        device = torch.device("cpu")
    mean = torch.zeros((n_params,), dtype=dtype, device=device)
    std = torch.full((n_params,), sigma_theta_fab, dtype=dtype, device=device)
    return mean, std


__all__ = [
    "build_pcnn_fabrication_prior",
    "load_pcnn_prior_samples",
]

"""Thin Clements-specific adapter for the generic LinearizedKalman module.

Responsibility: given a ClementsMesh, an identity-probe input field, and
the two VI-compatible noise scalars (sigma_read, shot_coeff), return the
two callables `LinearizedKalman` consumes:

    forward_model(z)  -> flat (N*N,) intensity vector
    obs_noise_fn(_)   -> per-obs std that matches
                         ClementsCalibrator.likelihood exactly

Exact-match convention
----------------------
`diagnostic_laplace.py` and `ClementsCalibrator.likelihood` both plug the
OBSERVED intensity (not the predicted) into the shot-noise term. The
rationale (see clements.py lines ~189-193) is that using the predicted
intensity creates an ELBO-cheating attractor at pred approx 0. To keep
the Kalman posterior on the SAME likelihood as VI, the noise closure
returned here ignores its predicted-intensity argument and returns
sqrt(sigma_read^2 + shot_coeff * max(I_obs, 0)).

This file is explicitly Clements-specific and MUST NOT be imported by
`src.calibrator.posterior.linearized_kalman`. It lives under
`experiments/task_recovery_pilot/` precisely to preserve that separation.
"""
from __future__ import annotations

from typing import Callable

import torch

from src.calibrator.clements import (
    ClementsMesh,
    clements_unitary,
    intensity_from_unitary,
)


def make_clements_forward(
    mesh: ClementsMesh, input_field: torch.Tensor
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return forward_model(z) -> (N*N,) flat intensity vector.

    Row-major flatten: `I[k*N + i]` is output port i under probe k.
    This matches `diagnostic_jacobian_rank.intensity_forward` exactly.
    """

    def _fwd(z: torch.Tensor) -> torch.Tensor:
        U = clements_unitary(mesh, z)
        I_pred = intensity_from_unitary(U, input_field)  # (N, N)
        return I_pred.flatten()

    return _fwd


def make_vi_compatible_obs_noise(
    I_obs_flat: torch.Tensor,
    *,
    sigma_read: float,
    shot_coeff: float,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return obs_noise_fn(I_pred) that replicates the VI heteroscedastic
    likelihood. The closure captures `I_obs_flat` and ignores its
    argument, because `ClementsCalibrator.likelihood` uses the OBSERVED
    intensity in the shot term — not the predicted.
    """
    read_var = I_obs_flat.new_full(I_obs_flat.shape, sigma_read * sigma_read)
    shot_var = shot_coeff * I_obs_flat.clamp_min(0.0)
    sigma = torch.sqrt(read_var + shot_var).clamp_min(1e-12)

    def _noise(_I_pred: torch.Tensor) -> torch.Tensor:
        return sigma

    return _noise


__all__ = [
    "make_clements_forward",
    "make_vi_compatible_obs_noise",
]

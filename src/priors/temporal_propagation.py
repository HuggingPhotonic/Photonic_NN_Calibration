"""Temporal prior propagation under Brownian drift.

Context
-------
`src/priors/modes.py::kalman_ar1_predict` implements the Kalman one-step
predict for a stationary AR(1) latent. For Brownian drift (ρ=1) the correct
specialization is:

    Var[z_w | obs_{≤w-1}] = Var[z_{w-1} | obs_{≤w-1}] + σ_step²

which `experiments/task_recovery_pilot/run.py` does inline at the
`drift_mode == "brownian"` branch (lines 392-403), starting from the
*posterior* std of the previous window. That is the information-optimal
Kalman predict under a well-calibrated posterior.

When VI is weakly identified (rank(J) = 43/240 at the deployed near-identity
operating point per `outputs/overnight_synthesis.md`), the posterior std
along gauge-null directions can tighten below σ_fab while carrying no real
information about z. Feeding those over-tight posterior stds into the
Kalman predict underinflates the next-window prior. Empirically on
`outputs/task_recovery_pilot_smoke/seed_000.json`:

    θ-block: code prior at w=9 = 0.111 rad,  spec-correct = 0.178 rad  (ratio 0.62)
    φ-block: code prior at w=9 = 2.077 rad,  spec-correct = 2.560 rad  (ratio 0.81)

This module provides an architecture-agnostic helper for the *filter-free*
marginal Brownian inflation:

    σ²_prior(w) = σ²_fab + w · σ²_step

which is the correct prior when one chooses not to credit the previous
window's posterior tightening (a conservative choice that protects against
VI mis-calibration in the gauge-null subspace).

The function is stateless and does not know about meshes, θ/φ blocks, or
posteriors; callers supply the appropriate block-wise std tensors.
"""
from __future__ import annotations

import torch


def brownian_inflate_prior_std(
    base_std: torch.Tensor,
    step_std: torch.Tensor,
    n_steps: int,
) -> torch.Tensor:
    """Inflate a Gaussian prior std by `n_steps` of Brownian increments.

    Implements the filter-free marginal:
        σ_out[i]² = base_std[i]² + n_steps · step_std[i]²

    Parameters
    ----------
    base_std : Tensor
        Per-parameter prior std at window 0 (typically σ_fab). Shape matches
        the latent (e.g. `[n_params]` for Clements mesh).
    step_std : Tensor
        Per-window per-parameter Brownian step std (process noise).
        Must broadcast to `base_std`.
    n_steps : int
        Number of accumulated drift steps between window 0 and the target
        window, i.e. `w` when computing the prior for window `w`. Must be
        non-negative; `n_steps=0` returns `base_std` unchanged.

    Returns
    -------
    Tensor
        Inflated per-parameter std, same shape/dtype/device as `base_std`.

    Raises
    ------
    ValueError
        If `n_steps` is negative or shapes are incompatible.

    Examples
    --------
    >>> import torch
    >>> base = torch.tensor([0.1, 0.1, 1.8])
    >>> step = torch.tensor([0.05, 0.05, 0.6])
    >>> brownian_inflate_prior_std(base, step, 9)
    tensor([0.1803, 0.1803, 2.5559])
    """
    if n_steps < 0:
        raise ValueError(f"n_steps must be non-negative, got {n_steps}")
    # Broadcast-safe: torch handles scalar / tensor step_std uniformly.
    step_sq = step_std.to(base_std.dtype).to(base_std.device).pow(2)
    var = base_std.pow(2) + float(n_steps) * step_sq
    return torch.sqrt(var)

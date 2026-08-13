"""Intensity-Jacobian null-space tooling for §2.3 (D) null-aware training.

The intensity likelihood Jacobian J = ∂I/∂z has rank ~79/240 at the B+A v2
init (θ=π/4, φ=0) under 1e-3 singular-value threshold. The 161-dim null
space is where Brownian drift accumulates invisibly to the controller;
training the classifier to be label-invariant across that subspace closes
the post-cal accuracy gap without changing the observation model.
"""
from __future__ import annotations

import torch

from ..calibrator.clements import (
    ClementsMesh,
    clements_unitary,
    intensity_from_unitary,
)


def intensity_jacobian_at(
    mesh: ClementsMesh,
    z_ref: torch.Tensor,
    input_field: torch.Tensor,
) -> torch.Tensor:
    """Real-valued Jacobian J = ∂I_flat/∂z at z_ref.

    Returns (n_modes², n_params) real tensor. Intensity is |U·x|² which is
    itself real, so J is real.
    """
    def f(z: torch.Tensor) -> torch.Tensor:
        U = clements_unitary(mesh, z)
        return intensity_from_unitary(U, input_field).flatten()
    return torch.autograd.functional.jacobian(f, z_ref)


def null_basis_svd(
    J: torch.Tensor, *, rel_thresh: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return (null_basis (n_params, k_null), singular_values, n_obs).

    Null basis is orthonormal columns; spans the subspace where J has
    singular values below rel_thresh · σ_max. Drift in this subspace is
    invisible to intensity observations at first order.
    """
    _, S, Vh = torch.linalg.svd(J, full_matrices=True)
    V = Vh.T  # (n_params, n_params)
    sigma_max = float(S.max().item())
    mask_obs = S > rel_thresh * sigma_max
    n_obs = int(mask_obs.sum().item())
    null_basis = V[:, n_obs:].contiguous()
    return null_basis, S, n_obs

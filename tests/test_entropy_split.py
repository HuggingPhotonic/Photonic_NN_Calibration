"""Entropy additivity under the θ / φ split.

PREREG §1 names `entropy_theta` as the primary metric. For a diagonal
Gaussian the joint entropy decomposes additively over independent blocks,
so H_θ + H_φ must equal H_full up to floating point. This pins the
`entropy_theta` quantity as well-defined and prevents silent drift if
the split indexing ever changes.
"""
from __future__ import annotations

import torch

from src.calibrator import build_clements_mesh
from src.inference.diagnostics import posterior_entropy


def test_entropy_additivity_diagonal_gaussian():
    """H(θ) + H(φ) == H(θ, φ) when the covariance is diag."""
    mesh = build_clements_mesh(n_modes=8)
    g = torch.Generator().manual_seed(0)
    std = torch.rand(mesh.n_params, generator=g) + 0.05
    theta_std, phi_std = mesh.split_params(std)

    H_full, H_full_per = posterior_entropy(std)
    H_theta, _ = posterior_entropy(theta_std)
    H_phi, _ = posterior_entropy(phi_std)

    assert abs((H_theta + H_phi) - H_full) < 1e-5
    assert abs(H_full_per - H_full / mesh.n_params) < 1e-9


def test_entropy_monotone_in_std():
    """Log-monotone: scaling std by c>1 raises entropy by N·log(c)."""
    mesh = build_clements_mesh(n_modes=4)
    g = torch.Generator().manual_seed(1)
    std = torch.rand(mesh.n_params, generator=g) + 0.1

    H0, _ = posterior_entropy(std)
    c = 2.5
    H1, _ = posterior_entropy(c * std)
    assert abs((H1 - H0) - mesh.n_params * torch.log(torch.tensor(c)).item()) < 1e-6


def test_split_indexing_matches_convention():
    """Channel convention: first n_mzi entries are θ, next n_mzi are φ.
    Regression guard in case packing order is ever flipped."""
    mesh = build_clements_mesh(n_modes=8)
    std = torch.ones(mesh.n_params)
    std[: mesh.n_mzi] = 0.1      # θ block narrow
    std[mesh.n_mzi :] = 1.8      # φ block wide

    theta_std, phi_std = mesh.split_params(std)
    H_theta, _ = posterior_entropy(theta_std)
    H_phi, _ = posterior_entropy(phi_std)
    # Wider block must have strictly larger entropy.
    assert H_phi > H_theta

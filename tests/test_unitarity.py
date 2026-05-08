"""Structural invariants of the Clements mesh.

Guards against regressions in `clements_unitary` / `intensity_from_unitary`.
Any future refactor must keep these passing — they are the physical
sanity floor (unitarity, power conservation, eye-basis plumbing).
"""
from __future__ import annotations

import torch

from src.calibrator import (
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)


def _params(mesh, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(mesh.n_params, generator=g)


def test_zero_params_gives_pure_beamsplitter_product():
    """All-zero phases: MZI block becomes [[1, i], [i, 1]]/1 (θ=0, φ=0);
    the full mesh is therefore a product of 50:50 splitters. The result
    is unitary but NOT identity — that's a property of the parametrisation.
    This test pins the shape + unitarity, not a specific matrix."""
    mesh = build_clements_mesh(n_modes=8)
    params = torch.zeros(mesh.n_params)
    U = clements_unitary(mesh, params)
    assert U.shape == (8, 8)
    U_dag_U = U.conj().transpose(-1, -2) @ U
    torch.testing.assert_close(
        U_dag_U, torch.eye(8, dtype=torch.complex64), atol=1e-5, rtol=1e-5
    )


def test_random_params_yield_unitary_matrix():
    """For any real phase vector the Clements product must be unitary."""
    for n in (4, 8, 16):
        mesh = build_clements_mesh(n_modes=n)
        for seed in range(3):
            U = clements_unitary(mesh, _params(mesh, seed))
            U_dag_U = U.conj().transpose(-1, -2) @ U
            torch.testing.assert_close(
                U_dag_U,
                torch.eye(n, dtype=torch.complex64),
                atol=1e-4, rtol=1e-4,
            )


def test_eye_basis_preserves_column_power():
    """Under the eye-basis input the observation is |U|². Each column is
    the intensity response to a single-port excitation; each column must
    sum to 1 (unitarity ⇒ power conservation per input column)."""
    mesh = build_clements_mesh(n_modes=8)
    U = clements_unitary(mesh, _params(mesh, seed=7))
    E = torch.eye(8, dtype=torch.complex64)
    I = intensity_from_unitary(U, E)
    assert I.shape == (8, 8)
    col_sums = I.sum(dim=0)
    torch.testing.assert_close(
        col_sums, torch.ones(8), atol=1e-4, rtol=1e-4
    )


def test_eye_basis_matches_squared_magnitude_of_unitary():
    """Observation under eye basis equals |U|² entry-wise."""
    mesh = build_clements_mesh(n_modes=8)
    U = clements_unitary(mesh, _params(mesh, seed=11))
    E = torch.eye(8, dtype=torch.complex64)
    I = intensity_from_unitary(U, E)
    expected = U.real.pow(2) + U.imag.pow(2)
    torch.testing.assert_close(I, expected, atol=1e-5, rtol=1e-5)


def test_single_port_collapses_to_first_column():
    """Backward-compat: single-port input probes column 0 only."""
    mesh = build_clements_mesh(n_modes=8)
    U = clements_unitary(mesh, _params(mesh, seed=13))
    e0 = torch.eye(8, dtype=torch.complex64)[:, 0]
    I = intensity_from_unitary(U, e0)
    assert I.shape == (8,)
    expected = U[:, 0].real.pow(2) + U[:, 0].imag.pow(2)
    torch.testing.assert_close(I, expected, atol=1e-5, rtol=1e-5)

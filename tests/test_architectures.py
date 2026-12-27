"""Unit tests for all four photonic neural network hardware circuit models."""

from __future__ import annotations

import torch

from porttrack import (
    ClementsMesh,
    KerrPINLayer,
    MRRWeightBank,
    ReckMesh,
    phase_invariant_fidelity,
    random_optical_probes,
    unitary_fidelity,
)


def test_clements_and_reck_exact_unitarity() -> None:
    for cls in (ClementsMesh, ReckMesh):
        mesh = cls(n_modes=8)
        rng = torch.Generator().manual_seed(3)
        z = torch.randn(mesh.state_dim, dtype=torch.float64, generator=rng)
        U = mesh.unitary(z)
        eye = torch.eye(8, dtype=torch.complex128)
        assert torch.allclose(U.conj().T @ U, eye, atol=1e-12)
        assert abs(unitary_fidelity(U, U) - 1.0) < 1e-12
        # Output-port diagonal phase gauge leaves square-law intensities and phase_invariant_fidelity invariant
        psi = torch.randn(8, dtype=torch.float64, generator=rng)
        U_twisted = torch.diag(torch.exp(1j * psi.to(torch.complex128))) @ U
        assert abs(phase_invariant_fidelity(U_twisted, U) - 1.0) < 1e-12

        probes = random_optical_probes(4, 8, seed=1)
        y = mesh.forward_probes(z, probes)
        assert y.shape == (32,)
        assert torch.all(y >= 0.0)
        J = mesh.jacobian(z, probes)
        assert J.shape == (32, mesh.state_dim)


def test_mrr_weight_bank_signed_and_differentiable() -> None:
    bank = MRRWeightBank(rows=4, cols=6, signed=True)
    assert bank.state_dim == 48
    z = torch.zeros(bank.state_dim, dtype=torch.float64)
    # Identical pos/neg drives yield exact zero balanced weight matrix
    assert torch.allclose(bank.weight_matrix(z), torch.zeros(4, 6, dtype=torch.float64), atol=1e-12)

    rng = torch.Generator().manual_seed(5)
    z_rand = 0.3 * torch.randn(bank.state_dim, dtype=torch.float64, generator=rng)
    probes = torch.eye(6, dtype=torch.float64)
    J = bank.jacobian(z_rand, probes)
    assert J.shape == (24, 48)
    assert torch.isfinite(J).all()


def test_kerr_pin_layer_forward_and_jacobian() -> None:
    pin = KerrPINLayer(n_modes=4, n_layers=3)
    assert pin.state_dim == 3 * (12 + 4)
    rng = torch.Generator().manual_seed(7)
    z = 0.2 * torch.randn(pin.state_dim, dtype=torch.float64, generator=rng)
    probes = random_optical_probes(5, 4, seed=2)
    y = pin.forward_probes(z, probes)
    J = pin.jacobian(z, probes)
    assert y.shape == (20,)
    assert J.shape == (20, pin.state_dim)
    assert torch.isfinite(J).all()

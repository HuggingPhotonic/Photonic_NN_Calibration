"""Unit tests for all five analog neural network hardware circuit models."""

from __future__ import annotations

import numpy as np
import torch

from porttrack import (
    ClementsMesh,
    Hermes2Device,
    KerrPINLayer,
    MRRWeightBank,
    PCMCrossbar,
    PCMDriftWorld,
    PCMLikeDevice,
    ReckMesh,
    phase_invariant_fidelity,
    random_optical_probes,
    unitary_fidelity,
)
from porttrack.architectures import window_drift_factors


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


def test_pcm_devices_and_aging_clock_physics() -> None:
    for dev in (PCMLikeDevice(), Hermes2Device()):
        g = np.linspace(1.0, dev.g_max, 10)
        er, er2 = window_drift_factors(dev, g, 20.0, 1000.0)
        assert np.all((er > 0.0) & (er < 1.0))
        assert np.all(er2 >= er**2 - 1e-12)

    crossbar = PCMCrossbar(in_dim=8, hidden_dim=8, out_dim=4)
    assert crossbar.state_dim == 8 * 8 + 4 * 8
    rng = torch.Generator().manual_seed(13)
    z_ref = (torch.randn(crossbar.state_dim, dtype=torch.float64, generator=rng) * 8.0).clamp(-20.0, 20.0)
    probes = torch.randn(6, 8, dtype=torch.float64, generator=rng)
    J = crossbar.jacobian(z_ref, probes)
    assert J.shape == (24, crossbar.state_dim)

    # Verify reset_clock resets cell age back to t0 whereas age_preserving retains old age
    world_pres = PCMDriftWorld(z_ref, prog_noise=False, seed=0)
    world_rst = PCMDriftWorld(z_ref, prog_noise=False, seed=0)
    world_pres.advance(10_000.0)
    world_rst.advance(10_000.0)
    du = torch.ones_like(z_ref) * 0.5
    world_pres.apply_write(du, write_mode="age_preserving")
    world_rst.apply_write(du, write_mode="reset_clock")
    assert np.all(world_pres.cell_age > 10_000.0)
    assert np.allclose(world_rst.cell_age, world_rst.device_model.t0)

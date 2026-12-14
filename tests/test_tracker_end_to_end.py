"""End-to-end closed-loop tracking and baseline regression tests."""

from __future__ import annotations

import torch

from porttrack import (
    ClementsMesh,
    ExponentialRidgeReadoutRefit,
    PortTracker,
    build_photonic_fab_prior,
    random_optical_probes,
    sample_brownian_bridge,
    unitary_fidelity,
)


def test_clements_end_to_end_fab_beats_uncalibrated_and_weak() -> None:
    mesh = ClementsMesh(n_modes=6, sigma_read=0.02, shot_coeff=0.0)
    rng = torch.Generator().manual_seed(0)
    z_ref = 0.35 * torch.randn(mesh.state_dim, dtype=torch.float64, generator=rng)
    U_ref = mesh.unitary(z_ref)
    probes = random_optical_probes(10, 6, seed=1)
    drift = mesh.sample_drift_trajectory(20, sigma_theta_step=0.015, sigma_phi_step=0.090, seed=2)
    obs_noise = torch.randn(20, 60, dtype=torch.float64, generator=rng) * 0.02

    # Uncalibrated late-10 fidelity
    z_u = z_ref.clone()
    uncal_fids = []
    for w in range(20):
        z_u = z_u + drift[w]
        uncal_fids.append(unitary_fidelity(mesh.unitary(z_u), U_ref))
    uncal_late10 = sum(uncal_fids[-10:]) / 10.0

    def score_arm(mode: str) -> float:
        prior = build_photonic_fab_prior(
            mesh.n_mzi,
            z_ref=z_ref,
            sigma_theta_step=0.015,
            sigma_phi_step=0.090,
            mode=mode,
        )
        tracker = PortTracker(mesh, prior, z_ref=z_ref)
        res = tracker.rollout(
            probes,
            drift,
            obs_noise=obs_noise,
            metric_fn=lambda z_c, _: {"fid": unitary_fidelity(mesh.unitary(z_c), U_ref)},
            seed=0,
        )
        return res.summary["late10_fid"]

    fab_fid = score_arm("FAB")
    weak_fid = score_arm("WEAK")
    assert fab_fid > uncal_late10 + 0.25
    assert fab_fid > weak_fid


def test_electronic_refit_and_brownian_bridge_boundary_conditions() -> None:
    rng = torch.Generator().manual_seed(17)
    refit = ExponentialRidgeReadoutRefit(in_dim=8, out_dim=4, ridge_alpha=1e-3, forgetting_factor=0.9)
    X = torch.randn(32, 8, dtype=torch.float64, generator=rng)
    W_true = torch.randn(8, 4, dtype=torch.float64, generator=rng)
    b_true = torch.randn(4, dtype=torch.float64, generator=rng)
    Y = X @ W_true + b_true
    refit.update(X, Y)
    pred = refit.predict(X)
    assert torch.allclose(pred, Y, atol=1e-2)

    drift_std = torch.full((12,), 0.05, dtype=torch.float64)
    step = torch.randn(12, dtype=torch.float64, generator=rng) * 0.05
    bridge = sample_brownian_bridge(drift_std, step, nodes=(0.0, 0.25, 0.5, 0.75, 1.0), seed=99)
    assert bridge.shape == (5, 12)
    assert torch.allclose(bridge[0], torch.zeros_like(step), atol=1e-12)
    assert torch.allclose(bridge[-1], step, atol=1e-12)

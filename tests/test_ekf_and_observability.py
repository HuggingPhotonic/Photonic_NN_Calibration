"""Unit tests for 64-bit whitened-SVD EKF, IEKF, NIS, Proposition 1, and Eq. (12) observability."""

from __future__ import annotations

import pytest
import torch

from porttrack import (
    NISFreezeController,
    cholesky_ekf_reference,
    compute_excess_control_risk,
    compute_nis,
    compute_observability,
    greedy_qr_probe_selection,
    iterated_ekf,
    load_foundry_prior_summary,
    screen_probe_banks,
    whitened_svd_ekf,
)


@pytest.mark.parametrize("obs_dim,state_dim", [(48, 20), (20, 20), (12, 40)])
def test_whitened_svd_matches_cholesky_all_regimes(obs_dim: int, state_dim: int) -> None:
    """Verify complementary-projector SVD EKF matches Cholesky for D > d, D == d, and D < d."""
    rng = torch.Generator().manual_seed(obs_dim * 100 + state_dim)
    J = torch.randn(obs_dim, state_dim, dtype=torch.float64, generator=rng)
    mu = torch.randn(state_dim, dtype=torch.float64, generator=rng)
    sd = torch.rand(state_dim, dtype=torch.float64, generator=rng) * 0.5 + 0.05
    h = torch.randn(obs_dim, dtype=torch.float64, generator=rng)
    y = h + 0.1 * torch.randn(obs_dim, dtype=torch.float64, generator=rng)
    sigma_obs = torch.rand(obs_dim, dtype=torch.float64, generator=rng) * 0.05 + 0.01

    post = whitened_svd_ekf(J, h, y, sigma_obs, mu, sd)
    ref_mean, ref_std = cholesky_ekf_reference(J, h, y, sigma_obs, mu, sd)

    assert torch.allclose(post.mean, ref_mean, atol=1e-10, rtol=1e-9)
    assert torch.allclose(post.std, ref_std, atol=1e-10, rtol=1e-9)
    assert post.nis >= 0.0
    assert 0.0 <= post.effective_rank <= min(obs_dim, state_dim) + 1e-8


def test_nis_matches_dense_matrix_formula() -> None:
    rng = torch.Generator().manual_seed(42)
    J = torch.randn(18, 30, dtype=torch.float64, generator=rng)
    sd = torch.rand(30, dtype=torch.float64, generator=rng) * 0.3 + 0.05
    sig = torch.rand(18, dtype=torch.float64, generator=rng) * 0.04 + 0.02
    r = torch.randn(18, dtype=torch.float64, generator=rng)

    nis_svd = compute_nis(J, torch.zeros(18, dtype=torch.float64), r, sig, sd)
    S = J @ torch.diag(sd.square()) @ J.T + torch.diag(sig.square())
    nis_dense = float((r @ torch.linalg.solve(S, r)).item() / 18.0)
    assert abs(nis_svd - nis_dense) < 1e-11


def test_iterated_ekf_exact_on_linear_model() -> None:
    rng = torch.Generator().manual_seed(9)
    A = torch.randn(24, 10, dtype=torch.float64, generator=rng)
    mu = torch.randn(10, dtype=torch.float64, generator=rng)
    sd = torch.full((10,), 0.25, dtype=torch.float64)
    y = A @ (mu + 0.1 * torch.randn(10, dtype=torch.float64, generator=rng))

    post_iekf = iterated_ekf(lambda z: A @ z, y, 0.05, mu, sd, n_iters=3, damping=0.0)
    post_ekf = whitened_svd_ekf(A, A @ mu, y, 0.05, mu, sd)
    assert torch.allclose(post_iekf.mean, post_ekf.mean, atol=1e-10)
    assert torch.allclose(post_iekf.std, post_ekf.std, atol=1e-10)


def test_proposition1_excess_control_risk_identities() -> None:
    J = torch.tensor([[1.0, 0.0], [0.5, 0.5]], dtype=torch.float64)
    mu_true = torch.tensor([0.1, -0.2], dtype=torch.float64)
    cov_true = torch.tensor([0.01, 1.0], dtype=torch.float64)

    # Matched prior has zero excess risk
    zero_ex = compute_excess_control_risk(J, 0.1, mu_true, cov_true, mu_true, cov_true)
    assert abs(zero_ex["total_excess"]) < 1e-12
    assert abs(zero_ex["first_moment_loss"]) < 1e-12
    assert abs(zero_ex["second_moment_coupling"]) < 1e-12

    # Mismatched mean + mismatched covariance gives strictly positive additive decomposition
    mm_ex = compute_excess_control_risk(
        J,
        0.1,
        mu_true,
        cov_true,
        torch.zeros(2, dtype=torch.float64),
        torch.tensor([0.505, 0.505], dtype=torch.float64),
    )
    assert mm_ex["first_moment_loss"] > 0.0
    assert mm_ex["second_moment_coupling"] > 0.0
    assert abs(mm_ex["total_excess"] - (mm_ex["first_moment_loss"] + mm_ex["second_moment_coupling"])) < 1e-12


def test_observability_and_probe_screening_and_qr() -> None:
    rng = torch.Generator().manual_seed(11)
    d = 12
    step_var = torch.cat([torch.full((6,), 0.02**2), torch.full((6,), 0.10**2)]).to(torch.float64)
    J_full = torch.randn(20, d, dtype=torch.float64, generator=rng)
    J_weak = J_full[:2].repeat(10, 1)

    rep_full = compute_observability(
        J_full,
        sigma_obs=0.05,
        step_var=step_var,
        block_slices={"theta": slice(0, 6), "phi": slice(6, 12)},
        task_gram=torch.eye(d, dtype=torch.float64),
    )
    assert 0.0 < rep_full.eta_perp_snr < 1.0
    assert abs((rep_full.eta_perp_snr + rep_full.observed_share) - 1.0) < 1e-12
    assert abs(rep_full.eta_perp_task_snr - rep_full.eta_perp_snr) < 1e-12

    ranked = screen_probe_banks({"full": J_full, "weak": J_weak}, sigma_obs=0.05, step_var=step_var)
    assert ranked[0][0] == "full"
    assert ranked[0][1].observed_share > ranked[1][1].observed_share

    cand_jacs = torch.randn(30, 4, d, dtype=torch.float64, generator=rng)
    selected = greedy_qr_probe_selection(cand_jacs, n_select=8)
    assert len(selected) == 8
    assert len(set(selected)) == 8


def test_nis_freeze_controller_triggers_and_latches() -> None:
    from porttrack import ClementsMesh, PhaseDominatedController, PortTracker, build_photonic_fab_prior, random_optical_probes
    from porttrack.core.types import PosteriorState

    ctrl = NISFreezeController(slice(0, 4), nis_threshold=2.0, consecutive_limit=2, freeze_state_estimate=True)
    z_ref = torch.zeros(8, dtype=torch.float64)
    p_low = PosteriorState(torch.ones(8, dtype=torch.float64), torch.ones(8, dtype=torch.float64), 0.9, 0.1, 4.0, 1.0)
    p_hi = PosteriorState(torch.ones(8, dtype=torch.float64), torch.ones(8, dtype=torch.float64), 3.2, 0.5, 4.0, 1.0)

    a0 = ctrl.compute_action(p_low, z_ref, window=0)
    assert a0.trigger_reason is None
    assert a0.freeze_state_estimate is False
    assert torch.allclose(a0.delta_u[:4], -torch.ones(4, dtype=torch.float64))

    ctrl.compute_action(p_hi, z_ref, window=1)
    a2 = ctrl.compute_action(p_hi, z_ref, window=2)
    assert a2.trigger_reason is not None
    assert a2.freeze_state_estimate is True
    assert torch.allclose(a2.delta_u[:4], torch.zeros(4, dtype=torch.float64))
    assert torch.allclose(a2.delta_u[4:], -torch.ones(4, dtype=torch.float64))

    # Verify PortTracker applies true Schmidt-Kalman state freeze for NISFreezeController
    # vs. state-retained block observability projection for PhaseDominatedController.
    mesh = ClementsMesh(n_modes=4, sigma_read=0.02, shot_coeff=0.0)
    z0 = torch.full((mesh.state_dim,), 0.7, dtype=torch.float64)
    probes = random_optical_probes(6, 4, seed=1)
    prior = build_photonic_fab_prior(mesh.n_mzi, z_ref=z0)
    y_perturbed = mesh.forward_probes(z0 + 0.35, probes)

    sk_ctrl = NISFreezeController(mesh.block_slices["theta"], nis_threshold=0.01, consecutive_limit=1, freeze_state_estimate=True)
    t_sk = PortTracker(mesh, prior, z_ref=z0, controller=sk_ctrl)
    prior_th_before = t_sk.prior_mean[mesh.block_slices["theta"]].clone()
    rep_sk = t_sk.step(y_perturbed, probes)
    assert rep_sk.action.freeze_state_estimate is True
    assert torch.allclose(rep_sk.posterior.mean[mesh.block_slices["theta"]], prior_th_before)
    assert torch.allclose(rep_sk.action.delta_u[mesh.block_slices["theta"]], torch.zeros_like(prior_th_before))

    pd_ctrl = PhaseDominatedController(mesh.block_slices["theta"], tau_theta=100.0, tau_phi=0.1)
    t_pd = PortTracker(mesh, prior, z_ref=z0, controller=pd_ctrl)
    rep_pd = t_pd.step(y_perturbed, probes)
    assert rep_pd.action.freeze_state_estimate is False
    assert not torch.allclose(rep_pd.posterior.mean[mesh.block_slices["theta"]], prior_th_before)
    # Exact match against L V diag(s^2 / (s^2 + tau)) V^T L^{-1} d_wrap
    post = rep_pd.posterior
    assert post.prior_std is not None and post.svd_s is not None and post.svd_vh is not None
    d_raw = z0 - post.mean
    d_wrap = torch.remainder(d_raw + torch.pi, 2.0 * torch.pi) - torch.pi
    d_wrap[mesh.block_slices["theta"]] = torch.remainder(d_raw[mesh.block_slices["theta"]] + 2.0 * torch.pi, 4.0 * torch.pi) - 2.0 * torch.pi
    s2 = post.svd_s.square()
    ref_phi = post.prior_std * (post.svd_vh.T @ ((s2 / (s2 + 0.1)) * (post.svd_vh @ (d_wrap / post.prior_std))))
    ref_th = post.prior_std * (post.svd_vh.T @ ((s2 / (s2 + 100.0)) * (post.svd_vh @ (d_wrap / post.prior_std))))
    ref_u = ref_phi.clone()
    ref_u[mesh.block_slices["theta"]] = ref_th[mesh.block_slices["theta"]]
    assert torch.allclose(rep_pd.action.delta_u, ref_u, atol=1e-12, rtol=1e-11)
    assert rep_pd.action.delta_u[mesh.block_slices["theta"]].norm() < rep_pd.action.delta_u[mesh.block_slices["phi"]].norm()


def test_bundled_foundry_prior_json_loads() -> None:
    th = load_foundry_prior_summary("theta_cpl")
    assert abs(th["theta_gaussian"]["std"] - 0.0952569) < 1e-5
    mrr = load_foundry_prior_summary("mrr")
    assert abs(mrr["lambda_res_nm"]["std"] - 1.7359) < 1e-3

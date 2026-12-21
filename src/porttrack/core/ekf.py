"""Numerically stable 64-bit whitened-SVD EKF, IEKF, NIS, and Proposition 1 risk diagnostics.

Implements the exact linearised Gaussian posterior used across all sub-second
photonic (MZI) and electronic (PCM crossbar) tracking benchmarks in:
  *Physics-informed sparse tracking of drifting analog neural networks* (2026).

Key numerical property
----------------------
Per-coordinate posterior variance is computed in complementary-projector form:

    var_j = sigma_{j}^2 * (1 - sum_k V_{jk}^2 * s_k^2 / (1 + s_k^2)),

where ``A = U diag(s) V^T`` is the reduced SVD of the whitened Jacobian
``A = Sigma_obs^{-1/2} J diag(sigma)``. This expression is algebraically
identical to ``sigma_j^2 sum_k V_{jk}^2 / (1 + s_k^2)`` when ``D >= d``, and
remains exact in the underdetermined regime ``D < d`` (e.g., PCM crossbars
with ``D = 120 < d = 416``), where the naive form drops null-space variance.
"""

from __future__ import annotations

import time
from typing import Callable

import torch

from .types import PosteriorState


def _as_noise_vector(sigma_obs: float | torch.Tensor, obs_dim: int, device: torch.device) -> torch.Tensor:
    if isinstance(sigma_obs, (int, float)):
        return torch.full((obs_dim,), float(sigma_obs), dtype=torch.float64, device=device)
    vec = sigma_obs.detach().to(dtype=torch.float64, device=device).reshape(-1)
    if vec.numel() == 1:
        return vec.expand(obs_dim).clone()
    if vec.numel() != obs_dim:
        raise ValueError(f"Expected sigma_obs of length {obs_dim}, got {vec.numel()}")
    return vec


def compute_nis(
    J: torch.Tensor,
    y_pred: torch.Tensor,
    y_obs: torch.Tensor,
    sigma_obs: float | torch.Tensor,
    prior_std: torch.Tensor,
) -> float:
    """Exact normalized innovation squared ``NIS = r^T (J Sigma^- J^T + Sigma_obs)^{-1} r / D``.

    Uses the whitened-SVD identity
    ``r_w^T (I + A A^T)^{-1} r_w = ||r_w||^2 - sum_k (s_k^2 / (1 + s_k^2)) (u_k^T r_w)^2``
    so no ``D x D`` matrix inversion is ever formed.
    """
    J64 = J.detach().to(torch.float64)
    y_p = y_pred.detach().to(torch.float64).reshape(-1)
    y_o = y_obs.detach().to(torch.float64).reshape(-1)
    sc = prior_std.detach().to(torch.float64).reshape(-1)
    obs_dim = y_o.numel()
    wr = 1.0 / _as_noise_vector(sigma_obs, obs_dim, J64.device).clamp_min(1e-12)

    A = (J64 * wr.unsqueeze(1)) * sc.unsqueeze(0)
    U, sv, _ = torch.linalg.svd(A, full_matrices=False)
    r_w = wr * (y_o - y_p)
    s2 = sv.square()
    proj = U.T @ r_w
    quad = torch.dot(r_w, r_w) - torch.sum((s2 / (1.0 + s2)) * proj.square())
    return float(quad.clamp_min(0.0).item() / obs_dim)


def whitened_svd_ekf(
    J: torch.Tensor,
    y_pred: torch.Tensor,
    y_obs: torch.Tensor,
    sigma_obs: float | torch.Tensor,
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
) -> PosteriorState:
    """One-step 64-bit whitened-SVD Extended Kalman Filter update.

    Parameters
    ----------
    J:
        Port Jacobian ``dh/dz`` evaluated at ``prior_mean``, shape ``(D, d)``.
    y_pred:
        Predicted port response ``h(prior_mean)``, shape ``(D,)``.
    y_obs:
        Measured port response ``y_w``, shape ``(D,)``.
    sigma_obs:
        Scalar or per-measurement noise standard deviation (shape ``(D,)``).
    prior_mean, prior_std:
        Diagonal Gaussian prior parameters of shape ``(d,)``.

    Returns
    -------
    PosteriorState
        Float64 posterior mean, marginal std, NIS, innovation norm, effective
        rank ``d_eff = sum_k s_k^2 / (1 + s_k^2)``, and CPU wall time in ms.
    """
    t0 = time.perf_counter()
    J64 = J.detach().to(torch.float64)
    h64 = y_pred.detach().to(torch.float64).reshape(-1)
    y64 = y_obs.detach().to(torch.float64).reshape(-1)
    mu64 = prior_mean.detach().to(torch.float64).reshape(-1)
    sc64 = prior_std.detach().to(torch.float64).reshape(-1)

    obs_dim, state_dim = J64.shape
    if mu64.numel() != state_dim or sc64.numel() != state_dim:
        raise ValueError(
            f"Dimension mismatch: J is ({obs_dim}, {state_dim}), "
            f"prior_mean is ({mu64.numel()},), prior_std is ({sc64.numel()},)."
        )

    wr = 1.0 / _as_noise_vector(sigma_obs, obs_dim, J64.device).clamp_min(1e-12)
    A = (J64 * wr.unsqueeze(1)) * sc64.unsqueeze(0)
    U, sv, Vh = torch.linalg.svd(A, full_matrices=False)

    s2 = sv.square()
    denom = 1.0 + s2
    r_w = wr * (y64 - h64)
    proj = U.T @ r_w

    gain = sv / denom
    u_whitened = Vh.T @ (gain * proj)
    post_mean = mu64 + sc64 * u_whitened

    # Exact complementary-projector variance (valid for both D >= d and D < d)
    shrink = (Vh.T.square() @ (s2 / denom)).clamp(0.0, 1.0 - 1e-15)
    post_std = sc64 * torch.sqrt(1.0 - shrink)

    nis_quad = torch.dot(r_w, r_w) - torch.sum((s2 / denom) * proj.square())
    nis = float(nis_quad.clamp_min(0.0).item() / obs_dim)
    d_eff = float(torch.sum(s2 / denom).item())
    res_norm = float(torch.linalg.vector_norm(y64 - h64).item())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PosteriorState(
        mean=post_mean,
        std=post_std,
        nis=nis,
        residual_norm=res_norm,
        effective_rank=d_eff,
        elapsed_ms=elapsed_ms,
        n_iters=1,
        prior_std=sc64,
        svd_s=sv,
        svd_vh=Vh,
    )


def cholesky_ekf_reference(
    J: torch.Tensor,
    y_pred: torch.Tensor,
    y_obs: torch.Tensor,
    sigma_obs: float | torch.Tensor,
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Information-form float64 Cholesky solve used as a numerical reference."""
    J64 = J.detach().to(torch.float64)
    h64 = y_pred.detach().to(torch.float64).reshape(-1)
    y64 = y_obs.detach().to(torch.float64).reshape(-1)
    mu64 = prior_mean.detach().to(torch.float64).reshape(-1)
    sc64 = prior_std.detach().to(torch.float64).reshape(-1)
    obs_dim = y64.numel()

    inv_var = 1.0 / _as_noise_vector(sigma_obs, obs_dim, J64.device).clamp_min(1e-12).square()
    Js = J64 * inv_var.sqrt().unsqueeze(1)
    info = Js.T @ Js
    info.diagonal().add_(1.0 / sc64.clamp_min(1e-12).square())
    rhs = J64.T @ (inv_var * (y64 - h64))
    L = torch.linalg.cholesky(info)
    post_mean = mu64 + torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
    post_std = torch.cholesky_inverse(L).diagonal().clamp_min(0.0).sqrt()
    return post_mean, post_std


def iterated_ekf(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    y_obs: torch.Tensor,
    sigma_obs: float | torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
    *,
    n_iters: int = 3,
    damping: float = 1e-8,
    step_scale: float = 1.0,
) -> PosteriorState:
    """Iterated Extended Kalman Filter (damped Gauss-Newton relinearization).

    Linearizes ``forward_fn`` at the running iterate ``z_k`` while preserving
    the exact prior-relative offset ``(prior_mean - z_k)`` at every iteration.
    """
    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}")

    t0 = time.perf_counter()
    y64 = y_obs.detach().to(torch.float64).reshape(-1)
    mu64 = prior_mean.detach().to(torch.float64).reshape(-1)
    sc64 = prior_std.detach().to(torch.float64).reshape(-1)
    z_k = mu64.clone()
    obs_dim = y64.numel()
    nis = 0.0
    d_eff = 0.0
    res_norm = 0.0
    post_std = sc64.clone()

    sv_final: torch.Tensor | None = None
    vh_final: torch.Tensor | None = None

    for it in range(n_iters):
        y_k = forward_fn(z_k).detach().to(torch.float64).reshape(-1)
        J_k = torch.func.jacfwd(forward_fn)(z_k).detach().to(torch.float64)
        if J_k.dim() == 1:
            J_k = J_k.unsqueeze(0)

        sig_r = sigma_obs(y_k) if callable(sigma_obs) else sigma_obs
        sig_vec = _as_noise_vector(sig_r, obs_dim, z_k.device).clamp_min(1e-12)
        if it == 0:
            nis = compute_nis(J_k, y_k, y64, sig_vec, sc64)

        inv_r = 1.0 / sig_vec.square()
        inv_p = 1.0 / sc64.clamp_min(1e-12).square()
        Js = J_k * inv_r.sqrt().unsqueeze(1)
        omega = Js.T @ Js
        omega.diagonal().add_(inv_p + damping)
        rhs = inv_p * (mu64 - z_k) + J_k.T @ (inv_r * (y64 - y_k))

        L = torch.linalg.cholesky(omega)
        delta = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
        z_k = z_k + step_scale * delta
        res_norm = float(torch.linalg.vector_norm(y64 - y_k).item())

        if it == n_iters - 1:
            post_std = torch.cholesky_inverse(L).diagonal().clamp_min(0.0).sqrt()
            A = (J_k / sig_vec.unsqueeze(1)) * sc64.unsqueeze(0)
            _, sv_final, vh_final = torch.linalg.svd(A, full_matrices=False)
            s2 = sv_final.square()
            d_eff = float(torch.sum(s2 / (1.0 + s2)).item())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PosteriorState(
        mean=z_k,
        std=post_std,
        nis=nis,
        residual_norm=res_norm,
        effective_rank=d_eff,
        elapsed_ms=elapsed_ms,
        n_iters=n_iters,
        prior_std=sc64,
        svd_s=sv_final,
        svd_vh=vh_final,
    )


def compute_excess_control_risk(
    J: torch.Tensor,
    sigma_obs: float | torch.Tensor,
    mu_true: torch.Tensor,
    cov_true: torch.Tensor,
    mu_assumed: torch.Tensor,
    cov_assumed: torch.Tensor,
    weight_matrix: torch.Tensor | None = None,
) -> dict[str, float]:
    """Exact one-step excess control risk decomposition (Proposition 1).

    Computes:
      ``E[delta_q^{+T} M delta_q^+] - E[delta_*^{+T} M delta_*^+]``
        ``= first_moment_loss + second_moment_coupling >= 0``.

    Supports arbitrary dense or diagonal positive-definite ``cov_true`` and
    ``cov_assumed`` (accepting either 1-D variance vectors or 2-D matrices).
    """
    J64 = J.detach().to(torch.float64)
    obs_dim, d = J64.shape
    sig_vec = _as_noise_vector(sigma_obs, obs_dim, J64.device).clamp_min(1e-12)
    F = (J64 / sig_vec.unsqueeze(1)).T @ (J64 / sig_vec.unsqueeze(1))

    Sig_star = torch.diag(cov_true.to(torch.float64)) if cov_true.dim() == 1 else cov_true.to(torch.float64)
    Sig_q = torch.diag(cov_assumed.to(torch.float64)) if cov_assumed.dim() == 1 else cov_assumed.to(torch.float64)
    M = torch.eye(d, dtype=torch.float64, device=J64.device) if weight_matrix is None else weight_matrix.to(torch.float64)

    inv_Sig_star = torch.linalg.inv(Sig_star)
    inv_Sig_q = torch.linalg.inv(Sig_q)
    C_star = torch.linalg.inv(inv_Sig_star + F)
    C_q = torch.linalg.inv(inv_Sig_q + F)

    dmu = (mu_assumed.to(torch.float64) - mu_true.to(torch.float64)).reshape(-1)
    v = C_q @ (inv_Sig_q @ dmu)
    first_moment_loss = float((v @ (M @ v)).item())

    diff = C_q - C_star
    mid = F @ Sig_star @ F + F
    second_moment_coupling = float(torch.trace(M @ diff @ mid @ diff).item())
    optimal_risk = float(torch.trace(M @ C_star).item())
    total_excess = first_moment_loss + second_moment_coupling

    return {
        "optimal_risk": optimal_risk,
        "assumed_risk": optimal_risk + total_excess,
        "total_excess": total_excess,
        "first_moment_loss": first_moment_loss,
        "second_moment_coupling": second_moment_coupling,
    }

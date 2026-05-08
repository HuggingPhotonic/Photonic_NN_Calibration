"""Full-rank Gaussian variational family, for PREREG §10.8 F3.

The pilot diagonal VI approximates q(z) = N(μ, diag(σ²)). For F3 we
compare the diagonal approximation against a full-rank Cholesky
parametrization q_full(z) = N(μ, LL^T), so the paper can report the
bias the diagonal assumption introduces on the primary metric
(entropy_theta) and on the prior-to-posterior KL.

This module is intentionally DECOUPLED from ClementsCalibrator: it
exposes only a functional API (`fit_vi_full_rank`) that takes an
elbo_fn closure with signature elbo_fn(mean, L). That keeps the
existing diagonal code path untouched — F3 is a side-by-side reference,
not a replacement.

Mathematics:
    z   ~ N(μ_q, Σ_q),  Σ_q = L L^T  (L lower-triangular, diag(L) > 0)
    z_i = μ_q + L · ε_i,  ε_i ~ N(0, I_d)   (reparametrization)
    H(q_full) = 0.5·d·log(2πe) + log|L|,   log|L| = Σ_i log L_ii
    KL(q_full || N(μ_p, diag(σ_p²))):
        = 0.5 · [ tr(L L^T / σ_p²) + (μ_q − μ_p)^T diag(1/σ_p²) (μ_q − μ_p)
                  − d + 2·Σ log σ_p − 2·Σ log L_ii ]
    KL(q_diag || q_full) and KL(q_full || q_diag) are closed-form
    (both Gaussian): see `kl_diag_to_full` / `kl_full_to_diag`.
"""
from __future__ import annotations

import math
from typing import Callable

import torch

from .base import ELBOTolerance, VIConvergenceReport


# -------------------- Cholesky parametrization helpers --------------------


def make_L(d: int, log_diag: torch.Tensor, off_tril: torch.Tensor) -> torch.Tensor:
    """Rebuild a (d, d) lower-triangular L from (log_diag, off_tril).

    L_ii = exp(log_diag_i)        (strictly positive → Σ_q positive-definite)
    L_ij = off_tril[flat(i,j)]    for i > j (strictly-lower entries)
    L_ij = 0                       for j > i

    off_tril is the flat concatenation in torch.tril_indices(d, d, offset=-1)
    order: row-major over strict-lower entries.
    """
    if log_diag.shape != (d,):
        raise ValueError(f"log_diag shape {log_diag.shape} != ({d},)")
    n_off = d * (d - 1) // 2
    if off_tril.shape != (n_off,):
        raise ValueError(f"off_tril shape {off_tril.shape} != ({n_off},)")
    L = torch.zeros((d, d), dtype=log_diag.dtype, device=log_diag.device)
    if d > 1:
        idx = torch.tril_indices(d, d, offset=-1, device=log_diag.device)
        L[idx[0], idx[1]] = off_tril
    L = L + torch.diag(torch.exp(log_diag))
    return L


def sample_full_rank(
    mean: torch.Tensor,
    L: torch.Tensor,
    n_mc: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw n_mc samples from N(mean, L L^T) via the reparametrization trick.

    Returns a (n_mc, d) tensor. The generator-seeded eps draw matches the
    diagonal-VI convention in `inference/vi.py` so paired comparison across
    (diag, full-rank) on the same seed/window consumes an identical eps
    stream up to the affine transformation.
    """
    d = mean.shape[0]
    eps = torch.randn((n_mc, d), generator=generator, device=mean.device, dtype=mean.dtype)
    return mean.unsqueeze(0) + eps @ L.T


def entropy_mvn(L: torch.Tensor) -> torch.Tensor:
    """H(N(·, LL^T)) = 0.5·d·log(2πe) + log|L|."""
    d = L.shape[-1]
    return 0.5 * d * math.log(2.0 * math.pi * math.e) + torch.diagonal(L).abs().log().sum()


# -------------------- Closed-form KL / divergence helpers -----------------


def kl_full_to_diag_prior(
    q_mean: torch.Tensor,
    q_L: torch.Tensor,
    p_mean: torch.Tensor,
    p_std: torch.Tensor,
) -> torch.Tensor:
    """KL( N(q_mean, q_L q_L^T) || N(p_mean, diag(p_std²)) ).

    Equivalent to the block in `_kl_diag_gaussian` but with a non-diagonal
    q-covariance. Used as the KL term in the full-rank ELBO (the prior
    is always diagonal in this pilot).
    """
    d = q_mean.shape[0]
    p_var_inv = p_std.pow(-2)
    # diag(q_L q_L^T)_i = ||q_L[i, :]||² (row-wise squared norm)
    q_cov_diag = q_L.pow(2).sum(dim=-1)
    trace_term = (p_var_inv * q_cov_diag).sum()
    mean_diff_term = (p_var_inv * (q_mean - p_mean).pow(2)).sum()
    log_det_p = 2.0 * p_std.log().sum()
    log_det_q = 2.0 * torch.diagonal(q_L).abs().log().sum()
    return 0.5 * (trace_term + mean_diff_term - d + log_det_p - log_det_q)


def kl_diag_to_full(
    q_mean: torch.Tensor,
    q_std: torch.Tensor,
    p_mean: torch.Tensor,
    p_L: torch.Tensor,
) -> torch.Tensor:
    """KL( N(q_mean, diag(q_std²)) || N(p_mean, p_L p_L^T) ).

    Uses (p_L p_L^T)⁻¹ via triangular solve — no explicit inverse.
    Note both covariances are invertible (p_L has strictly-positive
    diagonal; q_std > 0) so the expression is well-defined.
    """
    d = q_mean.shape[0]
    # y = p_L⁻¹ (q_mean − p_mean)  →  (q − p)^T Σ_p⁻¹ (q − p) = y^T y
    diff = (q_mean - p_mean).unsqueeze(-1)
    y = torch.linalg.solve_triangular(p_L, diff, upper=False).squeeze(-1)
    mean_term = y.pow(2).sum()
    # diag(Σ_p⁻¹) = sum_k [p_L⁻¹]_ki² (column-wise squared norms of p_L⁻¹)
    eye = torch.eye(d, device=p_L.device, dtype=p_L.dtype)
    p_L_inv = torch.linalg.solve_triangular(p_L, eye, upper=False)
    sigma_p_inv_diag = p_L_inv.pow(2).sum(dim=0)
    trace_term = (q_std.pow(2) * sigma_p_inv_diag).sum()
    log_det_p = 2.0 * torch.diagonal(p_L).abs().log().sum()
    log_det_q = 2.0 * q_std.log().sum()
    return 0.5 * (trace_term + mean_term - d + log_det_p - log_det_q)


def kl_full_to_diag_q(
    q_mean: torch.Tensor,
    q_L: torch.Tensor,
    p_mean: torch.Tensor,
    p_std: torch.Tensor,
) -> torch.Tensor:
    """KL( N(q_mean, q_L q_L^T) || N(p_mean, diag(p_std²)) ).

    Same formula as `kl_full_to_diag_prior` but named for the role of
    measuring how the full-rank posterior differs from a diagonal *q*
    reference rather than a diagonal prior. Kept as a distinct symbol
    so call-sites can state intent.
    """
    return kl_full_to_diag_prior(q_mean, q_L, p_mean, p_std)


# -------------------- VI optimizer -----------------------------------------


def fit_vi_full_rank(
    init_mean: torch.Tensor,
    init_log_diag: torch.Tensor,
    init_off_tril: torch.Tensor,
    elbo_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    tolerance: ELBOTolerance,
    *,
    lr: float = 5e-3,
    clip_grad_norm: float | None = 10.0,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, VIConvergenceReport]:
    """Full-rank analogue of `src.inference.vi.fit_vi`.

    Same convergence criterion (§9 A1-e OLS slope on smoothed ELBO). Same
    Adam + grad-clipping. Variational params are (mean, log_diag, off_tril).
    Returns (mean*, L*, report) where L* is reconstructed from the
    optimized (log_diag, off_tril). The caller can recover Σ_q = L L^T.

    elbo_fn is called with (mean, L) each step so the downstream
    likelihood evaluation can work with L directly (for the
    reparametrization z = mean + L·ε).
    """
    d = init_mean.shape[0]
    if device is None:
        device = init_mean.device
    mean = init_mean.detach().clone().to(device).requires_grad_(True)
    log_diag = init_log_diag.detach().clone().to(device).requires_grad_(True)
    off_tril = init_off_tril.detach().clone().to(device).requires_grad_(True)

    opt = torch.optim.Adam([mean, log_diag, off_tril], lr=lr)

    trace: list[float] = []
    smoothing = max(1, tolerance.smoothing)
    window_means: list[float] = []
    reason = "max_steps_reached"
    converged = False

    for step in range(1, tolerance.max_steps + 1):
        opt.zero_grad()
        L = make_L(d, log_diag, off_tril)
        elbo = elbo_fn(mean, L)
        loss = -elbo
        loss.backward()
        if clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_([mean, log_diag, off_tril], clip_grad_norm)
        opt.step()

        elbo_val = float(elbo.detach().item())
        trace.append(elbo_val)

        if step % smoothing == 0:
            window_means.append(sum(trace[-smoothing:]) / smoothing)

        if step < tolerance.min_steps:
            continue
        if len(window_means) < tolerance.patience_steps + 1:
            continue

        recent = window_means[-(tolerance.patience_steps + 1):]
        n = len(recent)
        x_mean = (n - 1) / 2.0
        y_mean = sum(recent) / n
        num = 0.0
        den = 0.0
        for i, v in enumerate(recent):
            dx = i - x_mean
            num += dx * (v - y_mean)
            den += dx * dx
        slope = num / max(den, 1e-12)
        slope_rel = abs(slope) / max(abs(y_mean), 1e-12)
        if slope_rel < tolerance.rel_tol:
            converged = True
            reason = "slope_rel_patience"
            break

    final_elbo = trace[-1] if trace else float("-inf")
    with torch.no_grad():
        L_star = make_L(d, log_diag, off_tril)
    report = VIConvergenceReport(
        converged=converged,
        steps_taken=len(trace),
        final_elbo=final_elbo,
        elbo_trace=trace,
        reason=reason,
    )
    return mean.detach(), L_star.detach(), report


__all__ = [
    "make_L",
    "sample_full_rank",
    "entropy_mvn",
    "kl_full_to_diag_prior",
    "kl_diag_to_full",
    "kl_full_to_diag_q",
    "fit_vi_full_rank",
]

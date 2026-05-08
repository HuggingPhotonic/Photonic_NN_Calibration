"""Block-diagonal Gaussian variational family optimizer.

Sits alongside `src.inference.vi.fit_vi` (mean-field diagonal) and
`src.calibrator.full_rank.fit_vi_full_rank` (single full-rank block)
as a third option: Σ_q is block-diagonal with one lower-triangular
Cholesky factor per block. Used by ClementsCalibrator.fit_window when
vi_family='blockdiag', so each Clements column gets within-column
covariance while between-column parameters stay independent.

Parametrization per block of size d_b:
    L_b = diag(exp(log_diag_b)) + strict_tril(off_tril_b)
    Σ_b = L_b L_b^T
`log_diag_b` is (d_b,), `off_tril_b` is (d_b*(d_b-1)/2,) flat.

Reparametrized sample for block b:
    z_b = μ_b + L_b · ε_b,  ε_b ~ N(0, I_{d_b})

KL against a diagonal prior p = N(μ_p, diag(σ_p²)) is closed-form and
decomposes over blocks:
    KL(q || p) = Σ_b KL_b,
    KL_b = 0.5 [ Σ_{i∈b} Σ_b[i,i]/σ_p[i]²
               + Σ_{i∈b} ((μ_b[i] − μ_p[i])/σ_p[i])²
               - d_b
               + 2 Σ_{i∈b} log σ_p[i]
               - 2 Σ_k log L_b[k,k] ]
where Σ_b[i,i] = Σ_k L_b[i,k]² (row-wise squared norm of L_b).

The optimizer uses the SAME convergence criterion as `fit_vi` (§9 A1-e
OLS-slope on smoothed ELBO windows), so paired `--vi-family meanfield`
vs `--vi-family blockdiag` runs differ only in the posterior family.
"""
from __future__ import annotations

from typing import Callable, Sequence

import torch

from ..calibrator.base import ELBOTolerance, VIConvergenceReport


# -------------------- Block-Cholesky helpers -----------------------------


def make_block_L(
    block_sizes: Sequence[int],
    log_diag_flat: torch.Tensor,
    off_tril_flat: torch.Tensor,
) -> list[torch.Tensor]:
    """Rebuild per-block lower-triangular Cholesky factors.

    `log_diag_flat` is a length-sum(block_sizes) tensor of log-diagonals
    concatenated block-wise. `off_tril_flat` is a length-sum(d_b*(d_b-1)/2)
    tensor of strict-lower-triangular entries (row-major) concatenated
    block-wise. Returns `L_blocks` = list of (d_b, d_b) tensors.

    Keeping the parameters in two flat tensors (rather than ragged lists)
    lets Adam update them as single tensors; we rebuild the per-block
    matrices on every step. That is cheap at d_b ≤ 16.
    """
    L_blocks: list[torch.Tensor] = []
    diag_ptr = 0
    off_ptr = 0
    for d_b in block_sizes:
        d_b = int(d_b)
        ld = log_diag_flat[diag_ptr : diag_ptr + d_b]
        n_off = d_b * (d_b - 1) // 2
        ot = off_tril_flat[off_ptr : off_ptr + n_off]
        L = torch.zeros((d_b, d_b), dtype=log_diag_flat.dtype, device=log_diag_flat.device)
        if d_b > 1:
            idx = torch.tril_indices(d_b, d_b, offset=-1, device=log_diag_flat.device)
            L[idx[0], idx[1]] = ot
        L = L + torch.diag(torch.exp(ld))
        L_blocks.append(L)
        diag_ptr += d_b
        off_ptr += n_off
    return L_blocks


def assemble_z_from_blocks(
    mean: torch.Tensor,
    L_blocks: list[torch.Tensor],
    block_indices: Sequence[torch.Tensor],
    eps_blocks: list[torch.Tensor],
) -> torch.Tensor:
    """Reparametrized draw z ∈ R^d assembled from per-block (μ_b + L_b ε_b).

    `block_indices[b]` gives the index mapping into the full 1-D parameter
    vector for block b. `eps_blocks[b]` is a (d_b,) tensor. The global
    draw is z = mean clone with z[block_indices[b]] overwritten by
    μ_b + L_b ε_b; `mean` itself provides the values at any indices not
    covered by the blocks (should be none in the intended use).
    """
    z = mean.clone()
    for b, L_b in enumerate(L_blocks):
        idx = block_indices[b]
        mu_b = mean[idx]
        z_b = mu_b + L_b @ eps_blocks[b]
        z = z.clone()
        z[idx] = z_b
    return z


def block_diag_cov_diag(L_blocks: list[torch.Tensor]) -> list[torch.Tensor]:
    """Σ_b[i,i] = ||L_b[i, :]||² per block (row-wise squared norms).

    Returned as a list of per-block (d_b,) tensors so the caller can
    scatter into a full-d marginal-std vector or summarize per-block.
    """
    return [L_b.pow(2).sum(dim=-1) for L_b in L_blocks]


def kl_block_diag_to_diag_prior(
    q_mean: torch.Tensor,
    L_blocks: list[torch.Tensor],
    block_indices: Sequence[torch.Tensor],
    p_mean: torch.Tensor,
    p_std: torch.Tensor,
) -> torch.Tensor:
    """KL( q block-diag || p diagonal ), decomposed over blocks.

    Each block's contribution matches `kl_full_to_diag_prior` in
    `src.calibrator.full_rank` but restricted to the block's indices.
    Since p is diagonal, the block-diagonal structure of Σ_q makes the
    cross-block terms zero; the total is the sum of per-block KLs.
    """
    kl_total = torch.zeros((), dtype=q_mean.dtype, device=q_mean.device)
    for b, L_b in enumerate(L_blocks):
        idx = block_indices[b]
        d_b = L_b.shape[-1]
        mu_b = q_mean[idx]
        p_mu_b = p_mean[idx]
        p_std_b = p_std[idx]
        p_var_inv_b = p_std_b.pow(-2)
        q_cov_diag_b = L_b.pow(2).sum(dim=-1)  # Σ_b[i,i]
        trace_term = (p_var_inv_b * q_cov_diag_b).sum()
        mean_diff_term = (p_var_inv_b * (mu_b - p_mu_b).pow(2)).sum()
        log_det_p_b = 2.0 * p_std_b.log().sum()
        log_det_q_b = 2.0 * torch.diagonal(L_b).abs().log().sum()
        kl_total = kl_total + 0.5 * (
            trace_term + mean_diff_term - d_b + log_det_p_b - log_det_q_b
        )
    return kl_total


# -------------------- VI optimizer -----------------------------------------


def fit_vi_blockdiag(
    init_mean: torch.Tensor,
    init_log_diag_flat: torch.Tensor,
    init_off_tril_flat: torch.Tensor,
    block_sizes: Sequence[int],
    elbo_fn: Callable[[torch.Tensor, list[torch.Tensor]], torch.Tensor],
    tolerance: ELBOTolerance,
    *,
    lr: float = 5e-3,
    clip_grad_norm: float | None = 10.0,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor], VIConvergenceReport]:
    """Block-diagonal-Gaussian analogue of `src.inference.vi.fit_vi`.

    elbo_fn is called as elbo_fn(mean, L_blocks) — the caller owns the
    reparametrized sampling and the KL computation, which keeps this
    function pure in the same sense as `fit_vi_full_rank`.

    Returns (mean*, L_blocks*, report). Convergence criterion is the §9
    A1-e slope test on smoothed ELBO, matching `fit_vi` exactly so paired
    (meanfield ↔ blockdiag) comparisons use identical stopping rules.
    """
    if device is None:
        device = init_mean.device
    mean = init_mean.detach().clone().to(device).requires_grad_(True)
    log_diag_flat = init_log_diag_flat.detach().clone().to(device).requires_grad_(True)
    off_tril_flat = init_off_tril_flat.detach().clone().to(device).requires_grad_(True)

    opt = torch.optim.Adam([mean, log_diag_flat, off_tril_flat], lr=lr)

    trace: list[float] = []
    smoothing = max(1, tolerance.smoothing)
    window_means: list[float] = []
    reason = "max_steps_reached"
    converged = False

    for step in range(1, tolerance.max_steps + 1):
        opt.zero_grad()
        L_blocks = make_block_L(block_sizes, log_diag_flat, off_tril_flat)
        elbo = elbo_fn(mean, L_blocks)
        loss = -elbo
        loss.backward()
        if clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                [mean, log_diag_flat, off_tril_flat], clip_grad_norm
            )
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
        L_blocks_star = make_block_L(block_sizes, log_diag_flat, off_tril_flat)
    report = VIConvergenceReport(
        converged=converged,
        steps_taken=len(trace),
        final_elbo=final_elbo,
        elbo_trace=trace,
        reason=reason,
    )
    return mean.detach(), [L.detach() for L in L_blocks_star], report


__all__ = [
    "make_block_L",
    "assemble_z_from_blocks",
    "block_diag_cov_diag",
    "kl_block_diag_to_diag_prior",
    "fit_vi_blockdiag",
]

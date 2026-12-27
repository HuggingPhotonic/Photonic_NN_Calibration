"""Threshold-free boundary observability (Equation 6), probe screening, and QR probe selection."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import scipy.linalg
import torch

from .types import ObservabilityReport


def compute_observability(
    J: torch.Tensor,
    sigma_obs: float | torch.Tensor,
    step_var: torch.Tensor,
    *,
    block_slices: Mapping[str, slice] | None = None,
    task_gram: torch.Tensor | None = None,
) -> ObservabilityReport:
    """Compute threshold-free SNR-weighted unresolved drift shares (Equation 6).

    Evaluates:
      ``eta_{perp,SNR} = tr(Sigma_step (I + Sigma_step^{1/2} F Sigma_step^{1/2})^{-1}) / tr(Sigma_step)``
      ``d_eff          = d - tr((I + Sigma_step^{1/2} F Sigma_step^{1/2})^{-1})``

    and optionally the per-block unresolved shares and task-weighted share
    ``eta_{perp,task}^{SNR}`` using a matrix-free reduced SVD of
    ``A = Sigma_obs^{-1/2} J Sigma_step^{1/2}`` (no ``d x d`` matrix inversion).
    """
    J64 = J.detach().to(torch.float64)
    obs_dim, state_dim = J64.shape
    sv_var = step_var.detach().to(torch.float64).reshape(-1)
    if sv_var.numel() != state_dim:
        raise ValueError(f"step_var has length {sv_var.numel()}, expected {state_dim}")

    if isinstance(sigma_obs, (int, float)):
        wr = torch.full((obs_dim,), 1.0 / max(float(sigma_obs), 1e-12), dtype=torch.float64, device=J64.device)
    else:
        wr = 1.0 / sigma_obs.detach().to(torch.float64).reshape(-1).clamp_min(1e-12)

    s_half = sv_var.clamp_min(0.0).sqrt()
    A = (J64 * wr.unsqueeze(1)) * s_half.unsqueeze(0)
    _, sv, Vh = torch.linalg.svd(A, full_matrices=False)
    s2 = sv.square()
    frac = s2 / (1.0 + s2)

    # Diagonal of post_cov = Sigma_step^{1/2} (I - V diag(frac) V^T) Sigma_step^{1/2}
    shrink = (Vh.T.square() @ frac).clamp(0.0, 1.0)
    post_diag = sv_var * (1.0 - shrink)

    total_prior_var = float(sv_var.sum().clamp_min(1e-30).item())
    eta_all = float(post_diag.sum().item() / total_prior_var)
    d_eff = float(frac.sum().item())

    eta_blocks: dict[str, float] = {}
    if block_slices:
        for name, sl in block_slices.items():
            denom = float(sv_var[sl].sum().clamp_min(1e-30).item())
            eta_blocks[name] = float(post_diag[sl].sum().item() / denom)

    eta_task: float | None = None
    if task_gram is not None:
        G_T = task_gram.detach().to(torch.float64)
        # tr(G_T Sigma_step) - sum_k frac_k * (s_half * v_k)^T G_T (s_half * v_k)
        # where rows of Vh are v_k^T
        scaled_V = Vh * s_half.unsqueeze(0)  # (r, d)
        prior_task = float(torch.sum(G_T.diagonal() * sv_var).clamp_min(1e-30).item())
        resolved_task = float(torch.sum(frac * torch.sum((scaled_V @ G_T) * scaled_V, dim=1)).item())
        eta_task = float(max(prior_task - resolved_task, 0.0) / prior_task)

    return ObservabilityReport(
        state_dim=state_dim,
        obs_dim=obs_dim,
        d_eff=d_eff,
        eta_perp_snr=eta_all,
        observed_share=1.0 - eta_all,
        eta_blocks=eta_blocks,
        eta_perp_task_snr=eta_task,
    )


def screen_probe_banks(
    jacobians: Mapping[str, torch.Tensor],
    sigma_obs: float | torch.Tensor,
    step_var: torch.Tensor,
) -> list[tuple[str, ObservabilityReport]]:
    """Rank candidate probe banks offline by observed drift share ``1 - eta_{perp,SNR}``.

    Implements the pre-deployment probe-geometry screening rule (Figure 2D,
    Spearman ``rho = +0.90`` with closed-loop gain across 15 layouts).
    """
    scored = [
        (name, compute_observability(J, sigma_obs=sigma_obs, step_var=step_var))
        for name, J in jacobians.items()
    ]
    scored.sort(key=lambda item: item[1].observed_share, reverse=True)
    return scored


def greedy_qr_probe_selection(
    candidate_jacobians: Sequence[torch.Tensor] | torch.Tensor,
    n_select: int,
    *,
    task_basis: torch.Tensor | None = None,
) -> list[int]:
    """Select ``K`` unlabeled probes from ``P`` candidates via 64-bit pivoted QR (Algorithm S1).

    Parameters
    ----------
    candidate_jacobians:
        Either a tensor of shape ``(P, n_ports, d)`` or a sequence of ``P``
        per-probe Jacobians each of shape ``(n_ports, d)``.
    n_select:
        Number of probes ``K`` to select (``1 <= K <= P``).
    task_basis:
        Optional ``(d, r)`` orthonormal task-gradient basis onto which probe
        rows are projected before greedy QR pivoting.

    Returns
    -------
    list[int]
        Indices of the selected ``K`` probes in selection order.
    """
    if isinstance(candidate_jacobians, torch.Tensor):
        J_all = candidate_jacobians.detach().to(torch.float64).cpu().numpy()
    else:
        J_all = np.stack([j.detach().to(torch.float64).cpu().numpy() for j in candidate_jacobians], axis=0)

    n_cand, n_ports, d = J_all.shape
    if not (1 <= n_select <= n_cand):
        raise ValueError(f"n_select must be in [1, {n_cand}], got {n_select}")

    if task_basis is not None:
        B = task_basis.detach().to(torch.float64).cpu().numpy()
        J_proj = np.einsum("pnd,dr->pnr", J_all, B)
    else:
        J_proj = J_all

    # Represent each candidate probe by its flattened sensitivity signature
    # and run 64-bit column-pivoted QR across candidate columns.
    # For multi-port probes, aggregate per-probe Gram energy via its top singular vector
    # or concatenate port rows into a (d_eff_dim, P) matrix for pivoted QR.
    # Using column-wise stacked flattened sensitivity preserves full multi-port rank.
    # To keep runtime fast when n_ports * d is moderate, run pivoted QR on (n_ports * r, P)
    # after compressing each probe to its row-space signature if needed.
    mat = J_proj.reshape(n_cand, -1).T  # (n_ports * r, P)
    _, _, piv = scipy.linalg.qr(mat, pivoting=True, mode="economic")
    return [int(idx) for idx in piv[:n_select]]

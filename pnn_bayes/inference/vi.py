from __future__ import annotations

from collections import deque
from typing import Callable

import torch

from ..calibrator.base import ELBOTolerance, VIConvergenceReport


def fit_vi(
    init_mean: torch.Tensor,
    init_log_std: torch.Tensor,
    elbo_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    tolerance: ELBOTolerance,
    *,
    lr: float = 5e-3,
    clip_grad_norm: float | None = 10.0,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, VIConvergenceReport]:
    """Maximize `elbo_fn(mean, log_std)` under ELBOTolerance convergence.

    The variational parameters are optimized in (mean, log_std) space
    (not std directly) so that std stays positive without a projection.
    Returns (mean*, std*, report) where std* = exp(log_std*).

    Convergence criterion (§9 A1-e of PREREGISTRATION.md): OLS slope of
    the last (`patience_steps` + 1) non-overlapping smoothed ELBO window
    means, divided by the absolute mean of that window set, is below
    `rel_tol`. Subject to min/max step bounds. Replaces the earlier
    MAX-pairwise-rel-change criterion, which A1-e's 3-cell diagnostic
    showed was dominated by single-window MC-gradient spikes (MAX ≈ 3× cv
    on plateaued cells, false-negatives on convergence). Slope tests the
    right quantity for a stochastic-gradient VI — "has the trend stopped?"
    — and naturally lets harder cells (flat priors) consume more steps.
    """
    if device is None:
        device = init_mean.device
    mean = init_mean.detach().clone().to(device).requires_grad_(True)
    log_std = init_log_std.detach().clone().to(device).requires_grad_(True)

    opt = torch.optim.Adam([mean, log_std], lr=lr)

    trace: list[float] = []
    smoothing = max(1, tolerance.smoothing)
    window_means: list[float] = []
    reason = "max_steps_reached"
    converged = False

    for step in range(1, tolerance.max_steps + 1):
        opt.zero_grad()
        std = log_std.exp()
        elbo = elbo_fn(mean, std)
        loss = -elbo
        loss.backward()
        if clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_([mean, log_std], clip_grad_norm)
        opt.step()

        elbo_val = float(elbo.detach().item())
        trace.append(elbo_val)

        # Snapshot non-overlapping window means. Step-to-step rel_change
        # of overlapping smoothed means is dominated by MC noise, so the
        # criterion compares disjoint windows of size `smoothing`.
        if step % smoothing == 0:
            window_means.append(sum(trace[-smoothing:]) / smoothing)

        if step < tolerance.min_steps:
            continue
        if len(window_means) < tolerance.patience_steps + 1:
            continue

        # OLS slope over the last (patience_steps + 1) smoothed windows,
        # normalized by |mean|. Per PREREG §9 A1-e: this tests for
        # residual trend rather than any noisy pair. For K windows with
        # x_i = 0..K-1 the denominator is K·(K²-1)/12 (constant); cheap
        # and deterministic, no numpy dep.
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
    std = log_std.detach().exp()
    report = VIConvergenceReport(
        converged=converged,
        steps_taken=len(trace),
        final_elbo=final_elbo,
        elbo_trace=trace,
        reason=reason,
    )
    return mean.detach(), std, report


def fit_mhe_map(
    init_z_flat: torch.Tensor,
    neg_log_posterior_fn: Callable[[torch.Tensor], torch.Tensor],
    tolerance: ELBOTolerance,
    *,
    lr: float = 5e-3,
    clip_grad_norm: float | None = 10.0,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, VIConvergenceReport]:
    """Minimize `neg_log_posterior_fn(z_flat)` via Adam, MAP-point only.

    Sibling of :func:`fit_vi` used by the Moving-Horizon Estimator. Unlike
    `fit_vi` this does NOT optimise a variational std — the outer
    ClementsCalibrator.fit_mhe routine produces per-timestep σ proxies
    via a second single-window VI on the returned final-block z_w when
    downstream consumers need them (shrinkage controller).

    Convergence mirrors `fit_vi`: OLS slope of non-overlapping smoothed
    windows of the -log-post trace is tested against `tolerance.rel_tol`
    once we have ≥ (patience_steps+1) smoothed windows and ≥ min_steps.

    Returns (z_star, report) where z_star has the same shape as init_z_flat.
    """
    if device is None:
        device = init_z_flat.device
    z = init_z_flat.detach().clone().to(device).requires_grad_(True)

    opt = torch.optim.Adam([z], lr=lr)

    trace: list[float] = []
    smoothing = max(1, tolerance.smoothing)
    window_means: list[float] = []
    reason = "max_steps_reached"
    converged = False

    for step in range(1, tolerance.max_steps + 1):
        opt.zero_grad()
        loss = neg_log_posterior_fn(z)
        loss.backward()
        if clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_([z], clip_grad_norm)
        opt.step()

        loss_val = float(loss.detach().item())
        trace.append(loss_val)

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

    final_loss = trace[-1] if trace else float("inf")
    report = VIConvergenceReport(
        converged=converged,
        steps_taken=len(trace),
        final_elbo=-final_loss,  # stored as ELBO analog (-loss) for parity
        elbo_trace=[-v for v in trace],
        reason=reason,
    )
    return z.detach(), report

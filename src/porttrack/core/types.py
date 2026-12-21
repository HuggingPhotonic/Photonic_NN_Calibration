"""Core typed data containers for physics-informed Bayesian port tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

PriorMode = Literal["FAB", "PHYS", "TWO_BLOCK", "MM", "SCALAR", "WEAK"]


@dataclass
class PriorSpec:
    """Gaussian prior and state-transition parameters for one tracking run.

    Parameters
    ----------
    mean:
        Initial prior mean ``mu_0^-`` of shape ``(d,)``.
    std:
        Initial prior standard deviation ``sigma_0^-`` of shape ``(d,)``.
    process_std:
        Per-window process-drift standard deviation ``Q_w^{1/2}`` of shape
        ``(d,)`` (or ``(W, d)`` for time-varying process variance such as PCM).
    mode:
        Shaping mode applied to prior and process standard deviations:
        ``"FAB"`` / ``"PHYS"`` / ``"TWO_BLOCK"`` (preserve structure),
        ``"MM"`` / ``"SCALAR"`` (equal-RMS isotropic), or ``"WEAK"`` (wide isotropic).
    drift_diag:
        Optional diagonal state-transition matrix ``A_w`` of shape ``(d,)`` or
        ``(W, d)`` (defaults to ones for Brownian diffusion).
    mean_offset:
        Optional deterministic drift offset ``c_w`` of shape ``(d,)`` or ``(W, d)``.
    write_std:
        Optional physical write-noise standard deviation ``sigma_prog`` added
        when an actuator write is committed.
    weak_mult:
        Multiplier on RMS std for ``mode="WEAK"`` (default ``4.0``).
    weak_floor:
        Floor on std for ``mode="WEAK"`` (default ``0.25`` rad; set ``0.0`` for PCM).
    reset_each_window:
        If ``True``, disables cross-window posterior covariance recursion (reset MM/FAB control).
    """

    mean: torch.Tensor
    std: torch.Tensor
    process_std: torch.Tensor
    mode: PriorMode = "FAB"
    drift_diag: torch.Tensor | None = None
    mean_offset: torch.Tensor | None = None
    write_std: torch.Tensor | None = None
    weak_mult: float = 4.0
    weak_floor: float = 0.25
    reset_each_window: bool = False


@dataclass(frozen=True)
class PosteriorState:
    """Diagonalized Gaussian posterior from one port-tracking inference step."""

    mean: torch.Tensor
    std: torch.Tensor
    nis: float
    residual_norm: float
    effective_rank: float
    elapsed_ms: float
    n_iters: int = 1
    prior_std: torch.Tensor | None = None
    svd_s: torch.Tensor | None = None
    svd_vh: torch.Tensor | None = None


@dataclass(frozen=True)
class ObservabilityReport:
    """Threshold-free SNR-weighted boundary observability diagnostics (Eq. 12)."""

    state_dim: int
    obs_dim: int
    d_eff: float
    eta_perp_snr: float
    observed_share: float
    eta_blocks: dict[str, float] = field(default_factory=dict)
    eta_perp_task_snr: float | None = None


@dataclass(frozen=True)
class ControlAction:
    """Closed-loop actuator command computed from a posterior estimate."""

    delta_u: torch.Tensor
    frozen_mask: torch.Tensor | None = None
    active_write_fraction: float = 1.0
    trigger_reason: str | None = None
    freeze_state_estimate: bool = False


@dataclass(frozen=True)
class StepReport:
    """Complete telemetry record for a single tracking window."""

    window: int
    posterior: PosteriorState
    action: ControlAction
    nis: float
    cpu_ms: float
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class RolloutResult:
    """Aggregated multi-window tracking trajectory and summary statistics."""

    steps: list[StepReport]
    z_true_history: torch.Tensor
    z_cal_history: torch.Tensor
    mu_post_history: torch.Tensor
    std_post_history: torch.Tensor
    summary: dict[str, Any] = field(default_factory=dict)

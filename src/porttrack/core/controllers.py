"""Closed-loop actuation laws, NIS prediction-residual freezing, and PCM selective refresh."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque

import torch

from .types import ControlAction, PosteriorState


class BaseController(ABC):
    """Protocol for mapping a posterior state estimate to a hardware actuator command."""

    def reset(self) -> None:
        """Reset any stateful controller memory between independent rollouts."""

    @abstractmethod
    def compute_action(
        self,
        posterior: PosteriorState,
        z_ref: torch.Tensor,
        *,
        window: int = 0,
    ) -> ControlAction:
        """Compute actuator increment ``u_w`` driving the circuit toward ``z_ref``."""


class UnityGainController(BaseController):
    """Full-gain proportional correction ``u_w = z_ref - mu_w`` (Eq. 9, ``gamma = 1``)."""

    def compute_action(
        self,
        posterior: PosteriorState,
        z_ref: torch.Tensor,
        *,
        window: int = 0,
    ) -> ControlAction:
        u = z_ref.detach().to(torch.float64) - posterior.mean.detach().to(torch.float64)
        return ControlAction(delta_u=u, active_write_fraction=1.0)


class FractionalGainController(BaseController):
    """Damped proportional shrinkage ``u_w = gamma * W * (z_ref - mu_w)`` (Eq. 9).

    Used with ``gamma = 0.5`` on the 11,088-parameter Kerr-nonlinear dynamic PIN
    (14/15 bounded trajectories, -48.9% 3D pose error despite internal state growth).
    """

    def __init__(self, gain: float = 0.5, weights: torch.Tensor | None = None) -> None:
        if not (0.0 < gain <= 1.0):
            raise ValueError(f"gain must lie in (0, 1], got {gain}")
        self.gain = float(gain)
        self.weights = None if weights is None else weights.detach().to(torch.float64)

    def compute_action(
        self,
        posterior: PosteriorState,
        z_ref: torch.Tensor,
        *,
        window: int = 0,
    ) -> ControlAction:
        diff = z_ref.detach().to(torch.float64) - posterior.mean.detach().to(torch.float64)
        if self.weights is not None:
            diff = self.weights.to(diff.device) * diff
        return ControlAction(delta_u=self.gain * diff, active_write_fraction=1.0)


class NISFreezeController(BaseController):
    """Label-free Schmidt-Kalman prediction-residual ``theta``-freezing guard (Fig. 6B,C).

    Monitors per-window normalized innovation squared (``NIS``). Once either:
      1. ``consecutive_limit`` consecutive windows exceed ``nis_threshold``, or
      2. the 5-window sliding median of ``NIS`` exceeds ``median_threshold``,
    the controller latches a Schmidt-Kalman freeze on ``freeze_slice`` (e.g. MZI
    splitting angles ``theta``): both state-estimate updates on ``freeze_slice``
    (zero Kalman gain on frozen coordinates when ``freeze_state_estimate=True``)
    and actuation on ``freeze_slice`` are halted, while fast external phases
    ``phi`` continue tracking normally.

    This differs intentionally from :class:`PhaseDominatedController`, which keeps
    ``theta`` inside the recursive state estimate while suppressing only ``theta``
    actuation (Table S46A).
    """

    def __init__(
        self,
        freeze_slice: slice,
        *,
        nis_threshold: float = 2.5,
        consecutive_limit: int = 2,
        median_threshold: float = 2.0,
        median_window: int = 5,
        gain: float = 1.0,
        latch: bool = True,
        freeze_state_estimate: bool = True,
    ) -> None:
        self.freeze_slice = freeze_slice
        self.nis_threshold = float(nis_threshold)
        self.consecutive_limit = int(consecutive_limit)
        self.median_threshold = float(median_threshold)
        self.median_window = int(median_window)
        self.gain = float(gain)
        self.latch = bool(latch)
        self.freeze_state_estimate = bool(freeze_state_estimate)
        self._consec = 0
        self._nis_hist: deque[float] = deque(maxlen=self.median_window)
        self._frozen = False
        self._last_trigger: str | None = None

    def reset(self) -> None:
        self._consec = 0
        self._nis_hist.clear()
        self._frozen = False
        self._last_trigger = None

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def compute_action(
        self,
        posterior: PosteriorState,
        z_ref: torch.Tensor,
        *,
        window: int = 0,
    ) -> ControlAction:
        nis = float(posterior.nis)
        self._nis_hist.append(nis)
        self._consec = (self._consec + 1) if nis > self.nis_threshold else 0

        trigger: str | None = None
        if self._consec >= self.consecutive_limit:
            trigger = f"consecutive_nis>{self.nis_threshold:.2f}"
        elif len(self._nis_hist) >= self.median_window:
            med = float(torch.tensor(list(self._nis_hist)).median().item())
            if med > self.median_threshold:
                trigger = f"median5_nis>{self.median_threshold:.2f}"

        if trigger is not None:
            self._frozen = True
            self._last_trigger = trigger
        elif not self.latch:
            self._frozen = False
            self._last_trigger = None

        u = self.gain * (z_ref.detach().to(torch.float64) - posterior.mean.detach().to(torch.float64))
        frozen_mask = torch.zeros_like(u, dtype=torch.bool)
        if self._frozen:
            u[self.freeze_slice] = 0.0
            frozen_mask[self.freeze_slice] = True
            active_frac = float((~frozen_mask).to(torch.float64).mean().item())
        else:
            active_frac = 1.0

        return ControlAction(
            delta_u=u,
            frozen_mask=frozen_mask,
            active_write_fraction=active_frac,
            trigger_reason=self._last_trigger if self._frozen else None,
            freeze_state_estimate=bool(self._frozen and self.freeze_state_estimate),
        )


def _wrap_centered(x: torch.Tensor, half_period: float) -> torch.Tensor:
    period = 2.0 * half_period
    return torch.remainder(x + half_period, period) - half_period


def _obs_project(
    x: torch.Tensor,
    prior_std: torch.Tensor,
    svd_s: torch.Tensor,
    svd_vh: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """Observability-weighted projection ``L V diag(s^2 / (s^2 + tau)) V^T L^{-1} x``."""
    scale = prior_std.detach().to(torch.float64).clamp_min(1e-12)
    s2 = svd_s.detach().to(torch.float64).square()
    f = s2 / (s2 + float(tau))
    vh = svd_vh.detach().to(torch.float64)
    return scale * (vh.T @ (f * (vh @ (x / scale))))


class PhaseDominatedController(BaseController):
    """Long-horizon phase-dominated actuation retaining ``theta`` in state estimation.

    Matches the ``OBS_PROJ_PHI_T100`` control law used in the 320- and 1,000-window
    Clements-16 benchmarks: both ``theta`` and ``phi`` remain jointly estimated
    (``freeze_state_estimate=False``), while the wrapped residual
    ``d_w = wrap(z_ref - mu_w)`` passes through the whitened-SVD observability
    projection ``P(tau) d_w = L_w V_w diag(s_k^2 / (s_k^2 + tau)) V_w^T L_w^{-1} d_w``
    with strong regularization ``tau_theta = 100.0`` on the ``theta`` block and light
    regularization ``tau_phi = 0.1`` on the ``phi`` block.
    """

    def __init__(
        self,
        theta_slice: slice,
        *,
        tau_theta: float = 100.0,
        tau_phi: float = 0.1,
        gain: float = 1.0,
        wrap_angles: bool = True,
        theta_gain: float | None = None,
        theta_cap: float | None = None,
        phi_gain: float | None = None,
    ) -> None:
        self.theta_slice = theta_slice
        self.tau_theta = float(tau_theta)
        self.tau_phi = float(tau_phi)
        self.gain = float(gain)
        self.wrap_angles = bool(wrap_angles)
        self.theta_gain = None if theta_gain is None else float(theta_gain)
        self.theta_cap = None if theta_cap is None else float(theta_cap)
        self.phi_gain = None if phi_gain is None else float(phi_gain)

    def compute_action(
        self,
        posterior: PosteriorState,
        z_ref: torch.Tensor,
        *,
        window: int = 0,
    ) -> ControlAction:
        diff = z_ref.detach().to(torch.float64) - posterior.mean.detach().to(torch.float64)

        use_projection = (
            self.theta_gain is None
            and self.theta_cap is None
            and self.phi_gain is None
            and posterior.prior_std is not None
            and posterior.svd_s is not None
            and posterior.svd_vh is not None
        )
        if use_projection:
            if self.wrap_angles:
                d_wrap = _wrap_centered(diff, torch.pi)
                d_wrap[self.theta_slice] = _wrap_centered(diff[self.theta_slice], 2.0 * torch.pi)
            else:
                d_wrap = diff
            u_phi_proj = _obs_project(d_wrap, posterior.prior_std, posterior.svd_s, posterior.svd_vh, self.tau_phi)
            u_th_proj = _obs_project(d_wrap, posterior.prior_std, posterior.svd_s, posterior.svd_vh, self.tau_theta)
            u = u_phi_proj.clone()
            u[self.theta_slice] = u_th_proj[self.theta_slice]
            u = self.gain * u
        else:
            pg = self.gain if self.phi_gain is None else self.phi_gain
            tg = 0.0 if self.theta_gain is None else self.theta_gain
            u = pg * diff
            u_th = tg * diff[self.theta_slice]
            if self.theta_cap is not None:
                u_th = u_th.clamp(-self.theta_cap, self.theta_cap)
            u[self.theta_slice] = u_th

        return ControlAction(
            delta_u=u,
            active_write_fraction=1.0,
            freeze_state_estimate=False,
        )


class PCMSelectiveRefreshController(BaseController):
    """Noise-gated selective PCM write-back ``|delta_hat_j| > k * sigma_prog_j`` (Fig. 8F).

    Avoids injecting programming noise into cells whose estimated conductance
    drift is still smaller than ``threshold_sigma * sigma_prog``. With
    ``threshold_sigma = 1.5`` on the 832-cell IBM PCM crossbar, this holds
    70.59% physical time-weighted accuracy while writing only 7.29% of active cells
    under an age-preserving incremental trim model.
    """

    def __init__(
        self,
        sigma_prog: torch.Tensor,
        *,
        threshold_sigma: float = 1.5,
        gain: float = 1.0,
    ) -> None:
        self.sigma_prog = sigma_prog.detach().to(torch.float64).reshape(-1)
        self.threshold_sigma = float(threshold_sigma)
        self.gain = float(gain)

    def compute_action(
        self,
        posterior: PosteriorState,
        z_ref: torch.Tensor,
        *,
        window: int = 0,
    ) -> ControlAction:
        diff = z_ref.detach().to(torch.float64) - posterior.mean.detach().to(torch.float64)
        thresh = self.threshold_sigma * self.sigma_prog.to(diff.device)
        write_mask = diff.abs() > thresh
        u = torch.where(write_mask, self.gain * diff, torch.zeros_like(diff))
        active_frac = float(write_mask.to(torch.float64).mean().item())
        return ControlAction(
            delta_u=u,
            frozen_mask=~write_mask,
            active_write_fraction=active_frac,
            trigger_reason="selective_threshold" if active_frac < 1.0 else None,
        )

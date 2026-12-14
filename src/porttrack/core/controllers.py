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


class PhaseDominatedController(BaseController):
    """Long-horizon phase-dominated actuation retaining ``theta`` in state estimation (Fig. 6B).

    Unlike :class:`NISFreezeController` (which executes a Schmidt-Kalman freeze on
    both state estimation and actuation), this controller keeps ``theta`` inside
    the Bayesian state estimate (``freeze_state_estimate=False``) while capping
    ``theta`` actuation (default ``0.0016 rad/window``, Table S46A) and applying
    full actuation on fast external phases ``phi``.
    """

    def __init__(
        self,
        theta_slice: slice,
        *,
        theta_gain: float = 0.0,
        theta_cap: float | None = 0.0016,
        phi_gain: float = 1.0,
    ) -> None:
        self.theta_slice = theta_slice
        self.theta_gain = float(theta_gain)
        self.theta_cap = theta_cap
        self.phi_gain = float(phi_gain)

    def compute_action(
        self,
        posterior: PosteriorState,
        z_ref: torch.Tensor,
        *,
        window: int = 0,
    ) -> ControlAction:
        diff = z_ref.detach().to(torch.float64) - posterior.mean.detach().to(torch.float64)
        u = self.phi_gain * diff
        u_th = self.theta_gain * diff[self.theta_slice]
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

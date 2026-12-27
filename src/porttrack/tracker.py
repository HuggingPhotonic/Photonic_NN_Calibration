"""High-level ergonomic PortTracker orchestrating inference, control, and O(1) recursion."""

from __future__ import annotations

import time
from typing import Callable, Literal

import torch

from .architectures.base import AnalogCircuit
from .core.controllers import BaseController, UnityGainController
from .core.ekf import iterated_ekf, whitened_svd_ekf
from .core.priors import propagate_prior, shape_prior_std
from .core.types import ControlAction, PosteriorState, PriorSpec, RolloutResult, StepReport


class PortTracker:
    """Closed-loop physics-informed Bayesian state tracker for drifting photonic circuits.

    Unifies any differentiable :class:`~porttrack.architectures.AnalogCircuit`,
    structured :class:`~porttrack.core.PriorSpec`, linearised Bayesian solver
    (``"ekf"`` or ``"iekf"``), and :class:`~porttrack.core.BaseController` into
    an ``O(1)``-memory per-window tracking loop.

    Parameters
    ----------
    circuit:
        Hardware circuit forward model implementing ``forward_probes`` and ``jacobian``.
    prior:
        Initial prior mean/std, process-drift std, shaping mode, and optional
        state-transition matrix ``A_w`` / offset ``c_w`` / write noise ``sigma_prog``.
    z_ref:
        Trained target parameter vector ``z_ref`` (defaults to ``prior.mean``).
    controller:
        Actuation policy mapping posteriors to hardware updates (defaults to
        :class:`~porttrack.core.UnityGainController`).
    solver:
        ``"ekf"`` (one-step 64-bit whitened-SVD EKF, sub-second) or ``"iekf"``
        (iterated Gauss-Newton EKF).
    iekf_iters:
        Number of relinearization iterations when ``solver="iekf"``.
    """

    def __init__(
        self,
        circuit: AnalogCircuit,
        prior: PriorSpec,
        *,
        z_ref: torch.Tensor | None = None,
        controller: BaseController | None = None,
        solver: Literal["ekf", "iekf"] = "ekf",
        iekf_iters: int = 3,
    ) -> None:
        self.circuit = circuit
        self.prior_spec = prior
        self.z_ref = (
            prior.mean.detach().to(torch.float64).clone()
            if z_ref is None
            else z_ref.detach().to(torch.float64).clone()
        )
        self.controller = UnityGainController() if controller is None else controller
        self.solver = solver
        self.iekf_iters = int(iekf_iters)
        self.reset()

    def reset(self) -> None:
        """Reset prior state and controller memory to window 0."""
        self.window = 0
        self.prior_mean = self.prior_spec.mean.detach().to(torch.float64).clone()
        self.prior_std = shape_prior_std(
            self.prior_spec.std,
            self.prior_spec.mode,
            weak_mult=self.prior_spec.weak_mult,
            weak_floor=self.prior_spec.weak_floor,
        )
        self.controller.reset()

    def _window_tensor(self, tensor: torch.Tensor | None, window: int) -> torch.Tensor | None:
        if tensor is None:
            return None
        if tensor.dim() == 2:
            idx = min(window, tensor.shape[0] - 1)
            return tensor[idx]
        return tensor

    def step(
        self,
        y_obs: torch.Tensor,
        probes: torch.Tensor,
        *,
        sigma_obs: float | torch.Tensor | None = None,
        drift_diag: torch.Tensor | None = None,
        process_std: torch.Tensor | None = None,
        mean_offset: torch.Tensor | None = None,
        control_diag: torch.Tensor | None = None,
        extra_metrics: dict[str, float] | None = None,
    ) -> StepReport:
        """Execute one observe -> infer -> actuate -> predict tracking window."""
        t0 = time.perf_counter()
        w = self.window
        y64 = y_obs.detach().to(torch.float64).reshape(-1)

        if self.solver == "ekf":
            y_pred = self.circuit.forward_probes(self.prior_mean, probes).detach().to(torch.float64).reshape(-1)
            J = self.circuit.jacobian(self.prior_mean, probes)
            sig = self.circuit.observation_std(y64) if sigma_obs is None else sigma_obs
            posterior = whitened_svd_ekf(J, y_pred, y64, sig, self.prior_mean, self.prior_std)
        elif self.solver == "iekf":
            sig_fn = (
                (lambda y_hat: self.circuit.observation_std(y_hat))
                if sigma_obs is None
                else sigma_obs
            )
            posterior = iterated_ekf(
                lambda z: self.circuit.forward_probes(z, probes),
                y64,
                sig_fn,
                self.prior_mean,
                self.prior_std,
                n_iters=self.iekf_iters,
            )
        else:
            raise ValueError(f"Unknown solver {self.solver!r}; expected 'ekf' or 'iekf'")

        action: ControlAction = self.controller.compute_action(posterior, self.z_ref, window=w)

        # True Schmidt-Kalman state-estimate freeze: zero the Kalman gain on frozen coordinates
        # so measurement curvature cannot leak into frozen slow modes (distinct from
        # PhaseDominatedController, which sets freeze_state_estimate=False).
        if action.freeze_state_estimate and action.frozen_mask is not None and bool(action.frozen_mask.any()):
            mask = action.frozen_mask.to(posterior.mean.device)
            frozen_mean = torch.where(mask, self.prior_mean, posterior.mean)
            frozen_std = torch.where(mask, self.prior_std, posterior.std)
            posterior = PosteriorState(
                mean=frozen_mean,
                std=frozen_std,
                nis=posterior.nis,
                residual_norm=posterior.residual_norm,
                effective_rank=posterior.effective_rank,
                elapsed_ms=posterior.elapsed_ms,
                n_iters=posterior.n_iters,
                prior_std=posterior.prior_std,
                svd_s=posterior.svd_s,
                svd_vh=posterior.svd_vh,
            )

        # Advance O(1)-memory Gaussian prior to window w + 1 (Equation 5)
        q_std_w = (
            self._window_tensor(self.prior_spec.process_std, w)
            if process_std is None
            else process_std
        )
        a_w = self._window_tensor(self.prior_spec.drift_diag, w) if drift_diag is None else drift_diag
        c_w = self._window_tensor(self.prior_spec.mean_offset, w) if mean_offset is None else mean_offset

        write_var = None
        if self.prior_spec.write_std is not None:
            ws = self._window_tensor(self.prior_spec.write_std, w).detach().to(torch.float64)
            if action.frozen_mask is not None:
                active = (~action.frozen_mask).to(torch.float64)
                write_var = active * ws.square()
            else:
                write_var = ws.square()

        next_mean, raw_next_std = propagate_prior(
            posterior.mean,
            posterior.std,
            action.delta_u,
            q_std_w.detach().to(torch.float64).square(),
            drift_diag=a_w,
            mean_offset=c_w,
            write_var=write_var,
            control_diag=a_w if control_diag is None else control_diag,
        )

        self.prior_mean = next_mean
        if self.prior_spec.reset_each_window:
            self.prior_std = shape_prior_std(
                self.prior_spec.std,
                self.prior_spec.mode,
                weak_mult=self.prior_spec.weak_mult,
                weak_floor=self.prior_spec.weak_floor,
            )
        else:
            self.prior_std = shape_prior_std(
                raw_next_std,
                self.prior_spec.mode,
                weak_mult=self.prior_spec.weak_mult,
                weak_floor=self.prior_spec.weak_floor,
            )

        cpu_ms = (time.perf_counter() - t0) * 1000.0
        self.window += 1
        return StepReport(
            window=w,
            posterior=posterior,
            action=action,
            nis=posterior.nis,
            cpu_ms=cpu_ms,
            metrics={} if extra_metrics is None else dict(extra_metrics),
        )

    def rollout(
        self,
        probes: torch.Tensor,
        drift_increments: torch.Tensor,
        *,
        obs_noise: torch.Tensor | None = None,
        initial_offset: torch.Tensor | None = None,
        ar1_retention: float = 1.0,
        metric_fn: Callable[[torch.Tensor, torch.Tensor], dict[str, float]] | None = None,
        seed: int = 0,
    ) -> RolloutResult:
        """Simulate a full multi-window closed-loop tracking trajectory.

        Parameters
        ----------
        probes:
            Fixed probe tensor passed to ``circuit.forward_probes`` every window.
        drift_increments:
            Per-window drift draws ``xi_w`` of shape ``(W, d)``.
        obs_noise:
            Optional pre-drawn measurement noise of shape ``(W, D)`` for paired
            within-realization arm comparisons. If omitted, sampled from
            ``circuit.observation_std(y_clean)``.
        initial_offset:
            Optional static offset ``z_0 - z_ref`` applied before window 0.
        ar1_retention:
            AR(1) persistence factor ``rho`` (``1.0`` = Brownian random walk).
        metric_fn:
            Optional callback ``(z_cal, z_ref) -> dict[str, float]`` evaluated each window.
        """
        self.reset()
        n_windows = drift_increments.shape[0]
        rng = torch.Generator(device="cpu").manual_seed(seed)

        z_true = self.z_ref.clone()
        if initial_offset is not None:
            z_true = z_true + initial_offset.detach().to(torch.float64)

        steps: list[StepReport] = []
        z_true_hist: list[torch.Tensor] = []
        z_cal_hist: list[torch.Tensor] = []
        mu_hist: list[torch.Tensor] = []
        std_hist: list[torch.Tensor] = []

        for w in range(n_windows):
            if ar1_retention < 1.0:
                z_true = self.z_ref + ar1_retention * (z_true - self.z_ref) + drift_increments[w].to(torch.float64)
            else:
                z_true = z_true + drift_increments[w].to(torch.float64)
            z_true_hist.append(z_true.clone())

            y_clean = self.circuit.forward_probes(z_true, probes).detach().to(torch.float64).reshape(-1)
            if obs_noise is not None:
                y_obs = y_clean + obs_noise[w].to(torch.float64)
            else:
                sig = self.circuit.observation_std(y_clean)
                eps = torch.randn(y_clean.shape, dtype=torch.float64, generator=rng).to(y_clean.device)
                y_obs = y_clean + sig * eps

            report = self.step(y_obs, probes)
            z_cal = z_true + report.action.delta_u
            if metric_fn is not None:
                report.metrics.update(metric_fn(z_cal, self.z_ref))

            steps.append(report)
            z_cal_hist.append(z_cal.clone())
            mu_hist.append(report.posterior.mean.clone())
            std_hist.append(report.posterior.std.clone())
            z_true = z_cal

        cpu_times = [s.cpu_ms for s in steps]
        nis_vals = [s.nis for s in steps]
        summary = {
            "n_windows": n_windows,
            "median_cpu_ms": float(torch.tensor(cpu_times[min(2, len(cpu_times) - 1) :]).median().item()),
            "mean_nis": float(torch.tensor(nis_vals).mean().item()),
        }
        if steps and steps[0].metrics:
            for k in steps[0].metrics:
                vals = [s.metrics[k] for s in steps]
                summary[f"final_{k}"] = float(vals[-1])
                summary[f"late10_{k}"] = float(torch.tensor(vals[-min(10, len(vals)) :]).mean().item())

        return RolloutResult(
            steps=steps,
            z_true_history=torch.stack(z_true_hist, dim=0),
            z_cal_history=torch.stack(z_cal_hist, dim=0),
            mu_post_history=torch.stack(mu_hist, dim=0),
            std_post_history=torch.stack(std_hist, dim=0),
            summary=summary,
        )

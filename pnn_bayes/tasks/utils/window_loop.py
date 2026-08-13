"""Online calibration window loop (§2.3/§2.4 architecture-agnostic).

Orchestrates `predict → probe → fit → control → advance` across
`n_windows` deployment windows. Works with any `BayesianCalibrator`
and any `DriftSimulator` block layout because three boundary concerns
are delegated to callable inputs:

    forward_fn(params_abs, probes) -> predictions
        Architecture-specific photonic forward in flat absolute-param
        space. The caller wraps their calibrator's native forward so
        the loop only needs to hand it (params, probes).

    residual_builder(drift_snapshot) -> residual_abs
        Per-architecture sum-and-pack of the per-block drift outputs
        into a flat (n_params,) residual tensor aligned with the
        calibrator's flat-latent convention.

    control_policy(posterior_mean, posterior_std, designed_params) -> increment
        Defaults to the cautious deadzone + step-clip policy ported
        verbatim from `v10.py:1030-1044`.

What the loop owns:
    * drift advancement and true-parameter construction,
    * probe selection and measurement,
    * `calibrator.fit_window` invocation,
    * control increment accumulation,
    * cross-window prior advancement via `TransitionMode` using
      `priors.modes.kalman_ar1_predict`.

Convention: the calibrator's latent is FLAT and ABSOLUTE. The posterior
mean therefore targets `designed + drift_residual - control_cumulative`.
Control is absorbed into the next-window prior by shifting
`relay_mean -= control_increment` before the Kalman advance, which
reproduces the legacy residual-space `advance_after_control` semantics
(`v10.py:980-984`) in absolute space.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from ...calibrator.base import (
    BayesianCalibrator,
    ELBOTolerance,
    JointObservation,
    Posterior,
)
from ...priors.modes import (
    PriorMode,
    PriorSpec,
    TransitionMode,
    build_prior_spec,
    kalman_ar1_predict,
)
from .drift import DriftSimulator
from .probe import (
    ForwardFn,
    ProbeFamilyLayout,
    measure_probe_statistics,
    select_informative_probes,
)


ResidualBuilder = Callable[[dict[str, torch.Tensor]], torch.Tensor]
ControlPolicy = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class WindowLoopConfig:
    """Orchestration hyperparameters for the online loop.

    Probe-selection and measurement settings follow the legacy
    defaults; the control/AR(1) settings encode the physics-prior
    transition model.
    """

    n_windows: int = 40

    probe_total_count: int = 24
    probe_anchor_count: int = 4
    probe_n_mc: int = 16
    probe_n_reads: int = 8

    readout_std: float = 0.005

    control_sigma_deadzone: float = 0.5
    control_max_step: float = 0.10
    control_gain: float = 1.0
    control_actuation_std: float = 0.0

    drift_rho: float = 0.99
    drift_sigma_stationary: float = 0.02

    min_std_floor: float = 1e-4

    prior_mode: PriorMode = PriorMode.FABRICATION_SCALE
    transition_mode: TransitionMode = TransitionMode.PHYSICS_RELAY


@dataclass
class WindowRecord:
    """Per-window snapshot emitted by `run_window_loop`.

    Holds everything a downstream evaluator needs to score uncal / cal /
    oracle accuracies without keeping a reference to the mutable
    calibrator or simulator state.
    """

    window: int
    prior_mean: torch.Tensor
    prior_std: torch.Tensor
    posterior_mean: torch.Tensor
    posterior_std: torch.Tensor
    true_params: torch.Tensor
    drift_residual: torch.Tensor
    control_increment: torch.Tensor
    control_cumulative: torch.Tensor
    selected_probe_idx: torch.Tensor
    probe_mean: torch.Tensor
    probe_var: torch.Tensor
    converged: bool
    steps_taken: int
    extras: dict[str, Any] = field(default_factory=dict)


def cautious_control_policy(
    posterior_mean: torch.Tensor,
    posterior_std: torch.Tensor,
    designed_params: torch.Tensor,
    *,
    sigma_deadzone: float = 0.5,
    max_step: float = 0.10,
    gain: float = 1.0,
) -> torch.Tensor:
    """Cautious-control increment from the posterior residual.

    Port of `build_cautious_control` (v10.py:1030-1044) in absolute-param
    space:
        residual = posterior_mean - designed_params
        sig     = relu(|residual| - sigma_deadzone · posterior_std)
        conf    = clamp(sig / (|residual| + 1e-8), 0, 1)
        step    = clamp(residual · conf, ±max_step)

    Returns a flat tensor of the same shape as ``posterior_mean``.
    """
    residual = posterior_mean - designed_params
    sig = torch.relu(residual.abs() - sigma_deadzone * posterior_std)
    conf = torch.clamp(sig / (residual.abs() + 1e-8), 0.0, 1.0)
    desired = torch.clamp(
        residual * conf, min=-float(max_step), max=float(max_step)
    )
    return gain * desired


def advance_prior_for_next_window(
    *,
    transition_mode: TransitionMode,
    posterior: Posterior,
    physics_prior: PriorSpec,
    control_increment: torch.Tensor,
    drift_sigma_stationary: float,
    control_actuation_std: float,
    rho: float,
    min_std_floor: float,
) -> PriorSpec:
    """Build the next-window prior from the posterior + applied control.

    * `FROZEN` — re-emit the physics prior verbatim (ignore posterior).
    * `POSTERIOR_RELAY` — carry mean forward, keep fabrication std.
    * `PHYSICS_RELAY` — Kalman AR(1) predict of
      ``(posterior.mean - control_increment, posterior.std)`` toward
      the designed reference ``physics_prior.mean``, inflating std by
      the stationary drift variance.

    The ``- control_increment`` shift on the relay mean reproduces the
    legacy residual-space ``advance_after_control`` (v10.py:980-984):
    in residual space the legacy subtracts the control before the AR(1)
    contraction; in absolute space, shifting the relay mean has the
    same effect.
    """
    if transition_mode is TransitionMode.FROZEN:
        return physics_prior

    z_ref = physics_prior.mean

    if transition_mode is TransitionMode.POSTERIOR_RELAY:
        mean = posterior.mean.clone()
        std = physics_prior.std.clone()
    elif transition_mode is TransitionMode.PHYSICS_RELAY:
        relay_mean_effective = posterior.mean - control_increment
        drift_std = torch.full_like(posterior.std, float(drift_sigma_stationary))
        control_std = torch.full_like(posterior.std, float(control_actuation_std))
        mean, std = kalman_ar1_predict(
            relay_mean=relay_mean_effective,
            relay_std=posterior.std,
            z_ref=z_ref,
            drift_std=drift_std,
            control_std=control_std,
            rho=float(rho),
        )
    else:
        raise ValueError(f"Unknown TransitionMode: {transition_mode}")

    std = torch.clamp(std, min=float(min_std_floor))
    return PriorSpec(mode=physics_prior.mode, mean=mean, std=std)


def _draw_prior_samples(
    prior: PriorSpec, n_mc: int, generator: torch.Generator | None
) -> torch.Tensor:
    eps = torch.randn(
        (n_mc,) + prior.mean.shape,
        device=prior.mean.device,
        dtype=prior.mean.dtype,
        generator=generator,
    )
    return prior.mean.unsqueeze(0) + prior.std.unsqueeze(0) * eps


def run_window_loop(
    *,
    calibrator: BayesianCalibrator,
    forward_fn: ForwardFn,
    designed_params: torch.Tensor,
    drift_sim: DriftSimulator,
    residual_builder: ResidualBuilder,
    probe_bank: torch.Tensor,
    probe_layout: ProbeFamilyLayout,
    tolerance: ELBOTolerance,
    cfg: WindowLoopConfig,
    generator: torch.Generator | None = None,
    control_policy: ControlPolicy | None = None,
    on_window: Callable[[WindowRecord], None] | None = None,
) -> list[WindowRecord]:
    """Run the online calibration loop for ``cfg.n_windows`` iterations.

    Returns a list of ``WindowRecord``, one per window.
    """
    physics_prior = calibrator.physics_prior(cfg.prior_mode)
    if physics_prior.mean.shape != designed_params.shape:
        raise ValueError(
            f"physics_prior.mean shape {tuple(physics_prior.mean.shape)} "
            f"does not match designed_params shape {tuple(designed_params.shape)}"
        )

    n_params = int(designed_params.numel())
    control_cumulative = torch.zeros_like(designed_params)
    records: list[WindowRecord] = []
    prior: PriorSpec = physics_prior
    posterior: Posterior | None = None

    if control_policy is None:
        def policy(post_mean: torch.Tensor, post_std: torch.Tensor, designed: torch.Tensor) -> torch.Tensor:
            return cautious_control_policy(
                post_mean,
                post_std,
                designed,
                sigma_deadzone=cfg.control_sigma_deadzone,
                max_step=cfg.control_max_step,
                gain=cfg.control_gain,
            )
    else:
        policy = control_policy

    for w in range(int(cfg.n_windows)):
        drift_snapshot = drift_sim.step()
        residual = residual_builder(drift_snapshot)
        if residual.shape != designed_params.shape:
            raise ValueError(
                f"residual_builder returned shape {tuple(residual.shape)}; "
                f"expected {tuple(designed_params.shape)}"
            )

        true_params = designed_params + residual - control_cumulative

        prior_samples = _draw_prior_samples(prior, cfg.probe_n_mc, generator)
        selected_probes, selected_idx, _scores = select_informative_probes(
            forward_fn,
            prior_samples,
            probe_bank,
            probe_layout,
            total_count=cfg.probe_total_count,
            anchor_count=cfg.probe_anchor_count,
        )
        I_mean, I_var = measure_probe_statistics(
            forward_fn,
            selected_probes,
            true_params,
            readout_std=cfg.readout_std,
            n_reads=cfg.probe_n_reads,
            generator=generator,
        )

        obs = JointObservation(
            probe_powers=selected_probes,
            probe_mean=I_mean,
            probe_var=I_var,
        )

        posterior = calibrator.fit_window(obs, prior, tolerance)

        control_increment = policy(
            posterior.mean.detach(),
            posterior.std.detach(),
            designed_params,
        )

        control_cumulative = control_cumulative + control_increment

        record = WindowRecord(
            window=w,
            prior_mean=prior.mean.detach().clone(),
            prior_std=prior.std.detach().clone(),
            posterior_mean=posterior.mean.detach().clone(),
            posterior_std=posterior.std.detach().clone(),
            true_params=true_params.detach().clone(),
            drift_residual=residual.detach().clone(),
            control_increment=control_increment.detach().clone(),
            control_cumulative=control_cumulative.detach().clone(),
            selected_probe_idx=selected_idx.detach().clone(),
            probe_mean=I_mean.detach().clone(),
            probe_var=I_var.detach().clone(),
            converged=posterior.convergence.converged,
            steps_taken=posterior.convergence.steps_taken,
        )
        records.append(record)
        if on_window is not None:
            on_window(record)

        prior = advance_prior_for_next_window(
            transition_mode=cfg.transition_mode,
            posterior=posterior,
            physics_prior=physics_prior,
            control_increment=control_increment,
            drift_sigma_stationary=cfg.drift_sigma_stationary,
            control_actuation_std=cfg.control_actuation_std,
            rho=cfg.drift_rho,
            min_std_floor=cfg.min_std_floor,
        )

    return records


__all__ = [
    "WindowLoopConfig",
    "WindowRecord",
    "ResidualBuilder",
    "ControlPolicy",
    "cautious_control_policy",
    "advance_prior_for_next_window",
    "run_window_loop",
]

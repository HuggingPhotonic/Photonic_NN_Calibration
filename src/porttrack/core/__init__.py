"""Core mathematical primitives for physics-informed Bayesian port tracking."""

from .controllers import (
    BaseController,
    FractionalGainController,
    NISFreezeController,
    PCMSelectiveRefreshController,
    PhaseDominatedController,
    UnityGainController,
)
from .ekf import (
    cholesky_ekf_reference,
    compute_excess_control_risk,
    compute_nis,
    iterated_ekf,
    whitened_svd_ekf,
)
from .observability import (
    compute_observability,
    greedy_qr_probe_selection,
    screen_probe_banks,
)
from .priors import (
    build_photonic_fab_prior,
    build_two_block_process_std,
    load_foundry_prior_summary,
    propagate_prior,
    shape_prior_std,
)
from .types import (
    ControlAction,
    ObservabilityReport,
    PosteriorState,
    PriorMode,
    PriorSpec,
    RolloutResult,
    StepReport,
)

__all__ = [
    "PriorMode",
    "PriorSpec",
    "PosteriorState",
    "ObservabilityReport",
    "ControlAction",
    "StepReport",
    "RolloutResult",
    "whitened_svd_ekf",
    "cholesky_ekf_reference",
    "iterated_ekf",
    "compute_nis",
    "compute_excess_control_risk",
    "compute_observability",
    "screen_probe_banks",
    "greedy_qr_probe_selection",
    "shape_prior_std",
    "build_photonic_fab_prior",
    "build_two_block_process_std",
    "propagate_prior",
    "load_foundry_prior_summary",
    "BaseController",
    "UnityGainController",
    "FractionalGainController",
    "NISFreezeController",
    "PhaseDominatedController",
    "PCMSelectiveRefreshController",
]

"""porttrack: Physics-informed sparse tracking of drifting analog neural networks.

Reference implementation accompanying:
  F. Feng, J. E. Prilepsky, P. Freire, and S. K. Turitsyn,
  *Physics-informed sparse tracking of drifting analog neural networks* (2026).

Provides a unified, architecture-agnostic Bayesian state-space tracking library
spanning integrated photonics (Clements & Reck MZI meshes, microring weight
banks, Kerr-nonlinear photonic integrated networks) and electronic in-memory
computing (IBM-calibrated phase-change memory crossbars).
"""

from __future__ import annotations

__version__ = "1.0.0"
__author__ = "Fan Feng, Jaroslaw E. Prilepsky, Pedro Freire, Sergei K. Turitsyn"
__license__ = "MIT"

from .architectures import (
    AnalogCircuit,
    ClementsMesh,
    Hermes2Device,
    KerrPINLayer,
    MRRPhysicsConfig,
    MRRWeightBank,
    PCMCrossbar,
    PCMDriftWorld,
    PCMLikeDevice,
    ReckMesh,
    apply_gdc_rescaling,
    clements_unitary,
    estimate_online_scalar_decay,
    pcm_log_timestamps,
    phase_invariant_fidelity,
    random_optical_probes,
    unitary_fidelity,
)
from .baselines import (
    ExponentialRidgeReadoutRefit,
    sample_brownian_bridge,
)
from .core import (
    BaseController,
    ControlAction,
    FractionalGainController,
    NISFreezeController,
    ObservabilityReport,
    PCMSelectiveRefreshController,
    PhaseDominatedController,
    PosteriorState,
    PriorMode,
    PriorSpec,
    RolloutResult,
    StepReport,
    UnityGainController,
    build_photonic_fab_prior,
    build_two_block_process_std,
    cholesky_ekf_reference,
    compute_excess_control_risk,
    compute_nis,
    compute_observability,
    greedy_qr_probe_selection,
    iterated_ekf,
    load_foundry_prior_summary,
    propagate_prior,
    screen_probe_banks,
    shape_prior_std,
    whitened_svd_ekf,
)
from .tracker import PortTracker

__all__ = [
    "__version__",
    "PortTracker",
    # Core types
    "PriorMode",
    "PriorSpec",
    "PosteriorState",
    "ObservabilityReport",
    "ControlAction",
    "StepReport",
    "RolloutResult",
    # Inference & risk theory
    "whitened_svd_ekf",
    "cholesky_ekf_reference",
    "iterated_ekf",
    "compute_nis",
    "compute_excess_control_risk",
    # Observability & probe selection
    "compute_observability",
    "screen_probe_banks",
    "greedy_qr_probe_selection",
    # Priors & recursion
    "shape_prior_std",
    "build_photonic_fab_prior",
    "build_two_block_process_std",
    "propagate_prior",
    "load_foundry_prior_summary",
    # Controllers
    "BaseController",
    "UnityGainController",
    "FractionalGainController",
    "NISFreezeController",
    "PhaseDominatedController",
    "PCMSelectiveRefreshController",
    # Architectures
    "AnalogCircuit",
    "ClementsMesh",
    "ReckMesh",
    "MRRWeightBank",
    "MRRPhysicsConfig",
    "KerrPINLayer",
    "PCMCrossbar",
    "PCMDriftWorld",
    "PCMLikeDevice",
    "Hermes2Device",
    "clements_unitary",
    "unitary_fidelity",
    "phase_invariant_fidelity",
    "random_optical_probes",
    "pcm_log_timestamps",
    "estimate_online_scalar_decay",
    "apply_gdc_rescaling",
    # Baselines
    "ExponentialRidgeReadoutRefit",
    "sample_brownian_bridge",
]

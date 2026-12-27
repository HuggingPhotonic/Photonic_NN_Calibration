"""porttrack: Photonic Neural Network Calibration from Sparse Measurements.

Reference implementation accompanying:
  F. Feng, J. E. Prilepsky, P. Freire, and S. K. Turitsyn,
  *Photonic Neural Network Calibration from Sparse Measurements* (2026).

Provides a unified, architecture-agnostic Bayesian state-space tracking library
for integrated photonic neural networks, including Clements and Reck
Mach-Zehnder interferometer (MZI) meshes, microring resonator (MRR) weight
banks, and Kerr-nonlinear photonic integrated networks (PINs).
"""

from __future__ import annotations

__version__ = "1.0.2"
__author__ = "Fan Feng, Jaroslaw E. Prilepsky, Pedro Freire, Sergei K. Turitsyn"
__license__ = "MIT"

from .architectures import (
    AnalogCircuit,
    ClementsMesh,
    KerrPINLayer,
    MRRPhysicsConfig,
    MRRWeightBank,
    ReckMesh,
    clements_unitary,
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
    # Architectures
    "AnalogCircuit",
    "ClementsMesh",
    "ReckMesh",
    "MRRWeightBank",
    "MRRPhysicsConfig",
    "KerrPINLayer",
    "clements_unitary",
    "unitary_fidelity",
    "phase_invariant_fidelity",
    "random_optical_probes",
    # Baselines
    "ExponentialRidgeReadoutRefit",
    "sample_brownian_bridge",
]

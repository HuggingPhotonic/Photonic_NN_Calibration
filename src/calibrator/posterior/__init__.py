"""Architecture-agnostic closed-form posterior estimators.

This sub-package holds posterior approximators that are orthogonal to any
particular photonic mesh. Modules here accept a callable forward model
and tensor-valued priors / noise descriptions; they must not import
architecture-specific code (Clements, Reck, MRR, PIN, PCNN, …). Clients
wrap the concrete architecture in a thin adapter before calling.

The sibling `src.calibrator.*` modules contain VI-based calibrators that
instantiate `BayesianCalibrator` per architecture — those are NOT the
intended reuse point for Method E / Method F posteriors. Use the
callable-based interfaces here instead.
"""
from .linearized_kalman import LinearizedKalman, LinearizedKalmanResult
from .delta_reparam_vi import DeltaReparamResult, DeltaReparamVI
from .posterior_predictive import (
    PosteriorPredictiveController,
    PosteriorPredictiveResult,
    gaussian_diag_sampler,
    make_jacobian_weighted_l2_loss,
    make_weight_l2_loss,
)

__all__ = [
    "LinearizedKalman",
    "LinearizedKalmanResult",
    "DeltaReparamVI",
    "DeltaReparamResult",
    "PosteriorPredictiveController",
    "PosteriorPredictiveResult",
    "gaussian_diag_sampler",
    "make_jacobian_weighted_l2_loss",
    "make_weight_l2_loss",
]

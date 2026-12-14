"""Reference electronic compensation and latency-bridge evaluation baselines."""

from .electronic_refit import ExponentialRidgeReadoutRefit, sample_brownian_bridge

__all__ = [
    "ExponentialRidgeReadoutRefit",
    "sample_brownian_bridge",
]

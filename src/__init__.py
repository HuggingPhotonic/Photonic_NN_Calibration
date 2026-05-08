"""pnn_bayes: physics-informed Bayesian calibration of analogue hardware.

Reference implementation accompanying the manuscript
*A computational framework for analogue-hardware deployment calibration via
physics-informed Bayesian inference.*

The framework has three components:

1. **Physics-informed prior construction.** A structured Gaussian prior over the
   deployed device state is built by Monte-Carlo propagation of fabrication
   tolerances through a calibrated digital twin (varFDTD/MODE lookup tables for
   photonic primitives; replaceable for other analogue substrates).
   See :mod:`pnn_bayes.priors.fabrication`.

2. **Sequential Bayesian inference.** Per-window posterior over the latent device
   state is computed by mean-field variational inference, or by an iterated
   extended Kalman smoother in the cos/sin-folded nonlinear regime.
   See :mod:`pnn_bayes.inference`.

3. **Posterior-shrinkage closed-loop control.** The posterior mean drives a
   shrinkage update on the on-chip phase-shifter heaters; the cycle repeats at
   the next deployment window.
   See :mod:`pnn_bayes.calibrator`.

The reference implementation is exercised on four photonic primitives (Clements
and Reck Mach--Zehnder meshes, microring weight banks and a hybrid Photonic
Integrated Network) and three downstream task families (classification,
reconstruction, motion generation). The same framework extends to any analogue
substrate whose fabrication tolerances can be characterised through a calibrated
digital twin (memristive crossbars, programmable RF-photonic filters, ...).

Quick start
-----------

>>> from pnn_bayes import BayesianCalibrator, fabrication_monte_carlo
>>> from pnn_bayes.calibrator import build_clements_mesh
>>> mesh = build_clements_mesh(n_modes=8)
>>> prior = fabrication_monte_carlo(...)        # see docstring
>>> calibrator = BayesianCalibrator(mesh=mesh, prior=prior, ...)
>>> posterior = calibrator.step(observation=...)
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Feng Fan"
__license__ = "MIT"


# --- Public API surface ----------------------------------------------------
# Importing from sub-modules lazily so a missing optional dependency in one
# sub-package does not break ``import pnn_bayes`` as a whole.

from .calibrator.base import (  # noqa: E402,F401
    BayesianCalibrator,
    JointObservation,
    Posterior,
    ELBOTolerance,
    VIConvergenceReport,
)
from .calibrator.clements import (  # noqa: E402,F401
    ClementsMesh,
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
    mzi_block,
)
from .priors.fabrication import (  # noqa: E402,F401
    FabricationMCResult,
    LUT2D,
    fabrication_monte_carlo,
    load_coupler_lut,
    sample_geometry,
)


__all__ = [
    # Versioning
    "__version__",
    # Calibrator core
    "BayesianCalibrator",
    "JointObservation",
    "Posterior",
    "ELBOTolerance",
    "VIConvergenceReport",
    # Architecture: Clements MZI mesh
    "ClementsMesh",
    "build_clements_mesh",
    "clements_unitary",
    "intensity_from_unitary",
    "mzi_block",
    # Physics-informed prior
    "FabricationMCResult",
    "LUT2D",
    "fabrication_monte_carlo",
    "load_coupler_lut",
    "sample_geometry",
]

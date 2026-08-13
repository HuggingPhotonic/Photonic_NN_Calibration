"""Architecture-agnostic observation-channel models.

The historical default for blind calibration on integrated photonic
platforms is intensity-only: the calibrator sees |U·E|^2 per output
port. Under identity probes and a mean-field Gaussian posterior this
observation channel has a 2N-dim gauge nullspace — a diagonal-unitary
global-phase rescaling of z leaves every intensity invariant — which
caps the Jacobian rank far below n_params. In the near-identity regime
that the Clements MNIST classifier actually deploys in, the rank is
empirically 43/240 (Diagnostic A; see outputs/method_e_report.md).

This sub-package holds *alternative* observation channels that can
break the gauge. The first citizen is `PhaseSensitiveObservation`,
which models heterodyne / coherent detection: both Re(U·E) and
Im(U·E) are recorded at each output port via a balanced-photodetector
pair referenced to a known local-oscillator phase. The complex field
carries the global phase that |U·E|^2 discards, so the Jacobian with
respect to z is full rank (n_params = 240 for N=16) under a known LO
reference.

Modules here must remain architecture-agnostic: no imports of
ClementsMesh, ReckMesh, MRRBank, PIN, PCNN, … Clients wrap their
forward in a closure and pass it in. This mirrors the
`src.calibrator.posterior` sub-package so the two axes of variation —
posterior form and observation channel — compose cleanly.

The `.probe_basis` utilities (identity/Hadamard/Haar probes and a
generic intensity-forward factory) will be added in a follow-up and
are not imported here by default to keep this package's import surface
minimal.
"""
try:  # phase-sensitive channel is being added in a parallel effort; tolerate absence.
    from .phase_sensitive import (  # noqa: F401
        PhaseSensitiveObservation,
        PhaseSensitiveResult,
        stack_complex_observation,
        unstack_complex_observation,
    )
    _PHASE_SENSITIVE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PHASE_SENSITIVE_AVAILABLE = False

__all__ = []
if _PHASE_SENSITIVE_AVAILABLE:
    __all__.extend([
        "PhaseSensitiveObservation",
        "PhaseSensitiveResult",
        "stack_complex_observation",
        "unstack_complex_observation",
    ])

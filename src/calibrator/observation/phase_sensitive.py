"""Heterodyne / coherent-field observation channel.

Physics
-------
A unitary mesh U acting on an input complex field E produces an output
complex field

    y_k = (U · E_k) in C^N

for each probe k = 1..K. Intensity-only detection measures
|y_k|^2 elementwise and throws away the global phase of y_k — that is
the N-dim gauge ambiguity that intensity calibration cannot resolve
(for one probe; K probes see K independent such ambiguities but they
alias back to 2N-dim for identity probes in Clements at near-identity
z, see outputs/method_e_report.md).

Heterodyne / coherent detection mixes y_k with a known local-oscillator
reference and records both the in-phase (I) and quadrature (Q)
quadratures per output port. With a known LO phase the recorded
observation is

    obs_real_k = Re(y_k)    in R^N
    obs_imag_k = Im(y_k)    in R^N

so each probe contributes 2N real scalars. Stacked per-probe this is
an observation vector of shape (K, 2, N) or, flattened in the
convention chosen here, a 1-D vector of length K*2*N. The Jacobian of
this observation with respect to the mesh's 2N(N-1)/2 real parameters
has no gauge nullspace: global phase on y is a rotation in the (Re, Im)
plane, which is observable.

Noise model
-----------
Balanced heterodyne yields shot-noise-limited detection with Gaussian
noise on each quadrature, of std σ_het. For a fair SNR comparison vs
intensity detection we set σ_het = σ_read (the same fixed read-noise
floor that the baseline intensity likelihood uses; see
`experiments/task_recovery_pilot/config_clements_mnist_smoke.yaml`
`noise.intensity_sigma`). Shot noise in amplitude detection scales as
sqrt(|LO|^2 + |y|^2), dominated by the strong LO, so a homoscedastic
Gaussian is the standard first-order model. Callers who want a shot-
proportional noise model can pass a custom `sigma_fn`.

Known-LO-phase assumption
-------------------------
This module assumes the LO reference is phase-locked to the same
absolute phase that defines the mesh parameterization. Relaxing this
adds a 1-dim global-phase ambiguity on top of the Im channel. See
comment in `PhaseSensitiveObservation.log_likelihood`.

Architecture-agnostic constraint
--------------------------------
Mirrors `src.calibrator.posterior.linearized_kalman` and
`src.calibrator.posterior.delta_reparam_vi`: callers pass a
`mesh_unitary_fn(z) -> (N, N) complex tensor` and a probe basis, never
ClementsMesh / ReckMesh / … This module never imports any architecture-
specific symbol.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch


# Mesh-unitary callable: maps a 1-D real parameter vector to an (N, N)
# complex tensor. Must be differentiable under torch.autograd.
MeshUnitaryFn = Callable[[torch.Tensor], torch.Tensor]


# ----------------------------------------------------------------------
# Layout helpers
#
# Observation layout (flat):
#   obs[i] for i in 0 .. K*2*N - 1
#   obs[k*2*N + 0*N + n]  = Re( (U @ E_k)[n] )
#   obs[k*2*N + 1*N + n]  = Im( (U @ E_k)[n] )
# This means the Re block of probe k comes before the Im block of
# probe k. Equivalent to reshape (K, 2, N) with the "2" axis being
# (Re, Im). Flatten in row-major / C order to get the 1-D form.


def stack_complex_observation(y_complex: torch.Tensor) -> torch.Tensor:
    """Stack (Re, Im) of a (K, N) or (..., N) complex tensor into a
    real tensor of shape (K, 2, N).

    Input may be (K, N) or any batch of (..., N); the Re/Im axis is
    always inserted at `dim=-2` just before the output-port axis. This
    keeps per-probe Re then Im contiguous in memory, which is the
    convention used by `PhaseSensitiveObservation.forward`.
    """
    if not torch.is_complex(y_complex):
        raise TypeError(
            f"stack_complex_observation expects a complex tensor, got "
            f"dtype {y_complex.dtype}"
        )
    return torch.stack([y_complex.real, y_complex.imag], dim=-2)


def unstack_complex_observation(obs_real: torch.Tensor) -> torch.Tensor:
    """Inverse of `stack_complex_observation`. Expects a (..., 2, N)
    real tensor and returns a (..., N) complex tensor."""
    if obs_real.shape[-2] != 2:
        raise ValueError(
            f"unstack_complex_observation expects shape (..., 2, N); got "
            f"last two dims {tuple(obs_real.shape[-2:])}"
        )
    return torch.complex(obs_real[..., 0, :], obs_real[..., 1, :])


# ----------------------------------------------------------------------
# Result container (not strictly needed for VI but kept for parity with
# posterior-side dataclasses)


@dataclass
class PhaseSensitiveResult:
    """Summary returned by `PhaseSensitiveObservation.simulate`."""

    obs: torch.Tensor                 # (K, 2, N) real
    clean: torch.Tensor               # (K, 2, N) real — noise-free prediction
    sigma_het: float
    shape: tuple                      # (K, 2, N)
    probe_basis: torch.Tensor = field(repr=False)


# ----------------------------------------------------------------------
# Main module


class PhaseSensitiveObservation:
    """Heterodyne coherent-field forward and Gaussian log-likelihood.

    Parameters
    ----------
    mesh_unitary_fn:
        Callable z -> (N, N) complex tensor. Differentiable. This is the
        only architecture coupling the module has; pass a closure over
        `ClementsMesh`, `ReckMesh`, etc., at construction time.
    probe_basis:
        Complex tensor of shape (K, N). Each row `probe_basis[k]` is the
        input field E_k of probe k. Identity probes are
        `torch.eye(N, dtype=torch.complex64)`.
    sigma_het:
        Per-quadrature Gaussian noise std. Identical for Re and Im.
        For SNR-fair comparison with the intensity channel set this to
        the same σ_read the intensity likelihood uses.
    sigma_fn:
        Optional callable (y_clean_complex) -> per-element sigma of the
        same shape as the stacked real obs. When None (default) the
        module uses a homoscedastic sigma_het on every element. Pass a
        closure if you want a shot-proportional model; the stacked
        (Re, Im) convention means the returned tensor must have shape
        (..., 2, N) matching the forward output.

    Notes
    -----
    No z-/dz-space assumption is baked in: `z` is just "the input to
    `mesh_unitary_fn`". The posterior machinery in
    `src.calibrator.posterior.linearized_kalman` can consume this
    module's `forward` as its forward model (after a small flatten
    adapter), and the VI machinery can consume its `log_likelihood`
    directly.
    """

    def __init__(
        self,
        mesh_unitary_fn: MeshUnitaryFn,
        probe_basis: torch.Tensor,
        sigma_het: float,
        *,
        sigma_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        if not torch.is_complex(probe_basis):
            raise TypeError(
                f"probe_basis must be complex, got dtype {probe_basis.dtype}"
            )
        if probe_basis.dim() != 2:
            raise ValueError(
                f"probe_basis must be (K, N) 2-D, got shape "
                f"{tuple(probe_basis.shape)}"
            )
        if sigma_het <= 0:
            raise ValueError(f"sigma_het must be > 0, got {sigma_het}")
        self.mesh_unitary_fn = mesh_unitary_fn
        self.probe_basis = probe_basis.detach().clone()
        self.sigma_het = float(sigma_het)
        self.sigma_fn = sigma_fn
        self.K, self.N = probe_basis.shape

    # ------------------------------------------------------------------
    # Forward

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Stacked (Re, Im) of U·E for every probe.

        Returns a real tensor of shape (K, 2, N): per-probe Re in slot 0
        of axis -2, Im in slot 1. Gradients flow through z via
        `mesh_unitary_fn`.
        """
        U = self.mesh_unitary_fn(z)
        if not torch.is_complex(U):
            raise TypeError(
                f"mesh_unitary_fn must return a complex tensor, got "
                f"dtype {U.dtype}"
            )
        if U.dim() != 2 or U.shape[0] != self.N or U.shape[1] != self.N:
            raise ValueError(
                f"mesh_unitary_fn must return an (N, N) matrix with N="
                f"{self.N}, got shape {tuple(U.shape)}"
            )
        # (K, N) = (K, N) @ (N, N)^T  →  y_k = U @ E_k
        # probe_basis is (K, N) with E_k as row k.
        y_complex = self.probe_basis.to(U.dtype) @ U.t()
        return stack_complex_observation(y_complex)

    def forward_flat(self, z: torch.Tensor) -> torch.Tensor:
        """Same as `forward` but returns a 1-D tensor of length K*2*N.

        Provided for use with posterior modules (linearized_kalman,
        delta_reparam_vi) that expect flat obs vectors.
        """
        return self.forward(z).reshape(-1)

    # ------------------------------------------------------------------
    # Likelihood

    def _sigma_tensor(self, pred: torch.Tensor) -> torch.Tensor:
        """Per-element Gaussian std matching `pred` shape.

        `pred` is expected to be either (K, 2, N) or (K*2*N,). If the
        user supplied `sigma_fn`, delegate to it on the un-flattened
        tensor; otherwise broadcast the scalar `sigma_het`.
        """
        if self.sigma_fn is None:
            return torch.full_like(pred, self.sigma_het, dtype=pred.dtype)
        pred_3d = pred.view(self.K, 2, self.N) if pred.dim() == 1 else pred
        sig = self.sigma_fn(pred_3d)
        if sig.shape != pred_3d.shape:
            raise ValueError(
                f"sigma_fn returned shape {tuple(sig.shape)}; expected "
                f"{tuple(pred_3d.shape)}"
            )
        return sig.reshape(pred.shape).clamp_min(1e-12)

    def log_likelihood(
        self,
        obs: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Gaussian log-likelihood log p(obs | z) summed over all
        (probe, quadrature, port) triples.

        `obs` can be (K, 2, N) real or (K*2*N,) real; whichever it is
        must match the shape convention the caller uses with `forward`.
        This returns a scalar torch.Tensor differentiable in z.

        Assumes a known LO phase reference. When the LO phase is
        unknown, the Im block has a 1-dim global rotation ambiguity
        that stacks on top of the usual 2N intensity gauge — callers
        who want to relax this should parameterize a per-probe LO
        phase and integrate / maximize over it.
        """
        pred = self.forward(z)
        if obs.shape != pred.shape:
            # Accept flat obs as a convenience.
            if obs.numel() == pred.numel():
                pred = pred.reshape(obs.shape)
            else:
                raise ValueError(
                    f"obs shape {tuple(obs.shape)} incompatible with "
                    f"forward(z) shape {tuple(pred.shape)}"
                )
        sigma = self._sigma_tensor(pred)
        # Element-wise N(obs; pred, sigma).
        log_two_pi = math.log(2.0 * math.pi)
        sq = ((obs - pred) / sigma).pow(2)
        return -0.5 * (sq.sum() + 2.0 * sigma.log().sum() + pred.numel() * log_two_pi)

    # ------------------------------------------------------------------
    # Synthesis

    def simulate(
        self,
        z_true: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> PhaseSensitiveResult:
        """Synthesize a noisy heterodyne observation at z_true.

        Returns a `PhaseSensitiveResult` with the noisy stacked
        observation at `obs`, the clean expectation at `clean`, and the
        sigma/probe_basis used. The clean expectation is differentiable-
        detached (we only need the floats for downstream Gaussian
        sampling).

        Seeding: the caller passes a `torch.Generator` so seed reuse
        across intensity and phase-sensitive baselines is explicit.
        """
        with torch.no_grad():
            clean = self.forward(z_true)
            sigma = self._sigma_tensor(clean)
            if generator is None:
                eps = torch.randn_like(clean)
            else:
                eps = torch.empty_like(clean)
                eps.normal_(generator=generator)
            obs = clean + sigma * eps
        return PhaseSensitiveResult(
            obs=obs,
            clean=clean,
            sigma_het=self.sigma_het,
            shape=tuple(obs.shape),
            probe_basis=self.probe_basis,
        )


__all__ = [
    "PhaseSensitiveObservation",
    "PhaseSensitiveResult",
    "MeshUnitaryFn",
    "stack_complex_observation",
    "unstack_complex_observation",
]

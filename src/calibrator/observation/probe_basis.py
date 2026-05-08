"""Architecture-agnostic probe-basis constructors for intensity-only
observations.

Key construct
-------------
A probe basis is a ``(K, N)`` matrix ``E`` whose rows are input-field
probes into an ``N``-port mesh. Given a unitary ``U`` the per-probe
output intensity is ``|U · E_k^T|^2 ∈ R^N``, flattened to a
``(K·N,)`` measurement vector ``y``. The Jacobian ``∂y/∂z`` of this
vector w.r.t. calibration parameters ``z`` is what probe choice
changes.

Why this module exists
----------------------
Intensity-only measurements have at minimum an ``N``-dim output-phase
gauge null (``U → diag(e^{iβ})·U`` leaves ``|U E_k|^2`` invariant for
any probe). The identity basis ``E = I_N`` **additionally** exhibits
an ``N``-dim input-phase gauge null (``U → U·diag(e^{iα})`` also
leaves ``|U e_k|^2`` invariant), for a total 2N-dim null and a
theoretical rank ceiling ``n_params - 2N``. Non-identity bases
(Haar, Hadamard, random Gaussian, phase-modulated) break the
input-side gauge, lifting the ceiling to ``n_params - N``. The
question this module was built to probe: does replacing the identity
basis with a gauge-breaking probe actually **raise** observed rank at
a near-identity operating point, or is the rank bottlenecked by
something other than intensity-only gauge?

All constructors are mesh-agnostic. ``make_intensity_forward`` is the
only place domain knowledge enters — and it does so through a single
callable ``mesh_unitary_fn`` that maps ``z`` → a complex ``(N, N)``
unitary. No Clements / Reck / MRR code is imported here.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch


# ---------------------------------------------------------------------------
# Probe bases
# ---------------------------------------------------------------------------
def identity_basis(n: int) -> torch.Tensor:
    """Standard one-hot (identity) probe basis.

    Returns a ``(N, N)`` real-valued (complex-cast) matrix whose rows
    are ``e_1, ..., e_N``. This is the baseline used throughout the
    §2.3 task-recovery pipeline and carries a full 2N-dim intensity-
    only gauge null.
    """
    return torch.eye(n, dtype=torch.complex64)


def haar_unitary_basis(
    n: int, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """Haar-random unitary probe basis ``E ∈ U(N)``.

    Drawn via the QR-decomposition of a complex standard Gaussian with
    the Mezzadri (2007) phase fix to make the distribution Haar.
    Returns a ``(N, N)`` complex matrix whose rows are mutually
    orthonormal ``N``-dim complex vectors.

    Gauge note: because each row mixes all ports, the ``U →
    U·diag(e^{iα})`` gauge no longer leaves the intensity invariant,
    so the theoretical rank ceiling becomes ``n_params - N`` rather
    than ``n_params - 2N``.
    """
    g = generator
    real = torch.randn(n, n, generator=g, dtype=torch.float32)
    imag = torch.randn(n, n, generator=g, dtype=torch.float32)
    Z = torch.complex(real, imag) / math.sqrt(2.0)
    Q, R = torch.linalg.qr(Z)
    # Mezzadri phase fix: multiply columns of Q by diag(R)/|diag(R)|.
    diag = torch.diagonal(R)
    ph = diag / diag.abs().clamp_min(1e-12)
    Q = Q * ph.unsqueeze(0)
    return Q


def hadamard_basis(n: int) -> torch.Tensor:
    """Walsh–Hadamard probe basis, requires ``n`` to be a power of two.

    Returns a ``(N, N)`` complex (real-valued cast) matrix whose rows
    are ``{+1, -1}^N / sqrt(N)`` orthonormal Hadamard rows. Classical,
    deterministic, no RNG.
    """
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard basis requires n a power of two, got n={n}")
    H = torch.ones((1, 1), dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat(
            (
                torch.cat((H, H), dim=1),
                torch.cat((H, -H), dim=1),
            ),
            dim=0,
        )
    H = H / math.sqrt(float(n))
    return H.to(torch.complex64)


def random_complex_gaussian_basis(
    n: int, k: int, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """``(K, N)`` complex-Gaussian probe basis with unit-norm rows.

    Non-unitary; ``K`` can be any positive integer (supports K > N
    oversampling for redundancy experiments). Each row is drawn i.i.d.
    complex standard Gaussian then L2-normalized so that each probe
    has unit input power — matching the convention of Haar-unitary
    rows (which trivially have unit norm).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    real = torch.randn(k, n, generator=generator, dtype=torch.float32)
    imag = torch.randn(k, n, generator=generator, dtype=torch.float32)
    Z = torch.complex(real, imag) / math.sqrt(2.0)
    norms = Z.abs().pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    return Z / norms


def modulated_phase_identity(
    n: int, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """Identity magnitudes with i.i.d. uniform random input phases.

    Returns ``diag(exp i·φ) ∈ C^{N×N}`` with ``φ_k ~ U[0, 2π)``. This
    probe sends unit power into each port independently (like the
    identity basis), but each probe carries a distinct global phase.

    The one-hot magnitude structure means each probe still excites a
    single input port, so the input-phase gauge ``U → U·diag(e^{iα})``
    still leaves ``|U·e^{iφ_k}·e_k|^2 = |e^{iφ_k}|^2 · |U e_k|^2 =
    |U e_k|^2`` invariant. In other words: **this basis does NOT
    break the input-side gauge**, because per-probe global phases
    cancel out of intensity. Included as a within-family control to
    demonstrate that what matters is *mixing input ports*, not simply
    adding phases.
    """
    g = generator
    phi = torch.rand(n, generator=g, dtype=torch.float32) * (2.0 * math.pi)
    E = torch.exp(1j * phi.to(torch.complex64)).diag()
    return E


# ---------------------------------------------------------------------------
# Intensity-forward factory
# ---------------------------------------------------------------------------
def make_intensity_forward(
    mesh_unitary_fn: Callable[[torch.Tensor], torch.Tensor],
    basis: torch.Tensor,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a ``(z) -> flat |U·E^T|^2`` callable.

    ``mesh_unitary_fn`` is the only domain-specific hook. It must map
    a real parameter vector ``z`` to an ``(N, N)`` complex unitary
    tensor whose gradients flow back through ``z``.

    ``basis`` is a ``(K, N)`` complex probe matrix (rows = probes).
    The returned callable computes ``|U · basis^T|^2`` and flattens
    row-major so that index ``k*N + i`` is output port ``i`` under
    probe ``k`` — matching the convention used by
    ``diagnostic_jacobian_rank.intensity_forward`` and the VI pipeline.
    """
    basis_t = basis.to(torch.complex64).t().contiguous()

    def _fwd(z: torch.Tensor) -> torch.Tensor:
        U = mesh_unitary_fn(z).to(torch.complex64)
        out = U @ basis_t  # (N, K)
        I = out.real.pow(2) + out.imag.pow(2)  # (N, K)
        # Row-major (K, N) flatten so that flat[k*N + i] = I_probe_k[port i].
        I_kN = I.t().contiguous()
        return I_kN.flatten()

    return _fwd


__all__ = [
    "identity_basis",
    "haar_unitary_basis",
    "hadamard_basis",
    "random_complex_gaussian_basis",
    "modulated_phase_identity",
    "make_intensity_forward",
]

"""Clements N-mode Mach-Zehnder interferometer (MZI) photonic mesh (Eq. 1)."""

from __future__ import annotations

import math
from typing import Mapping

import torch

from .base import AnalogCircuit


def build_clements_pairs(n_modes: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Build standard N-column Clements alternating-offset pair schedule."""
    if n_modes < 2:
        raise ValueError(f"Clements mesh requires n_modes >= 2, got {n_modes}")
    layers: list[tuple[tuple[int, int], ...]] = []
    for col in range(n_modes):
        start = 0 if (col % 2 == 0) else 1
        layers.append(tuple((i, i + 1) for i in range(start, n_modes - 1, 2)))
    return tuple(layers)


def mzi_unitary_2x2(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Exact 2x2 MZI unitary cell (Eq. 1) in complex128.

    ``U_MZI(theta, phi) = [[e^{i phi} cos(theta/2), i sin(theta/2)],``
    ``                     [i e^{i phi} sin(theta/2), cos(theta/2)]]``.
    """
    th = theta.to(torch.float64)
    ph = phi.to(torch.float64)
    c = torch.cos(0.5 * th).to(torch.complex128)
    s = torch.sin(0.5 * th).to(torch.complex128)
    ejphi = torch.exp(1j * ph.to(torch.complex128))
    row0 = torch.stack([ejphi * c, 1j * s], dim=-1)
    row1 = torch.stack([1j * ejphi * s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def clements_unitary(
    params: torch.Tensor,
    n_modes: int,
    pair_layers: tuple[tuple[tuple[int, int], ...], ...] | None = None,
    *,
    static_theta_offset: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assemble the exact N x N Clements unitary in complex128 (differentiable)."""
    layers = build_clements_pairs(n_modes) if pair_layers is None else pair_layers
    n_mzi = sum(len(layer) for layer in layers)
    p64 = params.to(torch.float64)
    if p64.numel() != 2 * n_mzi:
        raise ValueError(f"Expected {2 * n_mzi} parameters for {n_modes}-mode mesh, got {p64.numel()}")

    theta = p64[:n_mzi]
    if static_theta_offset is not None:
        theta = theta + static_theta_offset.to(dtype=torch.float64, device=p64.device)
    phi = p64[n_mzi:]

    U = torch.eye(n_modes, dtype=torch.complex128, device=p64.device)
    idx = 0
    for layer in layers:
        for i, j in layer:
            c = torch.cos(0.5 * theta[idx])
            s = torch.sin(0.5 * theta[idx])
            ejphi = torch.exp(1j * phi[idx].to(torch.complex128))
            row_i = U[i].clone()
            row_j = U[j].clone()
            U[i] = ejphi * c * row_i + (1j * s) * row_j
            U[j] = (1j * ejphi * s) * row_i + c * row_j
            idx += 1
    return U


def unitary_fidelity(U_a: torch.Tensor, U_b: torch.Tensor) -> float:
    """Hilbert-Schmidt unitary fidelity ``|Tr(U_a^dagger U_b)|^2 / N^2``."""
    n = U_a.shape[0]
    tr = torch.trace(U_a.conj().T @ U_b)
    return float((tr.abs().square().item()) / (n * n))


def phase_invariant_fidelity(U_a: torch.Tensor, U_b: torch.Tensor) -> float:
    """Output-phase-invariant fidelity ``max_psi |Tr(U_a^dagger diag(e^{i psi}) U_b)|^2 / N^2``.

    Equals ``(sum_m |sum_j U_{a,mj}^* U_{b,mj}|)^2 / N^2``, which is strictly
    invariant to unobservable output-port optical phases ``diag(e^{i psi})``.
    """
    n = U_a.shape[0]
    row_inner_abs = torch.abs(torch.sum(U_a.conj() * U_b, dim=1))
    return float((row_inner_abs.sum().square().item()) / (n * n))


def random_optical_probes(
    n_probes: int,
    n_modes: int,
    *,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Generate ``K`` unit-norm complex coherent probe vectors of shape ``(K, N)``."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    re = torch.randn(n_probes, n_modes, dtype=torch.float64, generator=rng)
    im = torch.randn(n_probes, n_modes, dtype=torch.float64, generator=rng)
    probes = torch.complex(re, im).to(device)
    return probes / probes.norm(dim=-1, keepdim=True)


class ClementsMesh(AnalogCircuit):
    """Differentiable N-mode Clements MZI mesh with square-law intensity readout.

    Parameter packing convention:
      ``z[:n_mzi]``       = internal splitting angles ``theta`` (layer-major)
      ``z[n_mzi:2*n_mzi]`` = external thermo-optic phases ``phi`` (layer-major)
    """

    def __init__(
        self,
        n_modes: int = 16,
        *,
        sigma_read: float = 0.02,
        shot_coeff: float = 0.004,
        static_theta_offset: torch.Tensor | None = None,
    ) -> None:
        self.n_modes = int(n_modes)
        self.pair_layers = build_clements_pairs(self.n_modes)
        self.n_mzi = sum(len(layer) for layer in self.pair_layers)
        self.sigma_read = float(sigma_read)
        self.shot_coeff = float(shot_coeff)
        self.static_theta_offset = (
            None if static_theta_offset is None else static_theta_offset.detach().to(torch.float64)
        )

    @property
    def state_dim(self) -> int:
        return 2 * self.n_mzi

    @property
    def block_slices(self) -> Mapping[str, slice]:
        return {
            "theta": slice(0, self.n_mzi),
            "phi": slice(self.n_mzi, 2 * self.n_mzi),
        }

    def unitary(self, z: torch.Tensor) -> torch.Tensor:
        """Return the N x N complex128 transfer unitary ``U(z)``."""
        return clements_unitary(
            z,
            self.n_modes,
            self.pair_layers,
            static_theta_offset=self.static_theta_offset,
        )

    def forward_intensities(self, z: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        """Compute ``|U(z) x|^2`` for input batch ``inputs`` of shape ``(B, N)``."""
        U = self.unitary(z)
        x = inputs.to(dtype=torch.complex128, device=U.device)
        out = x @ U.T
        return out.real.square() + out.imag.square()

    def forward_probes(self, z: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
        """Return flattened probe intensity vector ``|U(z) X|^2`` of shape ``(K * N,)``."""
        return self.forward_intensities(z, probes).reshape(-1)

    def observation_std(self, y_clean: torch.Tensor) -> torch.Tensor:
        """Combined readout + shot-noise std ``sqrt(sigma_read^2 + c_shot * max(I, 0))``."""
        y64 = y_clean.detach().to(torch.float64).clamp_min(0.0)
        return torch.sqrt(self.sigma_read**2 + self.shot_coeff * y64)

    def sample_drift_trajectory(
        self,
        n_windows: int,
        *,
        sigma_theta_step: float = 0.020,
        sigma_phi_step: float = 0.100,
        ar1_retention: float = 1.0,
        seed: int = 0,
    ) -> torch.Tensor:
        """Generate paired per-window drift increments of shape ``(W, d)``.

        When ``ar1_retention == 1.0`` returns Brownian random-walk increments
        ``xi_w ~ N(0, diag(sigma_step^2))``; for ``0 < ar1_retention < 1`` returns
        stationary innovation draws scaled by ``sqrt(1 - rho^2)`` matching AR(1).
        """
        rng = torch.Generator(device="cpu").manual_seed(seed)
        step_std = torch.cat(
            [
                torch.full((self.n_mzi,), sigma_theta_step, dtype=torch.float64),
                torch.full((self.n_mzi,), sigma_phi_step, dtype=torch.float64),
            ]
        )
        scale = 1.0 if ar1_retention >= 1.0 else math.sqrt(max(1.0 - ar1_retention**2, 0.0))
        return torch.randn(n_windows, self.state_dim, dtype=torch.float64, generator=rng) * (scale * step_std)

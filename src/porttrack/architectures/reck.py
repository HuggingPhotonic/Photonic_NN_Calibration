"""Reck N-mode triangular Mach-Zehnder interferometer (MZI) photonic mesh."""

from __future__ import annotations

from typing import Mapping

import torch

from .base import AnalogCircuit
from .clements import clements_unitary


def build_reck_pairs(n_modes: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Build standard triangular Reck decomposition pair schedule (N(N-1)/2 MZIs)."""
    if n_modes < 2:
        raise ValueError(f"Reck mesh requires n_modes >= 2, got {n_modes}")
    layers: list[tuple[tuple[int, int], ...]] = []
    for col in range(n_modes - 1):
        for row in range(n_modes - 2, col - 1, -1):
            layers.append(((row, row + 1),))
    return tuple(layers)


class ReckMesh(AnalogCircuit):
    """Differentiable N-mode Reck triangular MZI mesh sharing the Eq. (1) MZI unit cell."""

    def __init__(
        self,
        n_modes: int = 16,
        *,
        sigma_read: float = 0.02,
        shot_coeff: float = 0.004,
        static_theta_offset: torch.Tensor | None = None,
    ) -> None:
        self.n_modes = int(n_modes)
        self.pair_layers = build_reck_pairs(self.n_modes)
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

    def forward_probes(self, z: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
        U = self.unitary(z)
        x = probes.to(dtype=torch.complex128, device=U.device)
        out = x @ U.T
        return (out.real.square() + out.imag.square()).reshape(-1)

    def observation_std(self, y_clean: torch.Tensor) -> torch.Tensor:
        y64 = y_clean.detach().to(torch.float64).clamp_min(0.0)
        return torch.sqrt(self.sigma_read**2 + self.shot_coeff * y64)

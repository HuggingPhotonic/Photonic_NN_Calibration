"""Abstract hardware circuit interface shared across photonic and electronic substrates."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping

import torch


class AnalogCircuit(ABC):
    """Differentiable physical forward model exposed to :class:`porttrack.PortTracker`."""

    @property
    @abstractmethod
    def state_dim(self) -> int:
        """Number of physical analog parameters ``d`` tracked in ``z``."""

    @property
    def block_slices(self) -> Mapping[str, slice]:
        """Named slices partitioning ``z`` into physical device blocks."""
        return {"all": slice(0, self.state_dim)}

    @abstractmethod
    def forward_probes(self, z: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
        """Evaluate clean flattened port observations ``h(z, probes)`` of shape ``(D,)``."""

    def observation_std(self, y_clean: torch.Tensor) -> torch.Tensor:
        """Per-measurement detector/ADC noise standard deviation of shape ``(D,)``."""
        return torch.full_like(y_clean.detach().to(torch.float64), 0.02)

    def jacobian(self, z: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
        """Exact forward-mode Jacobian ``dh/dz`` of shape ``(D, d)`` in float64."""
        z64 = z.detach().to(torch.float64)
        J = torch.func.jacfwd(lambda state: self.forward_probes(state, probes))(z64)
        if J.dim() == 1:
            J = J.unsqueeze(0)
        return J.detach().to(torch.float64)

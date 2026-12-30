"""Microring resonator (MRR) add-drop weight bank with thermal crosstalk (Equation S2)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import AnalogCircuit


@dataclass(frozen=True)
class MRRPhysicsConfig:
    """Physical constants of a silicon/SiN microring weight bank (Equation S2).

    Note: ``gamma_ring = lambda_c / (2 * q_eff)`` with default ``q_eff = 4500``.
    """

    q_eff: float = 4500.0
    center_wavelength_nm: float = 1550.0
    channel_span_nm: float = 0.8
    t_min: float = 0.02
    t_max: float = 0.98
    detuning_scale_nm: float = 3.0
    thermal_crosstalk_strength: float = 0.06
    thermal_crosstalk_decay: float = 1.2
    row_path_loss_db: float = 0.15
    col_path_loss_db: float = 0.15
    sigma_obs: float = 0.01


def _build_thermal_kernel(rows: int, cols: int, strength: float, decay: float) -> torch.Tensor:
    n = rows * cols
    coords = torch.cartesian_prod(
        torch.arange(rows, dtype=torch.float64),
        torch.arange(cols, dtype=torch.float64),
    )
    dists = torch.cdist(coords, coords, p=2.0)
    kernel = strength * torch.exp(-dists / max(decay, 1e-6))
    kernel.fill_diagonal_(1.0)
    return kernel


class MRRWeightBank(AnalogCircuit):
    """Differentiable signed or unsigned microring weight bank (Equation S2).

    For ``signed=True`` (balanced photodetection ``y = y_+ - y_-``), the state
    vector concatenates positive-bank and negative-bank heater drives so
    ``state_dim = 2 * rows * cols`` (e.g., ``16 x 32 x 2 = 1024`` rings).
    """

    def __init__(
        self,
        rows: int = 32,
        cols: int = 16,
        *,
        signed: bool = True,
        physics: MRRPhysicsConfig | None = None,
    ) -> None:
        self.rows = int(rows)
        self.cols = int(cols)
        self.signed = bool(signed)
        self.physics = MRRPhysicsConfig() if physics is None else physics

        self.thermal_kernel = _build_thermal_kernel(
            self.rows,
            self.cols,
            self.physics.thermal_crosstalk_strength,
            self.physics.thermal_crosstalk_decay,
        )
        if self.cols == 1:
            self.lambda_in_nm = torch.tensor([self.physics.center_wavelength_nm], dtype=torch.float64)
        else:
            half_span = 0.5 * self.physics.channel_span_nm
            self.lambda_in_nm = torch.linspace(
                self.physics.center_wavelength_nm - half_span,
                self.physics.center_wavelength_nm + half_span,
                steps=self.cols,
                dtype=torch.float64,
            )
        row_idx = torch.arange(self.rows, dtype=torch.float64).unsqueeze(1)
        col_idx = torch.arange(self.cols, dtype=torch.float64).unsqueeze(0)
        loss_db = row_idx * self.physics.row_path_loss_db + col_idx * self.physics.col_path_loss_db
        self.atten = torch.pow(10.0, -loss_db / 10.0)
        self.gamma_ring = self.physics.center_wavelength_nm / (2.0 * self.physics.q_eff)

    @property
    def bank_size(self) -> int:
        return self.rows * self.cols

    @property
    def state_dim(self) -> int:
        return (2 if self.signed else 1) * self.bank_size

    @property
    def block_slices(self) -> dict[str, slice]:
        if self.signed:
            return {
                "pos_bank": slice(0, self.bank_size),
                "neg_bank": slice(self.bank_size, 2 * self.bank_size),
            }
        return {"rings": slice(0, self.bank_size)}

    def _bank_transmission(self, theta_flat: torch.Tensor) -> torch.Tensor:
        th = theta_flat.to(torch.float64)
        k_th = self.thermal_kernel.to(th.device)
        th_eff = (k_th @ th).reshape(self.rows, self.cols)
        lam_res = self.physics.center_wavelength_nm + self.physics.detuning_scale_nm * torch.tanh(th_eff)
        delta = self.lambda_in_nm.to(th.device).unsqueeze(0) - lam_res
        lorentz = 1.0 / (1.0 + (delta / self.gamma_ring).square())
        T = self.physics.t_min + (self.physics.t_max - self.physics.t_min) * lorentz
        return T * self.atten.to(th.device)

    def weight_matrix(self, z: torch.Tensor) -> torch.Tensor:
        """Effective optical transfer matrix of shape ``(rows, cols)``."""
        if not self.signed:
            return self._bank_transmission(z)
        T_pos = self._bank_transmission(z[: self.bank_size])
        T_neg = self._bank_transmission(z[self.bank_size :])
        return T_pos - T_neg

    def forward_probes(self, z: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
        """Record separate positive- and negative-bank drop-port outputs for probe batch ``(K, cols)``.

        Returns ``(K * rows,)`` when unsigned or ``(K * 2 * rows,)`` when signed
        (e.g., ``16 * 32 * 2 = 1,024`` calibration readings on MRR-1024; SI Section S1.1).
        """
        x = probes.to(dtype=torch.float64, device=z.device)
        if not self.signed:
            return (x @ self._bank_transmission(z).T).reshape(-1)
        y_pos = x @ self._bank_transmission(z[: self.bank_size]).T
        y_neg = x @ self._bank_transmission(z[self.bank_size :]).T
        return torch.cat([y_pos, y_neg], dim=1).reshape(-1)

    def observation_std(self, y_clean: torch.Tensor) -> torch.Tensor:
        return torch.full_like(y_clean.detach().to(torch.float64), self.physics.sigma_obs)

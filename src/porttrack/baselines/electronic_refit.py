"""Label-free electronic readout refitting and within-window Brownian bridge delay models."""

from __future__ import annotations

from typing import Sequence

import torch


class ExponentialRidgeReadoutRefit:
    """Online label-free exponentially weighted affine ridge readout compensator.

    Leaves drifted physical states untouched and refits a digital affine readout
    head ``y_hat = X W + b`` each window from unlabeled calibration inputs
    (fixed probes, fixed task images, or refreshed task images) regressed onto
    stored offline reference outputs ``T_ref`` (Figure 2A,C and Equation S5).

    Minimizes over ``Theta = [W; b^T]``:
      ``sum_{s=0}^{w} (beta^{w - s} / K) ||[X_s, 1] Theta - T_s||_F^2 + lambda ||Theta - Theta_0||_F^2``
    where ``Theta_0 = [W_0; b_0^T]`` is the frozen offline readout head (regularizing
    toward ``Theta_0`` prevents collapse when probe dimensionality is smaller than
    feature dimension).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        ridge_alpha: float = 1.0,
        forgetting_factor: float = 0.85,
        init_weight: torch.Tensor | None = None,
        init_bias: torch.Tensor | None = None,
    ) -> None:
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.ridge_alpha = float(ridge_alpha)
        self.forgetting_factor = float(forgetting_factor)
        self.init_weight = (
            torch.zeros(self.in_dim, self.out_dim, dtype=torch.float64)
            if init_weight is None
            else init_weight.detach().to(torch.float64).clone()
        )
        self.init_bias = (
            torch.zeros(self.out_dim, dtype=torch.float64)
            if init_bias is None
            else init_bias.detach().to(torch.float64).clone()
        )
        self.reset()

    def reset(self) -> None:
        """Reset sufficient statistics to the frozen offline readout head."""
        self.weight = self.init_weight.clone()
        self.bias = self.init_bias.clone()
        self._xtx = torch.zeros(self.in_dim + 1, self.in_dim + 1, dtype=torch.float64)
        self._xty = torch.zeros(self.in_dim + 1, self.out_dim, dtype=torch.float64)

    def update(self, features: torch.Tensor, target_outputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Ingest one window of ``(K, in_dim)`` drifted outputs and ``(K, out_dim)`` reference targets."""
        X = features.detach().to(torch.float64)
        Y = target_outputs.detach().to(torch.float64)
        ones = torch.ones((X.shape[0], 1), dtype=torch.float64, device=X.device)
        Xa = torch.cat([X, ones], dim=1)

        beta = self.forgetting_factor
        k_inv = 1.0 / max(int(X.shape[0]), 1)
        self._xtx = beta * self._xtx.to(X.device) + k_inv * (Xa.T @ Xa)
        self._xty = beta * self._xty.to(X.device) + k_inv * (Xa.T @ Y)

        theta0 = torch.cat([self.init_weight.to(X.device), self.init_bias.to(X.device).unsqueeze(0)], dim=0)
        reg = torch.eye(self.in_dim + 1, dtype=torch.float64, device=X.device) * self.ridge_alpha

        lhs = self._xtx + reg
        rhs = self._xty + reg @ theta0
        theta = torch.linalg.solve(lhs, rhs)
        self.weight = theta[:-1]
        self.bias = theta[-1]
        return self.weight, self.bias

    def predict(self, features: torch.Tensor) -> torch.Tensor:
        """Apply the currently refitted affine readout head to feature batch ``(B, in_dim)``."""
        X = features.to(dtype=torch.float64, device=self.weight.device)
        return X @ self.weight + self.bias


def sample_brownian_bridge(
    drift_std: torch.Tensor,
    step_total: torch.Tensor,
    nodes: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.0),
    *,
    seed: int = 0,
) -> torch.Tensor:
    """Sample exact within-window Brownian bridge ``B(tau)`` conditioned on ``B(1) = step_total``.

    Enables latency-aware closed-loop evaluation where the circuit continues to
    drift during host compute time ``eta_lat in [0, 1)`` while preserving the
    exact total per-window drift variance ``drift_std^2`` (Methods 4.4 and Supporting Information S4).

    Returns a float64 tensor of shape ``(len(nodes), d)``.
    """
    node_list = [float(t) for t in nodes]
    if node_list[0] != 0.0 or node_list[-1] != 1.0:
        raise ValueError("nodes must start at 0.0 and end at 1.0")
    if any(b <= a for a, b in zip(node_list[:-1], node_list[1:])):
        raise ValueError("nodes must be strictly increasing")

    sd = drift_std.detach().to(torch.float64)
    S = step_total.detach().to(torch.float64)
    d = sd.numel()
    rng = torch.Generator(device="cpu").manual_seed(seed)

    interior = node_list[1:-1]
    xi = torch.randn(len(interior), d, dtype=torch.float64, generator=rng).to(sd.device)

    out = [torch.zeros_like(S)]
    t_prev = 0.0
    b_prev = torch.zeros_like(S)
    for j, t in enumerate(interior):
        mean = b_prev + ((t - t_prev) / (1.0 - t_prev)) * (S - b_prev)
        var = sd.square() * (t - t_prev) * (1.0 - t) / (1.0 - t_prev)
        b = mean + var.clamp_min(0.0).sqrt() * xi[j]
        out.append(b)
        t_prev, b_prev = t, b
    out.append(S.clone())
    return torch.stack(out, dim=0)

"""Kerr-nonlinear Photonic Integrated Network (PIN) primitives."""

from __future__ import annotations

from typing import Mapping, Sequence

import torch

from .base import AnalogCircuit
from .clements import build_clements_pairs, clements_unitary

# Representative smooth 6th-order polynomial Kerr phase response coeffs [c0..c6]
DEFAULT_POLY6_COEFFS: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, -0.08, 0.65, 0.0)


def kerr_poly6_activation(
    x: torch.Tensor,
    gain: torch.Tensor,
    poly_coeffs: Sequence[float] = DEFAULT_POLY6_COEFFS,
) -> torch.Tensor:
    """Apply compact-PIN Kerr nonlinear phase shift ``x * exp(i * g * phi_poly6(I_tilde))``.

    Divides per-sample optical intensities by their per-sample maximum prior to
    evaluating the 6th-order polynomial phase curve (a lightweight compact-PIN
    surrogate; the full classification PIN in the manuscript uses Yan et al.'s
    min--max intensity rescaling, while the 15-layer dynamic 3D motion-refinement
    PIN imports Yan et al.'s quadratic Kerr phase modulation
    ``x * exp(i * sigmoid(g) * |x|^2)`` without intensity rescaling).
    """
    intensity = x.real.square() + x.imag.square()
    # Normalize per-sample to keep polynomial argument bounded
    denom = intensity.amax(dim=-1, keepdim=True).clamp_min(1e-8)
    i_tilde = intensity / denom
    phi = torch.zeros_like(i_tilde)
    for coeff in poly_coeffs:
        phi = phi * i_tilde + float(coeff)
    phase = gain.to(torch.float64) * phi
    return x * torch.exp(1j * phase.to(torch.complex128))


class KerrPINLayer(AnalogCircuit):
    """Lightweight multi-layer compact-PIN reference model (alternating MZI + Kerr).

    Each layer combines an ``n_modes`` Clements MZI mesh (``n_modes * (n_modes - 1)``
    phases) followed by per-mode trainable Kerr nonlinear gains (``n_modes`` scalars)
    evaluated with :func:`kerr_poly6_activation`. Captures the MZI-vs-Kerr two-block
    parameter layout for fast CPU testing; the 15-layer, 11,088-parameter dynamic
    motion-refinement PIN in the manuscript directly invokes Yan et al.'s pretrained
    quadratic-Kerr model without intensity rescaling.
    """

    def __init__(
        self,
        n_modes: int = 4,
        n_layers: int = 3,
        *,
        poly_coeffs: Sequence[float] = DEFAULT_POLY6_COEFFS,
        sigma_obs: float = 0.01,
    ) -> None:
        self.n_modes = int(n_modes)
        self.n_layers = int(n_layers)
        self.pair_layers = build_clements_pairs(self.n_modes)
        self.n_mzi_per_layer = sum(len(layer) for layer in self.pair_layers)
        self.n_mzi_params_total = self.n_layers * 2 * self.n_mzi_per_layer
        self.n_kerr_params_total = self.n_layers * self.n_modes
        self.poly_coeffs = tuple(float(c) for c in poly_coeffs)
        self.sigma_obs = float(sigma_obs)

    @property
    def state_dim(self) -> int:
        return self.n_mzi_params_total + self.n_kerr_params_total

    @property
    def block_slices(self) -> Mapping[str, slice]:
        return {
            "mzi": slice(0, self.n_mzi_params_total),
            "kerr": slice(self.n_mzi_params_total, self.state_dim),
        }

    def forward_probes(self, z: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
        p64 = z.to(torch.float64)
        x = probes.to(dtype=torch.complex128, device=p64.device)
        mzi_chunk = 2 * self.n_mzi_per_layer
        for layer_idx in range(self.n_layers):
            mzi_slice = p64[layer_idx * mzi_chunk : (layer_idx + 1) * mzi_chunk]
            kerr_slice = p64[
                self.n_mzi_params_total + layer_idx * self.n_modes : self.n_mzi_params_total + (layer_idx + 1) * self.n_modes
            ]
            U = clements_unitary(mzi_slice, self.n_modes, self.pair_layers)
            x = x @ U.T
            x = kerr_poly6_activation(x, kerr_slice.unsqueeze(0), self.poly_coeffs)
        return (x.real.square() + x.imag.square()).reshape(-1)

    def observation_std(self, y_clean: torch.Tensor) -> torch.Tensor:
        return torch.full_like(y_clean.detach().to(torch.float64), self.sigma_obs)

"""Paper-faithful primitives for the Yan-2025 PIN chip forward.

This module is a clean-room port of the photonic primitives the paper's
source code (`pin_source_code/mnist_recognition/conv_nl.py`) relies on,
with two deliberate narrowings:

  1. `PolynomialMRRPhase` is locked to `mode="measured_piecewise"`
     (PREREGISTRATION §11 patch #6). The surrogate_poly and source_exact
     modes are NOT ported — they exist in the legacy twin because the
     pose-generation checkpoint uses a simpler `|x|^2·k` form, which is
     out of scope for the MNIST §2.5 experiments.
  2. The single-ring `MicroringResonator` / `MicroringChain` wrapper that
     the legacy twin used is NOT ported. It introduces a per-branch
     rescale basis that disagrees with the paper's cross-group
     `output1[:, b::4, :]` pooling. The paper-faithful forward applies
     `nl_layer` directly on `[B, groups, T]` slices, which matches
     `samplewise_rescale` over (groups·T) per-sample. See
     `pin_hybrid.PaperPINConvLayer` for the call-site.

ALGEBRA NOTES
-------------
`MZI2x2.transfer_matrix()` returns
    j·exp(j·θ/2) · [[e^{jφ}·sin(θ/2), e^{jφ}·cos(θ/2)],
                    [cos(θ/2),       -sin(θ/2)]].
This is algebraically identical to the paper's
    1/2 · [[c1·(c2-1), j·c1·(1+c2)], [j·(1+c2), 1-c2]]
with c1=e^{jφ}, c2=e^{jθ} (use c2-1=2j·e^{jθ/2}·sin(θ/2) and
1+c2=2·e^{jθ/2}·cos(θ/2) to verify). The shared `j·exp(j·θ/2)` prefactor
is a global phase that cancels in `|y|²` readouts.

`TriangularMZIMesh4x4` uses pair_order ((0,1),(1,2),(2,3),(0,1),(1,2),(0,1))
and left-multiplies: `U = M6 @ M5 @ M4 @ M3 @ M2 @ M1`. Matches paper's
`kernel1 = mat6 @ mat5 @ mat4 @ mat3 @ mat2 @ mat1`.

`samplewise_rescale(A, a, b)` pools min/max over `A.view(B, -1)`
per-sample. Matches paper's `rescale_matrix`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn as nn


def as_complex(x: torch.Tensor, dtype: torch.dtype = torch.complex128) -> torch.Tensor:
    if torch.is_complex(x):
        return x.to(dtype)
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    return torch.complex(x.to(real_dtype), torch.zeros_like(x, dtype=real_dtype)).to(dtype)


def complex_abs2(x: torch.Tensor) -> torch.Tensor:
    if torch.is_complex(x):
        return x.real.square() + x.imag.square()
    return x.square()


def _polyval(coeffs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Horner eval: coeffs=[c0,...,c6] gives c0·x^6 + c1·x^5 + ... + c6."""
    y = torch.zeros_like(x)
    for c in coeffs.to(dtype=x.dtype):
        y = y * x + c
    return y


def samplewise_rescale(intensity: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """Per-sample min-max rescale to [low, high]. Matches paper `rescale_matrix`.

    Pool basis is `intensity.view(B, -1)` → one (min, max) per batch item,
    broadcast to the original shape. This is what makes the paper's
    cross-group NL (`output1[:, b::4, :]` slice, shape [B, groups, T])
    rescale over (groups·T) scalars per sample.
    """
    if intensity.dim() < 2:
        raise ValueError(f"Expected at least 2-D intensity, got {tuple(intensity.shape)}")
    batch = intensity.shape[0]
    flat = intensity.reshape(batch, -1)
    minv = flat.amin(dim=1, keepdim=True)
    maxv = flat.amax(dim=1, keepdim=True)
    denom = maxv - minv
    stable = denom >= 1e-8
    denom_safe = torch.where(stable, denom, torch.ones_like(denom))
    minv_b = minv.view(batch, *([1] * (intensity.dim() - 1)))
    denom_b = denom_safe.view(batch, *([1] * (intensity.dim() - 1)))
    stable_b = stable.view(batch, *([1] * (intensity.dim() - 1)))
    normalized = (intensity - minv_b) / denom_b
    midpoint = torch.full_like(normalized, 0.5)
    normalized = torch.where(stable_b, normalized, midpoint)
    return normalized * float(high - low) + float(low)


def resolve_existing_path(path: str | Path | None) -> Optional[Path]:
    if path is None:
        return None
    p = Path(path)
    candidates = [p] if p.is_absolute() else [p, Path.cwd() / p, Path(__file__).resolve().parent / p]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    return None


def load_poly6_coefficients(path: str | Path | None) -> Optional[torch.Tensor]:
    """Load a length-7 polynomial coefficient vector [c0,...,c6] from a file.

    Supports .mat (paper's native format), .pt/.pth, .json, .npy.
    """
    resolved = resolve_existing_path(path)
    if resolved is None:
        if path is None or str(path).strip() == "":
            return None
        raise FileNotFoundError(f"MRR polynomial coefficient file not found: {path}")
    coeff_path = resolved

    if coeff_path.suffix.lower() in {".pt", ".pth"}:
        obj = torch.load(coeff_path, map_location="cpu")
        if isinstance(obj, dict):
            if "coefficients" in obj:
                return torch.as_tensor(obj["coefficients"], dtype=torch.float64).reshape(-1)
            if "poly6" in obj:
                return torch.as_tensor(obj["poly6"], dtype=torch.float64).reshape(-1)
        return torch.as_tensor(obj, dtype=torch.float64).reshape(-1)

    if coeff_path.suffix.lower() == ".json":
        with open(coeff_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            if "coefficients" in payload:
                return torch.as_tensor(payload["coefficients"], dtype=torch.float64).reshape(-1)
        if isinstance(payload, list):
            return torch.as_tensor(payload, dtype=torch.float64).reshape(-1)
        raise ValueError(f"Unsupported JSON format for polynomial coefficients: {coeff_path}")

    if coeff_path.suffix.lower() == ".npy":
        import numpy as np
        return torch.as_tensor(np.load(coeff_path), dtype=torch.float64).reshape(-1)

    if coeff_path.suffix.lower() == ".mat":
        try:
            import scipy.io as sio
        except Exception as exc:  # pragma: no cover
            raise ImportError("Loading .mat coefficients requires scipy.") from exc
        payload = sio.loadmat(str(coeff_path))
        if "coefficients" not in payload:
            raise KeyError(f"Expected key 'coefficients' in {coeff_path}")
        return torch.as_tensor(payload["coefficients"], dtype=torch.float64).reshape(-1)

    raise ValueError(f"Unsupported coefficient file format: {coeff_path}")


class MeasuredPiecewiseNL(nn.Module):
    """Exact port of paper `nl_layer` / `nl_relation` / `rescale_matrix` stack.

    Forward `(x, gain)`:
        rescaled = samplewise_rescale(|x|², low, high)      # per-sample pool
        phase    = piecewise(rescaled; c0..c6, clip_lo, clip_hi)
        y        = x * exp(j · phase · gain)

    `mask_low` → 0.0, `mask_high` → -1.51281 (paper constants).
    `gain` may be a scalar or a tensor broadcastable over the intensity.
    """

    # Paper's nl_layer constants.
    DEFAULT_RESCALE_LOW = 0.257
    DEFAULT_RESCALE_HIGH = 0.35
    DEFAULT_CLIP_LOW = 0.256703
    DEFAULT_CLIP_HIGH = 0.470658
    DEFAULT_PHASE_LOW = 0.0
    DEFAULT_PHASE_HIGH = -1.51281

    def __init__(
        self,
        *,
        coeff_path: str | Path | None = None,
        coeffs: Optional[Sequence[float]] = None,
        rescale_low: float = DEFAULT_RESCALE_LOW,
        rescale_high: float = DEFAULT_RESCALE_HIGH,
        clip_low: float = DEFAULT_CLIP_LOW,
        clip_high: float = DEFAULT_CLIP_HIGH,
        phase_low: float = DEFAULT_PHASE_LOW,
        phase_high: float = DEFAULT_PHASE_HIGH,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        coeff_t = load_poly6_coefficients(coeff_path)
        if coeff_t is None:
            if coeffs is None:
                raise ValueError(
                    "MeasuredPiecewiseNL needs either `coeff_path` (.mat/.pt/.json/.npy) "
                    "or an explicit `coeffs` sequence of length 7."
                )
            coeff_t = torch.as_tensor(list(coeffs), dtype=dtype)
        coeff_t = coeff_t.reshape(-1).to(dtype)
        if coeff_t.numel() != 7:
            raise ValueError(f"Expected 7 polynomial coefficients, got {coeff_t.numel()}")
        # `persistent=False`: the polynomial coefficients are a hardware
        # constant loaded from `coefficient.mat`, not part of any trained
        # checkpoint. Excluding from state_dict keeps paper-checkpoint
        # load strict-clean.
        self.register_buffer("coeffs", coeff_t, persistent=False)

        self.rescale_low = float(rescale_low)
        self.rescale_high = float(rescale_high)
        self.clip_low = float(clip_low)
        self.clip_high = float(clip_high)
        self.phase_low = float(phase_low)
        self.phase_high = float(phase_high)
        self.dtype = dtype

    def phase(
        self,
        intensity: torch.Tensor,
        detune: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        """Piecewise NL phase.

        `detune` implements an MRR resonance shift expressed in *rescaled
        intensity units*: the post-rescale argument is `inten − detune`
        before the piecewise map. This is how the Yan-2025 NL response
        would move under a ring detuning — both clip boundaries and the
        polynomial region shift together. Default 0.0 reproduces the
        paper-faithful forward bit-for-bit. Gradient flows through
        `detune` via the polyval branch, which is what the Bayesian
        calibrator needs to identify the MRR drift coordinate.
        """
        inten = samplewise_rescale(intensity.to(self.dtype), self.rescale_low, self.rescale_high)
        if not torch.is_tensor(detune):
            detune_t = torch.tensor(float(detune), device=inten.device, dtype=inten.dtype)
        else:
            detune_t = detune.to(device=inten.device, dtype=inten.dtype)
        inten_shift = inten - detune_t
        out = torch.empty_like(inten_shift)
        mask_low = inten_shift < self.clip_low
        mask_high = inten_shift > self.clip_high
        mask_mid = ~(mask_low | mask_high)
        out[mask_low] = self.phase_low
        out[mask_high] = self.phase_high
        if mask_mid.any():
            out[mask_mid] = _polyval(self.coeffs, inten_shift[mask_mid])
        return out

    def forward(
        self,
        x: torch.Tensor,
        gain: torch.Tensor | float,
        *,
        detune: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x if torch.is_complex(x) else as_complex(x)
        intensity = complex_abs2(x_c)
        phase = self.phase(intensity, detune=detune)
        if not torch.is_tensor(gain):
            gain_t = torch.tensor(float(gain), device=phase.device, dtype=phase.dtype)
        else:
            gain_t = gain.to(device=phase.device, dtype=phase.dtype)
        phase_scaled = phase * gain_t
        y = x_c * torch.exp(1j * phase_scaled.to(x_c.dtype))
        return y, phase_scaled


class MZI2x2(nn.Module):
    """Paper-convention 2x2 MZI block.

    Parameters:
        theta : rad  — internal phase (`kernel1_2` in paper).
        phi   : rad  — external phase (`kernel1_1` in paper).
    """

    def __init__(self, theta_init: float = 0.0, phi_init: float = 0.0, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        self.theta = nn.Parameter(torch.tensor(float(theta_init), dtype=dtype))
        self.phi = nn.Parameter(torch.tensor(float(phi_init), dtype=dtype))

    def transfer_matrix(self, complex_dtype: torch.dtype = torch.complex128) -> torch.Tensor:
        theta = self.theta
        phi = self.phi
        c = torch.cos(theta * 0.5).to(complex_dtype)
        s = torch.sin(theta * 0.5).to(complex_dtype)
        pref = 1j * torch.exp(1j * (theta * 0.5).to(complex_dtype))
        ephi = torch.exp(1j * phi.to(complex_dtype))
        row0 = torch.stack([ephi * s, ephi * c])
        row1 = torch.stack([c, -s])
        return pref * torch.stack([row0, row1], dim=0)


class TriangularMZIMesh4x4(nn.Module):
    """4x4 triangular MZI mesh with paper's pair order.

    Pair order: ((0,1),(1,2),(2,3),(0,1),(1,2),(0,1)).
    Left-multiply composition: U = M6 @ M5 @ M4 @ M3 @ M2 @ M1.

    `forward(x)` expects `x` of shape `[B, 4, T]` and returns `[B, 4, T]`.
    """

    pair_order: tuple[tuple[int, int], ...] = (
        (0, 1),
        (1, 2),
        (2, 3),
        (0, 1),
        (1, 2),
        (0, 1),
    )

    def __init__(self, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        self.mzis = nn.ModuleList([MZI2x2(dtype=dtype) for _ in range(6)])
        self._real_dtype = dtype
        self._complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64

    @staticmethod
    def _embed(two_by_two: torch.Tensor, pair: tuple[int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        mat = torch.eye(4, dtype=dtype, device=device)
        i, j = pair
        mat[i, i] = two_by_two[0, 0]
        mat[i, j] = two_by_two[0, 1]
        mat[j, i] = two_by_two[1, 0]
        mat[j, j] = two_by_two[1, 1]
        return mat

    def matrix(self) -> torch.Tensor:
        device = self.mzis[0].theta.device
        u = torch.eye(4, dtype=self._complex_dtype, device=device)
        for mzi, pair in zip(self.mzis, self.pair_order):
            m = mzi.transfer_matrix(complex_dtype=self._complex_dtype)
            u = self._embed(m, pair, device, self._complex_dtype) @ u
        return u

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_c = x if torch.is_complex(x) else as_complex(x, dtype=self._complex_dtype)
        if x_c.dim() != 3 or x_c.shape[1] != 4:
            raise ValueError(f"Expected [B, 4, T], got {tuple(x_c.shape)}")
        u = self.matrix()
        return torch.einsum("oi,bit->bot", u, x_c)


__all__ = [
    "MeasuredPiecewiseNL",
    "MZI2x2",
    "TriangularMZIMesh4x4",
    "as_complex",
    "complex_abs2",
    "load_poly6_coefficients",
    "samplewise_rescale",
]

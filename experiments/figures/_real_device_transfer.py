#!/usr/bin/env python3
"""Real device-transfer functions + canonical drift parameters for the paper
figures (Fig 1 + Extended Data Fig 1).

Every transfer curve and every perturbation magnitude in the figure illustrations
is taken from the project's ACTUAL device models and the manuscript's parameters,
rather than hand-tuned analytic forms:

  * MRR add-drop ring  — `MRRPhysicsConfig` (Q=9000 → γ=λ_c/Q=0.172 nm half-width,
                          detuning_scale=3.0 nm, t_min/t_max), lineshape
                          T = t_min+(t_max−t_min)/(1+(Δ/γ)²), Δ=λ−(λ_c+3·tanh θ)
                          (src/calibrator/mrr_bank.py:217-239).
  * MZI mesh element   — Clements/Reck port-0 |U₀₀|² = cos²(θ/2)
                          (src/calibrator/clements.py:103-118).
  * PIN Yan-2025 NL    — measured piecewise φ(I) from data/pin/coefficient.mat
                          (src/calibrator/_pin_primitives.py MeasuredPiecewiseNL).

Drift / fabrication magnitudes:
  * Deployment drift step std (theta_step_std_rad, Brownian, per window):
        MRR 0.03, Clements/Reck 0.02, PIN 0.03.
  * Fabrication σ_λ = 1.74 nm  (FAB-prior width ≈0.58 = 1.74/3.0 in resonance-
        drive coords; sn-article.tex:454).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pnn_bayes.calibrator.mrr_bank import MRRPhysicsConfig
from pnn_bayes.calibrator._pin_primitives import MeasuredPiecewiseNL, _polyval

_REPO = Path(__file__).resolve().parents[2]
_MRR = MRRPhysicsConfig()

# ---------------------------------------------------------------------------
# MRR add-drop ring — real Lorentzian (mrr_bank.py constants)
# ---------------------------------------------------------------------------
MRR_LAMBDA_C = float(_MRR.center_wavelength_nm)                       # 1550.0 nm
MRR_Q = float(_MRR.q_factor)                                          # 9000
MRR_GAMMA = (MRR_LAMBDA_C / MRR_Q) * float(_MRR.linewidth_scale)      # 0.1722 nm half-width
MRR_DET_SCALE = float(_MRR.detuning_scale_nm)                         # 3.0 nm heater range
MRR_TMIN, MRR_TMAX = float(_MRR.t_min), float(_MRR.t_max)             # 0.02, 0.98


def mrr_resonance_nm(theta: float) -> float:
    """Resonance wavelength at drive coordinate θ: λ_c + det_scale·tanh(θ)."""
    return MRR_LAMBDA_C + MRR_DET_SCALE * float(np.tanh(theta))


def mrr_transmission(lam_nm: np.ndarray, theta: float = 0.0) -> np.ndarray:
    """Real add-drop drop-port transmission T(λ) at drive θ (in [t_min,t_max])."""
    delta = np.asarray(lam_nm) - mrr_resonance_nm(theta)
    lorentz = 1.0 / (1.0 + (delta / MRR_GAMMA) ** 2)
    return MRR_TMIN + (MRR_TMAX - MRR_TMIN) * lorentz


# ---------------------------------------------------------------------------
# MZI mesh element — real port-0 intensity cos²(θ/2)
# ---------------------------------------------------------------------------
def mzi_port0(theta: np.ndarray) -> np.ndarray:
    """Clements/Reck MZI port-0 intensity |U₀₀|² = cos²(θ/2)."""
    return np.cos(0.5 * np.asarray(theta)) ** 2


# ---------------------------------------------------------------------------
# PIN Yan-2025 nonlinear primitive — real measured piecewise φ(I)
# ---------------------------------------------------------------------------
_NL = MeasuredPiecewiseNL(coeff_path=str(_REPO / "data" / "pin" / "coefficient.mat"))
PIN_NL_LOW = float(_NL.clip_low)      # active intensity domain (rescaled units)
PIN_NL_HIGH = float(_NL.clip_high)


def pin_nl_phase(inten: np.ndarray, detune: float = 0.0) -> np.ndarray:
    """Real Yan-2025 piecewise nonlinear phase φ(I) (rad) at MRR detune.

    Evaluates the measured 6th-order polynomial over its active domain
    [clip_low, clip_high]; below/above it clamps to phase_low/phase_high. A
    positive `detune` shifts the input (inten−detune), i.e. the MRR resonance
    drift moving the NL operating point — exactly as MeasuredPiecewiseNL.phase."""
    x = torch.as_tensor(np.asarray(inten, dtype=float), dtype=torch.float64) - float(detune)
    out = torch.full_like(x, float(_NL.phase_low))
    out[x > _NL.clip_high] = float(_NL.phase_high)
    mid = (x >= _NL.clip_low) & (x <= _NL.clip_high)
    if bool(mid.any()):
        out[mid] = _polyval(_NL.coeffs, x[mid])
    return out.cpu().numpy()


# ---------------------------------------------------------------------------
# Canonical drift / fabrication parameters (configs + manuscript)
# ---------------------------------------------------------------------------
SIGMA_DRIFT = {"mrr": 0.03, "clem": 0.02, "reck": 0.02, "pin": 0.03}
"""Per-window Brownian drift step std (theta_step_std_rad) per architecture."""

FAB_SIGMA_LAMBDA_NM = 1.74   # fabrication detuning spread σ_Δλ (sn-article.tex:454)
FAB_WIDTH_DRIVE = 0.58       # = σ_Δλ / detuning_scale_nm = 1.74/3.0 (resonance-drive)


def drift_shift(sigma: float, window: int) -> float:
    """RMS cumulative Brownian drift after `window` steps: σ·√window."""
    return float(sigma) * float(np.sqrt(float(window)))


def drift_sigma_vector(sigma, n_params: int):
    """Per-parameter drift std for the full-model Brownian walk.

    `sigma` is either a scalar (uniform — MRR resonance-drive coords σ=0.03,
    PCNN σ=0.03) or the tuple ('mesh', θ_std, φ_std) for the ANISOTROPIC
    Clements/Reck meshes. Those pack their parameter vector as [θ(n/2), φ(n/2)]
    (clements.py:36-38) and the experiments drift the θ-block at theta_step_std
    and the φ-block at the larger phi_step_std (run.py:893-894): θ=0.02, φ=0.10.
    Returns a torch tensor of shape (n_params,)."""
    import torch
    if isinstance(sigma, (tuple, list)) and len(sigma) == 3 and sigma[0] == "mesh":
        _, theta_std, phi_std = sigma
        vec = torch.full((n_params,), float(phi_std))
        vec[: n_params // 2] = float(theta_std)   # θ block (first half)
        return vec
    return torch.full((n_params,), float(sigma))


# Anisotropic mesh drift spec (Clements/Reck): θ-block 0.02, φ-block 0.10.
SIGMA_MESH = ("mesh", 0.02, 0.10)

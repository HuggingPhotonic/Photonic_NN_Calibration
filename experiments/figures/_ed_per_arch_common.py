#!/usr/bin/env python3
"""Shared style + axis helpers for the Extended Data per-architecture
deployment-gap panels (ed_per_arch_a/b/c/d).

As of 2026-06-15 these panels are REAL-DATA, not schematics:
  (i)   probe response   — real model.optical_forward / layer-A bank response,
  (ii)  task performance — real MNIST confusion matrices / reconstructions,
  (iii) device-transfer  — real device physics from `_real_device_transfer`
        (MRR Q=9000 Lorentzian, MZI cos²(θ/2), measured Yan-2025 NL φ(I)),
        drifted by the canonical per-architecture σ.
The synthetic generators below (`probe_reference`, `confusion_matrix`,
`synthetic_digit`, `lorentzian_peak`, `mzi_port0`, `mrr_phase`,
`monotone_drift`) are the legacy illustrative helpers; they are retained for
reference but the shipping panels no longer call them — see
`_real_device_transfer` and the `_gen_ed_*` data generators instead.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent.parent / "figures" / "regenerated"


# --------------------------------------------------------------------------
# Colour helpers
# --------------------------------------------------------------------------
def lighten(hex_color: str, frac: float) -> str:
    """Blend a hex colour toward white by `frac` in [0,1]."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r = int(r + (255 - r) * frac)
    g = int(g + (255 - g) * frac)
    b = int(b + (255 - b) * frac)
    return f"#{r:02x}{g:02x}{b:02x}"


def window_ramp(base_hex: str, n: int):
    """`n` colours from a light tint of `base` -> `base` (deployment windows)."""
    return [lighten(base_hex, float(f)) for f in np.linspace(0.55, 0.0, n)]


# --------------------------------------------------------------------------
# (i) Probe response — clean descending reference + drift-corrupted windows
# --------------------------------------------------------------------------
def probe_reference(n: int = 120) -> np.ndarray:
    """Clean monotone-descending probe-response reference (sorted spectrum)."""
    x = np.linspace(0.0, 1.0, n)
    return 0.04 + 0.96 * np.exp(-4.5 * x) * (1.0 + 0.05 * np.cos(9.0 * x))


def probe_drifted(base: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Reference + increasing jagged noise (drift corrupts the response)."""
    n = base.size
    noise = rng.standard_normal(n) * severity * (0.22 + 0.78 * base)
    spikes = (rng.random(n) < 0.06) * rng.random(n) * severity * 1.1
    return np.clip(base + noise + spikes, 0.0, 1.25)


# --------------------------------------------------------------------------
# (ii) Confusion matrix — clean diagonal -> scattered under drift
# --------------------------------------------------------------------------
def confusion_matrix(k: int, drift: float, rng: np.random.Generator) -> np.ndarray:
    """Row-normalised k x k confusion matrix; `drift` in [0,1] scatters mass
    off the diagonal (0 = perfect identity, 1 = heavily confused)."""
    M = (1.0 - drift) * np.eye(k) + drift * rng.random((k, k)) ** 2
    M += 0.02
    return M / M.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------
# (iii) Device-transfer physical forms
# --------------------------------------------------------------------------
def lorentzian_peak(lam: np.ndarray, lam0: float, gamma: float) -> np.ndarray:
    """Add-drop through-port transmission peak in [0,1]."""
    return 1.0 / (1.0 + ((lam - lam0) / gamma) ** 2)


def mzi_port0(dtheta: np.ndarray, theta_nom: float, offset: float) -> np.ndarray:
    """Single mesh-MZI port-0 intensity |U_00|^2 = sin^2(theta/2)."""
    return np.sin(0.5 * (theta_nom + offset + dtheta)) ** 2


def mrr_phase(intensity: np.ndarray, detune: float) -> np.ndarray:
    """Single-ring nonlinear self-phase phi(I) (small-signal linearisation)."""
    g0, beta = 0.102, 0.30
    return (g0 * (1.0 + detune)) * intensity * (1.0 + beta * intensity)


def monotone_drift(windows, scale: float, seed: int = 20):
    """Deterministic, near-monotone per-window drift offsets (cumulative walk)."""
    rng = np.random.default_rng(seed)
    steps = np.abs(rng.normal(0.0, 1.0, size=max(windows) + 1))
    cum = np.cumsum(steps)
    cum = cum / cum[-1]
    return [scale * float(cum[w]) for w in windows]


# --------------------------------------------------------------------------
# (iv) Reconstruction image — clean synthetic "digit" -> blurred + noisy
# --------------------------------------------------------------------------
def _digit_points(kind: str, n: int = 44):
    """Stroke sample points for a few schematic digit shapes."""
    if kind == "7":
        bar = [(6.0, c) for c in np.linspace(5, 22, n // 2)]
        diag = [(6 + t * 17, 22 - t * 9) for t in np.linspace(0, 1, n - n // 2)]
        return bar + diag
    if kind == "0":
        th = np.linspace(0, 2 * np.pi, n)
        return [(14 + 9 * np.sin(a), 14 + 6.5 * np.cos(a)) for a in th]
    if kind == "2":
        q = n // 4
        top = [(7.0, c) for c in np.linspace(7, 20, q)]
        right = [(7 + t * 7, 20.0) for t in np.linspace(0, 1, q)]
        diag = [(14 + t * 9, 20 - t * 12) for t in np.linspace(0, 1, q)]
        bot = [(23.0, c) for c in np.linspace(8, 21, n - 3 * q)]
        return top + right + diag + bot
    return [(14.0, 14.0)]


def synthetic_digit(kind: str, severity: float, rng: np.random.Generator,
                    grid: int = 28) -> np.ndarray:
    """Schematic reconstruction image: a smooth stroke 'digit' that blurs and
    gains noise with `severity` (0 = clean GT). No external assets / real data."""
    pts = _digit_points(kind)
    yy, xx = np.mgrid[0:grid, 0:grid]
    sigma = 1.3 + severity * 2.6          # strokes widen (blur) with drift
    img = np.zeros((grid, grid), dtype=float)
    for r, c in pts:
        img += np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * sigma ** 2))
    img /= img.max() + 1e-9
    if severity > 0:
        img = img + rng.normal(0.0, severity * 0.35, img.shape)
    return np.clip(img, 0.0, 1.0)


# --------------------------------------------------------------------------
# Axis styling
# --------------------------------------------------------------------------
def minimal_line_axes(ax):
    """Light spines, no top/right, thin ticks — for the small probe panels."""
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=9, length=2.5)


def transfer_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, fontweight="bold", pad=5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="0.88", lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def save_panel(fig, stem: str):
    """Write editable-text SVG + PDF + PNG to the manuscript figures dir."""
    out = OUT_DIR / stem
    out.parent.mkdir(parents=True, exist_ok=True)
    # pad_inches=0.2: the default 0.1in pad under-covers trailing mathtext
    # glyphs (")" of "Δθ (rad)" clipped at the page edge in ed_per_arch_c).
    for ext in (".svg", ".pdf", ".png"):
        fig.savefig(str(out) + ext, bbox_inches="tight", pad_inches=0.2,
                    **({"dpi": 300} if ext == ".png" else {}))
    print(f"saved {out}.svg/.pdf/.png")

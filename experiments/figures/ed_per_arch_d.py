#!/usr/bin/env python3
"""Extended Data Fig.1d — PIN primitive responses under deployment drift.

The 2x2 grid shows the two representative hybrid-PIN primitives — the Yan-2025
measured nonlinear ring phase φ(I) and a mesh-MZI port-0 transfer — at the
zero-drift reference (GT) and four deployment windows, using the project's REAL
device physics and the manuscript's canonical drift parameter:

  * MRR primitive : real measured piecewise nonlinearity φ(I) loaded from
                    data/pin/coefficient.mat (src/calibrator/_pin_primitives.py
                    MeasuredPiecewiseNL); drift = MRR detune shifting the
                    operating point (inten − detune).
  * MZI primitive : real Clements/Reck port-0 |U₀₀|² = cos²(θ/2)
                    (src/calibrator/clements.py); drift = splitting-angle offset.

Per-window drift uses the canonical PCNN/PIN step std σ=0.03 rad/window
(theta_step_std), accumulated as the RMS Brownian magnitude σ·√w. The GT curves
and the curve definitions are the real device physics — no hand-tuned analytic
forms. Editable-text SVG/PDF/PNG; the original grey footnote micro-text dropped.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paper_style import apply_paper_style, PALETTE  # noqa: E402
import _real_device_transfer as rdt  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

REPO = HERE.parent.parent
OUT = REPO / "figures" / "regenerated" / "ed_per_arch_d"

WINDOWS = [3, 6, 9, 12]              # deployment windows (consistent with panel b PIN)
SIGMA = rdt.SIGMA_DRIFT["pin"]      # canonical PCNN/PIN drift step 0.03 rad/window
THETA_NOM = 2.40                     # representative mesh-MZI nominal internal phase (rad)

GT_COLOR = PALETTE["neutral_dark"]
WIN_COLORS = ["#F0C24B", PALETTE["orange"], PALETTE["vermilion"], "#8C3B00"]
WIN_STYLES = ["--", ":", "-.", "-"]
WIN_LW = [2.0, 2.0, 2.0, 2.4]


def _style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, fontweight="bold", pad=6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="0.88", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0.0, color="0.6", lw=0.8, ls=(0, (4, 4)), zorder=1)


def main() -> None:
    apply_paper_style(font_size=14)
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.4))
    (ax_mp, ax_md), (ax_zp, ax_zd) = axes

    # --- MRR ring: real measured nonlinear phase φ(I) + delta to GT ---
    I = np.linspace(rdt.PIN_NL_LOW, rdt.PIN_NL_HIGH, 400)
    gt_phase = rdt.pin_nl_phase(I, 0.0)
    ax_mp.plot(I, gt_phase, color=GT_COLOR, lw=2.4, label="GT", zorder=5)
    for w, c, ls, lw in zip(WINDOWS, WIN_COLORS, WIN_STYLES, WIN_LW):
        ph = rdt.pin_nl_phase(I, rdt.drift_shift(SIGMA, w))
        ax_mp.plot(I, ph, color=c, ls=ls, lw=lw, label=f"W{w}", zorder=3)
        ax_md.plot(I, ph - gt_phase, color=c, ls=ls, lw=lw, zorder=3)
    ax_md.plot(I, np.zeros_like(I), color=GT_COLOR, lw=2.4, zorder=5)
    _style_axes(ax_mp, "PIN MRR Ring | NL phase φ(I)", "Optical intensity (norm.)", "Phase shift (rad)")
    _style_axes(ax_md, "PIN MRR Ring | Phase Delta to GT", "Optical intensity (norm.)", "Delta to GT")

    # --- Mesh MZI: real port-0 cos²(θ/2) transfer + delta to GT ---
    dth = np.linspace(-3.0, 3.0, 400)
    gt_t = rdt.mzi_port0(THETA_NOM + dth)
    ax_zp.plot(dth, gt_t, color=GT_COLOR, lw=2.4, label="GT", zorder=5)
    for w, c, ls, lw in zip(WINDOWS, WIN_COLORS, WIN_STYLES, WIN_LW):
        t = rdt.mzi_port0(THETA_NOM + dth + rdt.drift_shift(SIGMA, w))
        ax_zp.plot(dth, t, color=c, ls=ls, lw=lw, zorder=3)
        ax_zd.plot(dth, t - gt_t, color=c, ls=ls, lw=lw, zorder=3)
    ax_zd.plot(dth, np.zeros_like(dth), color=GT_COLOR, lw=2.4, zorder=5)
    _style_axes(ax_zp, "PIN Mesh MZI | Transmission", "Local heater offset Δθ (rad)", "Port-0 intensity")
    _style_axes(ax_zd, "PIN Mesh MZI | Transmission Delta to GT", "Local heater offset Δθ (rad)", "Delta to GT")

    handles, labels = ax_mp.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=5, frameon=False, handlelength=2.4, columnspacing=1.8, fontsize=13)
    fig.suptitle("PIN Primitive Responses", fontweight="bold", fontsize=18, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=2.4, h_pad=2.6)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".svg", ".pdf", ".png"):
        fig.savefig(str(OUT) + ext, bbox_inches="tight",
                    **({"dpi": 300} if ext == ".png" else {}))
    plt.close(fig)
    print(f"saved {OUT}.svg/.pdf/.png")


if __name__ == "__main__":
    main()

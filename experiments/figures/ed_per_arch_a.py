#!/usr/bin/env python3
"""Extended Data Fig.1a — MRR-bank classifier deployment-gap (REAL data).

Shows the signature of uncalibrated drift across deployment windows on
  (top)    the system probe response   — real device probe spectrum (smooth
           at GT -> jagged under drift),
  (middle) task performance            — real 10-way MNIST confusion matrix
           (clean diagonal at GT -> scattered under drift),
  (bottom) the device-transfer function — ring transmission peak drifting.
Probe + confusion come from the real MRR classifier (outputs/mrr_pilot_pure)
under the project's Brownian device drift (see _gen_ed_confusion_probe.py);
the transfer curves use the real Lorentzian form. Green MRR colourway.
Editable-text SVG/PDF/PNG, fonts ~70-80% of body, no grey micro-caption text.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paper_style import apply_paper_style, PALETTE  # noqa: E402
from _ed_per_arch_common import (  # noqa: E402
    window_ramp, minimal_line_axes, transfer_axes, save_panel,
)
import _real_device_transfer as rdt  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

BASE = PALETTE["green"]                      # MRR bank colourway
DARK = PALETTE["neutral_dark"]
WINDOWS = [2, 4, 7, 10]                       # canonical σ=0.03 deployment windows
WIN_COLORS = window_ramp(BASE, len(WINDOWS))
COL_TITLES = ["GT"] + [f"W{w}" for w in WINDOWS]

# Real data: signed-hybrid MRR classifier (oracle≈0.94) probe response + 10-way
# confusion under the project's canonical Brownian drift (σ=0.03). Each array is
# [oracle, w2, w4, w7, w10]. See _gen_ed_confusion_probe.py.
PROBE = np.load(HERE / "_ed_probe.npz")["mrr_probe"]    # (5,120)
CONF = np.load(HERE / "_ed_confusion.npz")["mrr_cm"]    # (5,10,10) row-normalised


def main() -> None:
    apply_paper_style(font_size=13)
    fig = plt.figure(figsize=(11.5, 9.6))

    gs_probe = fig.add_gridspec(1, 5, left=.07, right=.95, top=.855, bottom=.655, wspace=.40)
    gs_conf = fig.add_gridspec(1, 5, left=.07, right=.915, top=.585, bottom=.405, wspace=.18)
    gs_xfer = fig.add_gridspec(1, 2, left=.10, right=.93, top=.235, bottom=.065, wspace=.30)

    # ---- Section 1: real probe-response spectrum ----
    px = np.arange(PROBE.shape[1])
    for col, title in enumerate(COL_TITLES):
        ax = fig.add_subplot(gs_probe[0, col])
        if col == 0:
            ax.plot(px, PROBE[0], color=DARK, lw=1.6)
            ax.set_ylabel("System probe response", fontsize=11)
        else:
            ax.plot(px, PROBE[0], color=DARK, lw=0.8, ls="--", alpha=0.5)
            ax.plot(px, PROBE[col], color=WIN_COLORS[col - 1], lw=1.1)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, 1.12)
        ax.set_xticks([])
        minimal_line_axes(ax)

    # ---- Section 2: real 10-way confusion matrices ----
    im = None
    for col, title in enumerate(COL_TITLES):
        ax = fig.add_subplot(gs_conf[0, col])
        im = ax.imshow(CONF[col], cmap="Greens", vmin=0, vmax=1, aspect="equal")
        ax.set_title(title, fontsize=12)
        ax.set_xticks([0, 3, 6, 9]); ax.set_yticks([0, 3, 6, 9])
        ax.tick_params(labelsize=8, length=2)
        ax.set_xlabel("Pred", fontsize=10)
        if col == 0:
            ax.set_ylabel("True", fontsize=11)
    cax = fig.add_axes([0.925, 0.405, 0.012, 0.18])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Row share", fontsize=10)
    cb.ax.tick_params(labelsize=8)

    # ---- Section 3: device-transfer function (REAL add-drop Lorentzian) ----
    # Real MRR physics from MRRPhysicsConfig (Q=9000 → γ=0.172 nm, det_scale=3.0
    # nm, t_min/t_max); the resonance drifts under the canonical σ=0.03 drive-
    # coordinate random walk: λ_res = λ_c + 3·tanh(σ·√w).
    lam = np.linspace(rdt.MRR_LAMBDA_C - 0.7, rdt.MRR_LAMBDA_C + 0.7, 600)
    xrel = lam - rdt.MRR_LAMBDA_C
    gt = rdt.mrr_transmission(lam, 0.0)
    ax_t = fig.add_subplot(gs_xfer[0, 0])
    ax_d = fig.add_subplot(gs_xfer[0, 1])
    ax_t.plot(xrel, gt, color=DARK, lw=2.2, zorder=5)
    for c, w in zip(WIN_COLORS, WINDOWS):
        tw = rdt.mrr_transmission(lam, rdt.drift_shift(rdt.SIGMA_DRIFT["mrr"], w))
        ax_t.plot(xrel, tw, color=c, lw=1.7)
        ax_d.plot(xrel, tw - gt, color=c, lw=1.7)
    ax_d.axhline(0, color=DARK, lw=1.4, zorder=5)
    transfer_axes(ax_t, "MRR Bank Ring | Transmission", "wavelength offset (nm)", "Transmission")
    transfer_axes(ax_d, "MRR Bank Ring | Delta to GT", "wavelength offset (nm)", "Delta to GT")

    # ---- Section titles + transfer legend ----
    fig.text(0.5, 0.945, "MRR Bank — Uncalibrated deployment drift across windows",
             ha="center", va="top", fontweight="bold", fontsize=16)
    fig.text(0.5, 0.355, "MRR Bank Device-Transfer Function",
             ha="center", va="top", fontweight="bold", fontsize=15)
    handles = [Line2D([0], [0], color=DARK, lw=2.2, label="GT")]
    handles += [Line2D([0], [0], color=c, lw=1.8, label=f"W{w}")
                for c, w in zip(WIN_COLORS, WINDOWS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.310),
               ncol=5, frameon=False, fontsize=12, handlelength=2.2, columnspacing=1.8)

    save_panel(fig, "ed_per_arch_a")
    plt.close(fig)


if __name__ == "__main__":
    main()

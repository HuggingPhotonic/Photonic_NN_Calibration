#!/usr/bin/env python3
"""Extended Data Fig.1b — hybrid-PIN classifier deployment-gap (REAL data).

  (top)    system probe response   — real device probe spectrum (smooth at GT
           -> jagged under drift),
  (middle) task performance        — real MNIST confusion matrix (clean diagonal
           at GT -> eroded under drift),
  (bottom) hybrid-PIN device-transfer — MRR-ring phase phi(I) + mesh-MZI port-0,
           drifting across windows (real physical forms).
Probe + confusion come from the PRODUCTION four-class PIN of Fig. 4g,h
(PaperPINMNIST4, MNIST digits 0/2/4/6) under its production transient AR(1)
drift — see _gen_ed_pin4_confusion_probe.py. Four-class chance is 0.25, so the
matrices erode toward one dominant predicted class rather than collapsing to it.
Orange PIN colourway. Editable-text SVG/PDF/PNG, fonts ~70-80% of body.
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

BASE = PALETTE["orange"]                      # PIN colourway
DARK = PALETTE["neutral_dark"]
THETA_NOM = 2.40

# Real data: production four-class PIN (oracle 0.901) probe response + 4-way
# confusion under the production transient AR(1) drift, production seed 4242.
# Each array is [oracle, w2, w5, w9, w14]. See _gen_ed_pin4_confusion_probe.py.
_PIN4 = np.load(HERE / "_ed_pin4.npz")
PROBE = _PIN4["pin4_probe"]                   # (5,64), normalised, GT-sorted
CONF = _PIN4["pin4_cm"]                       # (5,4,4) row-normalised
CLASSES = _PIN4["pin4_classes"]               # MNIST digits behind labels 0..3
WINDOWS = _PIN4["pin4_windows"].tolist()      # [2, 5, 9, 14]
# Per-window cumulative AR(1) widths of the two blocks (rad / norm. intensity).
SIG_MZI = _PIN4["pin4_sigma_mzi"]             # (5,)
SIG_MRR = _PIN4["pin4_sigma_mrr"]             # (5,)

WIN_COLORS = window_ramp(BASE, len(WINDOWS))
COL_TITLES = ["GT"] + [f"W{w}" for w in WINDOWS]


def main() -> None:
    apply_paper_style(font_size=13)
    fig = plt.figure(figsize=(11.5, 11.6))

    gs_probe = fig.add_gridspec(1, 5, left=.07, right=.95, top=.925, bottom=.835, wspace=.40)
    gs_conf = fig.add_gridspec(1, 5, left=.07, right=.915, top=.775, bottom=.625, wspace=.18)
    gs_xfer = fig.add_gridspec(2, 2, left=.12, right=.92, top=.46, bottom=.055,
                               hspace=.55, wspace=.30)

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

    # ---- Section 2: real confusion matrices ----
    im = None
    for col, title in enumerate(COL_TITLES):
        ax = fig.add_subplot(gs_conf[0, col])
        im = ax.imshow(CONF[col], cmap="Oranges", vmin=0, vmax=1, aspect="equal")
        ax.set_title(title, fontsize=12)
        ticks = list(range(len(CLASSES)))
        ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax.set_xticklabels(CLASSES); ax.set_yticklabels(CLASSES)
        ax.tick_params(labelsize=8, length=2)
        ax.set_xlabel("Pred", fontsize=10)
        if col == 0:
            ax.set_ylabel("True", fontsize=11)
    cax = fig.add_axes([0.925, 0.625, 0.012, 0.15])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Row share", fontsize=10)
    cb.ax.tick_params(labelsize=8)

    # ---- Section 3: PIN device-transfer (2x2, REAL device physics) ----
    # Top: real Yan-2025 measured nonlinear phase φ(I) (data/pin/coefficient.mat),
    # ring detune drifting by the production AR(1) cumulative width of the ring
    # block (φ shifts inten−detune).
    I = np.linspace(rdt.PIN_NL_LOW, rdt.PIN_NL_HIGH, 400)
    gt_p = rdt.pin_nl_phase(I, 0.0)
    ax_mp = fig.add_subplot(gs_xfer[0, 0])
    ax_md = fig.add_subplot(gs_xfer[0, 1])
    ax_mp.plot(I, gt_p, color=DARK, lw=2.2, zorder=5)
    for c, s in zip(WIN_COLORS, SIG_MRR[1:]):
        p = rdt.pin_nl_phase(I, float(s))
        ax_mp.plot(I, p, color=c, lw=1.7)
        ax_md.plot(I, p - gt_p, color=c, lw=1.7)
    ax_md.axhline(0, color=DARK, lw=1.4, zorder=5)
    transfer_axes(ax_mp, "PIN MRR Ring | NL phase", "Optical intensity (norm.)", "Phase shift (rad)")
    transfer_axes(ax_md, "PIN MRR Ring | Delta to GT", "Optical intensity (norm.)", "Delta to GT")

    # Bottom: real Clements/Reck MZI port-0 cos²(θ/2); splitting angle drifts by
    # the production AR(1) cumulative width of the MZI phase block.
    dth = np.linspace(-3.0, 3.0, 400)
    gt_z = rdt.mzi_port0(THETA_NOM + dth)
    ax_zp = fig.add_subplot(gs_xfer[1, 0])
    ax_zd = fig.add_subplot(gs_xfer[1, 1])
    ax_zp.plot(dth, gt_z, color=DARK, lw=2.2, zorder=5)
    for c, s in zip(WIN_COLORS, SIG_MZI[1:]):
        z = rdt.mzi_port0(THETA_NOM + dth + float(s))
        ax_zp.plot(dth, z, color=c, lw=1.7)
        ax_zd.plot(dth, z - gt_z, color=c, lw=1.7)
    ax_zd.axhline(0, color=DARK, lw=1.4, zorder=5)
    transfer_axes(ax_zp, "PIN Mesh MZI | Transmission",
                  "Local heater offset Δθ (rad)", "Port-0 intensity")
    transfer_axes(ax_zd, "PIN Mesh MZI | Delta to GT",
                  "Local heater offset Δθ (rad)", "Delta to GT")

    # ---- Section titles + transfer legend ----
    fig.text(0.5, 0.965, "PIN — Uncalibrated deployment drift across windows",
             ha="center", va="top", fontweight="bold", fontsize=16)
    fig.text(0.5, 0.555, "PIN Device-Transfer Function",
             ha="center", va="top", fontweight="bold", fontsize=15)
    handles = [Line2D([0], [0], color=DARK, lw=2.2, label="GT")]
    handles += [Line2D([0], [0], color=c, lw=1.8, label=f"W{w}")
                for c, w in zip(WIN_COLORS, WINDOWS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.515),
               ncol=5, frameon=False, fontsize=12, handlelength=2.2, columnspacing=1.8)

    save_panel(fig, "ed_per_arch_b")
    plt.close(fig)


if __name__ == "__main__":
    main()

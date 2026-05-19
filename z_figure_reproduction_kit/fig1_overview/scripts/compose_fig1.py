"""Compose the four Fig 1 panels into a single hero figure.

Layout follows `docs/fig1_design/00_master_layout.md`:

    ┌─────────────────────────────────────────────────────────────────────┐
    │ Title                                                               │
    │ ┌──────────────────────────────┐ ┌─────────────────────────────────┐│
    │ │            a (overview)      │ │  c (algorithm cycle)            ││
    │ │            ~50% width        │ │  upper-right                    ││
    │ │            spans 2 rows      │ ├─────────────────────────────────┤│
    │ │                              │ │  d (mechanism cartoon)          ││
    │ │                              │ │  lower-right                    ││
    │ └──────────────────────────────┘ └─────────────────────────────────┘│
    │ ┌─────────────────────────────────────────────────────────────────┐ │
    │ │           e (full-width result preview strip)                    │ │
    │ └─────────────────────────────────────────────────────────────────┘ │
    └─────────────────────────────────────────────────────────────────────┘

This script imports each panel's `render_*` function and dispatches them
into a single `matplotlib.figure.Figure`. No PDF stitching, no PIL --
everything stays in matplotlib so the composite is editable.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))    # so the panel modules can find
                                        # section23_unified_recovery_hybrid
from _common import OUT_DIR, apply_fig1_style  # noqa: E402

from panel_a_overview import render_panel_a  # noqa: E402
from panel_c_algorithm import render_panel_c  # noqa: E402
from panel_d_mechanism import render_panel_d  # noqa: E402
from panel_e_preview import render_panel_e  # noqa: E402


def main() -> None:
    apply_fig1_style()

    # Figure: double-column Nature width (~7.2") at ~5.4" tall would be
    # ideal but four panels need more vertical room; we use 13.5" x 7.2"
    # and let the publisher rescale.
    fig = plt.figure(figsize=(13.5, 7.2))

    # Outer grid: 2 rows (top body + bottom result strip). hspace pushed
    # high so the panel-e title strip (figure-coord text) can sit in the
    # gap without overlapping panel-a's mini-result trajectory.
    outer = fig.add_gridspec(
        nrows=2, ncols=1,
        height_ratios=[0.62, 0.38],
        hspace=0.35,
        top=0.94, bottom=0.07, left=0.040, right=0.985,
    )

    # Top row: a (left, full height) + c/d stacked (right column, 2 rows).
    # Increased hspace between c (top) and d (bottom) so the "d" title
    # strip has its own buffer.
    top = outer[0].subgridspec(
        nrows=2, ncols=2,
        width_ratios=[0.50, 0.50],
        height_ratios=[0.50, 0.50],
        hspace=0.55, wspace=0.18,
    )

    # Panel a spans both rows of the left column. Internally it has
    # 3 sub-rows (digital twin row, Gaussian row, mini-result) so we use
    # a nested gridspec.
    a_outer = top[:, 0].subgridspec(
        nrows=3, ncols=3,
        height_ratios=[0.40, 0.32, 0.26],
        width_ratios=[0.30, 0.40, 0.30],
        hspace=0.40, wspace=0.18,
    )
    ax_a_dt    = fig.add_subplot(a_outer[0, 0])
    ax_a_arrow = fig.add_subplot(a_outer[0, 1])
    ax_a_chip  = fig.add_subplot(a_outer[0, 2])
    ax_a_gauss = fig.add_subplot(a_outer[1, :])
    ax_a_mini  = fig.add_subplot(a_outer[2, :])

    # Panel c: upper-right (2 sub-cols: steps + inset)
    c_outer = top[0, 1].subgridspec(
        nrows=1, ncols=2, width_ratios=[0.46, 0.54], wspace=0.20,
    )
    ax_c_steps = fig.add_subplot(c_outer[0, 0])
    ax_c_inset = fig.add_subplot(c_outer[0, 1])

    # Panel d: lower-right (main cartoon + tiny architecture strip)
    d_outer = top[1, 1].subgridspec(
        nrows=2, ncols=1, height_ratios=[0.74, 0.26], hspace=0.25,
    )
    ax_d_main  = fig.add_subplot(d_outer[0, 0])
    ax_d_strip = fig.add_subplot(d_outer[1, 0])

    # Panel e: full-width strip
    ax_e = fig.add_subplot(outer[1, 0])

    # Render all panels via their public entry points.
    render_panel_a(ax_a_dt, ax_a_arrow, ax_a_chip, ax_a_gauss, ax_a_mini)
    render_panel_c(ax_c_steps, ax_c_inset)
    render_panel_d(ax_d_main, ax_d_strip)
    render_panel_e(ax_e, dataset="fashion")

    # Panel-letter labels in the figure margin: each label sits in the
    # blank space ABOVE its panel block, with vertical pad so it never
    # touches any rendered axis content.
    label_y_top  = 0.965        # above panels a, c
    label_y_mid  = 0.575        # above panel d (in the gap between row1/row2)
    label_y_bot  = 0.345        # above panel e
    label_kw = dict(fontsize=12, fontweight="bold", ha="left", va="top")
    fig.text(0.025, label_y_top, "a", **label_kw)
    fig.text(0.520, label_y_top, "c", **label_kw)
    fig.text(0.520, label_y_mid, "d", **label_kw)
    fig.text(0.025, label_y_bot, "e", **label_kw)

    # Sub-titles for each panel (placed under the letter in figure coords;
    # smaller font; never collide with panel content because the gap
    # between gridspec rows is wider than the title height).
    sub_kw = dict(fontsize=9.5, ha="left", va="top", color="#272727",
                  fontweight="bold")
    fig.text(0.058, label_y_top,
             "Deployment-time gap on photonic neural networks", **sub_kw)
    fig.text(0.553, label_y_top,
             "Closed-loop calibration cycle", **sub_kw)
    fig.text(0.553, label_y_mid,
             "Rank-anisotropy mechanism", **sub_kw)
    fig.text(0.058, label_y_bot,
             "Result preview: terminal recovery on Fashion-MNIST",
             **sub_kw)

    # Suptitle at the very top.
    fig.suptitle(
        "Fig. 1   Physics-informed Bayesian calibration of photonic neural networks",
        fontsize=12, fontweight="bold", y=0.995,
    )

    out = OUT_DIR / "fig1"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}.pdf + .png")


if __name__ == "__main__":
    main()

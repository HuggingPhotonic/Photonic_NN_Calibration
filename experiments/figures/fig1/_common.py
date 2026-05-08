"""Shared style helpers and palette for the four Fig 1 panels.

Per `docs/fig1_design/00_master_layout.md`, every panel imports from here.
The palette is a strict subset of `src/viz/figure_style.PALETTE`; do not
introduce ad-hoc hex codes inside any panel module.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.viz import apply_publication_style, color_for  # noqa: E402

__all__ = ["apply_fig1_style", "color_for", "FIG1_PALETTE", "OUT_DIR"]

OUT_DIR = REPO / "z_paper_writing" / "figures"

# ---------------------------------------------------------------------------
# Palette — every panel reads colours from this dict, never from a hex
# literal. Keeps the four panels visually consistent without anyone having
# to remember "FAB is #0F4D92".
# ---------------------------------------------------------------------------
FIG1_PALETTE = {
    # Method-of-interest
    "fab":          color_for("fab"),         # deep blue
    "fab_light":    color_for("fab_light"),   # secondary blue
    # Comparators
    "mm":           "#767676",                # neutral grey for moment-matched
    "no":           color_for("no"),          # deep red, unstructured baseline
    # References
    "oracle":       "#272727",                # near-black
    "drifted":      "#A8A8A8",                # light grey
    # Mechanism cartoon (panel d)
    "prior_fill":   color_for("loss_a"),
    "prior_edge":   color_for("loss_c"),
    "task_fill":    color_for("fab_light"),
    "task_edge":    color_for("fab"),
    "intersect_fill": color_for("gain_b"),
    "intersect_edge": color_for("gain_c"),
    # Loop-back highlight
    "highlight":    color_for("fab"),
    # Architecture accent (used only in panel d's bottom-strip and panel e)
    "clements":     color_for("clements"),
    "reck":         color_for("reck"),
    "mrr":          color_for("mrr"),
    "pin":          color_for("pin"),
}


def apply_fig1_style() -> None:
    """Install the small-figure publication preset.

    Always called once at the top of each panel script. Idempotent.
    """
    apply_publication_style("paper")
    mpl.rcParams.update({
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.titleweight": "bold",
    })

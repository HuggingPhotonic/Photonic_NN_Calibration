"""Panel a -- deployment-time gap concept overview.

Per `docs/fig1_design/01_panel_a_overview.md`. The current implementation
uses *vector schematics* for the digital-twin and physical-chip end-states
because the user has not yet decided whether to embed a real fabricated-
chip photograph (open question 1 in the design doc). The vector schematics
fit Nature-style figure norms and are easily replaced later by dropping in
a `mpimg.imread(...)` call with the chip render's path.

Visual focus is the **two Gaussians** in the middle row -- the FAB prior
(red, narrow on theta) and the predictor (green, broadened by drift).
These are the panel's "data" element: a non-photonic reader sees the prior
contracts on theta and broadens through deployment, the entire mechanism
of the framework in one image.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    FancyArrowPatch, FancyBboxPatch, Rectangle, RegularPolygon,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import FIG1_PALETTE, OUT_DIR, apply_fig1_style  # noqa: E402


# ----------------------------------------------------------------------------
# Schematic device renderings (vector). Replace either function with an
# mpimg.imread(...) overlay when a real chip photograph is licensed.
# ----------------------------------------------------------------------------


def _draw_digital_twin(ax: plt.Axes) -> None:
    """Lab-bench / digital-twin schematic: a stylised MZI mesh icon."""
    P = FIG1_PALETTE
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()

    # Outer frame (lab-bench border)
    ax.add_patch(FancyBboxPatch((0.04, 0.04), 0.92, 0.92,
                                boxstyle="round,pad=0.02",
                                facecolor="#FAFAFC", edgecolor="#444444",
                                linewidth=0.9))
    # MZI mesh schematic (4 input -> 4 output, 6 directional couplers as
    # paired horizontal bars).
    n_modes = 4
    y_positions = np.linspace(0.20, 0.80, n_modes)
    # waveguide horizontal lines
    for y in y_positions:
        ax.plot([0.10, 0.92], [y, y], color="#272727", lw=1.0, zorder=2)
    # directional-coupler crossings at fixed x positions
    coupler_xs = [0.30, 0.50, 0.70]
    for cx in coupler_xs:
        for i in range(n_modes - 1):
            y_top = y_positions[i + 1]
            y_bot = y_positions[i]
            ax.plot([cx - 0.02, cx + 0.02], [y_top, y_bot],
                    color="#0F4D92", lw=1.4, zorder=3)
            ax.plot([cx - 0.02, cx + 0.02], [y_bot, y_top],
                    color="#0F4D92", lw=1.4, zorder=3)
            # phase-shifter pad: small filled square between couplers
            if cx != coupler_xs[-1]:
                ax.add_patch(Rectangle(
                    (cx + 0.06, (y_top + y_bot) / 2 - 0.018),
                    width=0.04, height=0.036,
                    facecolor="#FFD700", edgecolor="#272727",
                    lw=0.4))

    ax.text(0.5, 0.06, "digital twin",
            fontsize=8, ha="center", va="bottom", fontweight="bold")
    ax.text(0.5, 0.93, r"$z = z_\mathrm{ref}$  (design point)",
            fontsize=7, ha="center", va="bottom", style="italic",
            color="#444444")


def _draw_physical_chip(ax: plt.Axes) -> None:
    """Physical chip schematic: green substrate + bond pads + waveguides."""
    P = FIG1_PALETTE
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()

    # Substrate
    ax.add_patch(FancyBboxPatch((0.08, 0.10), 0.84, 0.80,
                                boxstyle="round,pad=0.02",
                                facecolor="#9FCC9F", edgecolor="#3A6B3A",
                                linewidth=1.0))
    # Bond pads along top and bottom
    pad_xs = np.linspace(0.18, 0.82, 6)
    for x in pad_xs:
        ax.add_patch(Rectangle((x - 0.025, 0.84), 0.05, 0.06,
                               facecolor="#272727", edgecolor="#000000",
                               lw=0.3))
        ax.add_patch(Rectangle((x - 0.025, 0.10), 0.05, 0.06,
                               facecolor="#272727", edgecolor="#000000",
                               lw=0.3))
    # Mesh waveguide hint (lighter-green inner area)
    ax.add_patch(FancyBboxPatch((0.18, 0.32), 0.64, 0.40,
                                boxstyle="round,pad=0.005",
                                facecolor="#7AB07A", edgecolor="#3A6B3A",
                                linewidth=0.6))
    # Crossing lines inside the mesh region
    for y in np.linspace(0.40, 0.66, 5):
        ax.plot([0.20, 0.80], [y, y], color="#FFFFFF", lw=0.7, alpha=0.8)
    for x in np.linspace(0.25, 0.78, 4):
        ax.plot([x, x + 0.035], [0.42, 0.66],
                color="#FFFFFF", lw=0.6, alpha=0.5)

    ax.text(0.5, 0.05, "physical chip",
            fontsize=8, ha="center", va="bottom", fontweight="bold")
    ax.text(0.5, 0.93, r"$z = z_w \neq z_\mathrm{ref}$",
            fontsize=7, ha="center", va="bottom", style="italic",
            color="#444444")


def _draw_drift_arrow(ax: plt.Axes) -> None:
    """Curved arrow with noise glyphs between digital twin and chip."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()

    arr = FancyArrowPatch(
        posA=(0.02, 0.55), posB=(0.98, 0.55),
        connectionstyle="arc3,rad=-0.30",
        arrowstyle="-|>", mutation_scale=18,
        lw=1.6, color="#272727",
    )
    ax.add_patch(arr)
    ax.text(0.5, 0.86, "deployment", fontsize=8.5, fontweight="bold",
            ha="center", va="center", color=FIG1_PALETTE["fab"])
    ax.text(0.5, 0.20,
            "drift kernel  $\\xi_w$  ·  thermal  ·  phase  ·  readout noise",
            fontsize=7, ha="center", va="center", color="#555555",
            style="italic")


def _draw_gaussian_pair(ax: plt.Axes) -> None:
    """The two visual-focus distributions: pi_FAB and pi_w-."""
    P = FIG1_PALETTE
    ax.set_xlim(-3, 3); ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("auto")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

    x = np.linspace(-3, 3, 400)

    # pi_FAB: narrow on theta-direction (drawn as 1D for legibility); we
    # render it as a tall narrow bell on the LEFT half of the panel.
    sig_fab = 0.20
    pi_fab = np.exp(-((x + 1.5) ** 2) / (2 * sig_fab ** 2))
    pi_fab = pi_fab * 0.95  # scale so it fits panel y-range
    ax.fill_between(x, 0, pi_fab, color=P["prior_fill"],
                    edgecolor=P["prior_edge"], lw=1.4, alpha=0.55,
                    zorder=2)

    # pi_w-: broader, centered on the same point but wider sigma after
    # drift. Drawn on RIGHT half so the two are visually side-by-side.
    sig_pred = 0.55
    pi_pred = np.exp(-((x - 1.5) ** 2) / (2 * sig_pred ** 2))
    pi_pred = pi_pred * 0.95 * (sig_fab / sig_pred)  # area normalisation
    pi_pred = pi_pred / pi_pred.max() * 0.55  # rescale max for visibility
    ax.fill_between(x, 0, pi_pred, color=P["intersect_fill"],
                    edgecolor=P["intersect_edge"], lw=1.4, alpha=0.55,
                    zorder=2)

    # Vertical reference line at z_ref (centre)
    ax.axvline(-1.5, color=P["prior_edge"], lw=0.6, ls=":", alpha=0.6)
    ax.axvline(1.5, color=P["intersect_edge"], lw=0.6, ls=":", alpha=0.6)

    # Annotations -- placed in white margin, never on top of the curves.
    ax.text(-1.5, 1.05,
            r"$\pi_\mathrm{FAB}$" + "\n(fabrication-scale prior)",
            fontsize=8, ha="center", va="bottom",
            color=P["prior_edge"], fontweight="bold")
    ax.text(-1.5, -0.20,
            r"narrow on $\theta$  ($\sigma_\theta\!=\!0.095$)",
            fontsize=7, ha="center", va="top", style="italic",
            color="#555555")

    ax.text(1.5, 1.05,
            r"$\pi_w^{-}$" + "\n(predictor at window $w$)",
            fontsize=8, ha="center", va="bottom",
            color=P["intersect_edge"], fontweight="bold")
    ax.text(1.5, -0.20,
            r"broadened by  $\Sigma_\mathrm{drift}$",
            fontsize=7, ha="center", va="top", style="italic",
            color="#555555")


def _draw_mini_result(ax: plt.Axes) -> None:
    """Tiny 3-line trajectory inset -- the bridge to the rest of the paper."""
    P = FIG1_PALETTE
    w = np.linspace(0, 49, 50)

    # Synthetic trajectories that match the manuscript's qualitative claims
    # (Reck Class · Fashion: oracle ~0.71 flat, drifted decays to ~0.30,
    # FAB cal stays close to oracle).
    rng = np.random.default_rng(11)
    oracle = np.full_like(w, 0.71)
    drifted = 0.71 - 0.42 * (1 - np.exp(-w / 14)) + rng.normal(0, 0.012, w.size)
    cal = oracle - 0.02 - 0.005 * np.sin(w / 5) + rng.normal(0, 0.008, w.size)

    ax.plot(w, oracle, color=P["oracle"], lw=1.2, ls="--", zorder=3)
    ax.plot(w, drifted, color=P["drifted"], lw=1.0, ls=":", zorder=2)
    ax.plot(w, cal, color=P["fab"], lw=1.6, zorder=4)

    ax.set_xlim(0, 49); ax.set_ylim(0.20, 0.80)
    ax.set_xticks([0, 25, 49]); ax.set_yticks([0.3, 0.5, 0.7])
    ax.tick_params(labelsize=6.5, pad=2)
    ax.set_xlabel("deployment window $w$", fontsize=7, labelpad=2)
    ax.set_ylabel("test acc.", fontsize=7, labelpad=2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    # In-axes annotations placed strictly to the LEFT of each line tail so
    # they never overlap the curves.
    ax.text(50, oracle[-1], "  oracle",
            fontsize=6.5, ha="left", va="center", color=P["oracle"])
    ax.text(50, drifted[-1], "  drifted",
            fontsize=6.5, ha="left", va="center", color="#888888")
    ax.text(50, cal[-1], "  FAB",
            fontsize=6.5, ha="left", va="center", color=P["fab"],
            fontweight="bold")
    ax.set_title("calibration closes the gap  $\\to$  see Fig. 4",
                 fontsize=7.5, pad=3, color="#272727")


def render_panel_a(ax_dt: plt.Axes,
                   ax_arrow: plt.Axes,
                   ax_chip: plt.Axes,
                   ax_gauss: plt.Axes,
                   ax_mini: Optional[plt.Axes] = None) -> None:
    _draw_digital_twin(ax_dt)
    _draw_drift_arrow(ax_arrow)
    _draw_physical_chip(ax_chip)
    _draw_gaussian_pair(ax_gauss)
    if ax_mini is not None:
        _draw_mini_result(ax_mini)


def main() -> None:
    apply_fig1_style()
    fig = plt.figure(figsize=(8.4, 4.4))
    gs = fig.add_gridspec(
        nrows=3, ncols=3,
        height_ratios=[0.40, 0.32, 0.26],
        width_ratios=[0.30, 0.40, 0.30],
        hspace=0.35, wspace=0.20,
        top=0.93, bottom=0.06, left=0.04, right=0.96,
    )
    ax_dt    = fig.add_subplot(gs[0, 0])
    ax_arrow = fig.add_subplot(gs[0, 1])
    ax_chip  = fig.add_subplot(gs[0, 2])
    ax_gauss = fig.add_subplot(gs[1, :])
    ax_mini  = fig.add_subplot(gs[2, :])
    render_panel_a(ax_dt, ax_arrow, ax_chip, ax_gauss, ax_mini)
    fig.suptitle("a   Deployment-time gap on photonic neural networks",
                 fontsize=10, x=0.04, y=0.97,
                 ha="left", fontweight="bold")

    out = OUT_DIR / "fig1_panel_a"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}.pdf + .png")


if __name__ == "__main__":
    main()

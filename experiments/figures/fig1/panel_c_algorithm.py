"""Panel c -- closed-loop calibration cartoon.

Per `docs/fig1_design/02_panel_c_algorithm.md`:
    Left half: 5-step vertical ring (prior -> probe -> posterior -> control
               -> drift -> back to prior). The loop-back arrow is drawn in
               the FAB highlight colour.
    Right half: schematic posterior-contraction inset showing 5 ellipses
                shrinking toward z_ref as w grows. Synthetic / illustrative
                only -- the design doc explicitly notes this is a teaching
                device, not a measurement.

Standalone: ``python panel_c_algorithm.py`` -> ``fig1_panel_c.pdf``.
Importable: ``render_panel_c(ax_steps, ax_inset)``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import FIG1_PALETTE, OUT_DIR, apply_fig1_style  # noqa: E402


# ----------------------------------------------------------------------------
# 5-step content. Equation glyphs are deliberately short so they fit in the
# step boxes without wrapping at this figure size.
# ----------------------------------------------------------------------------
STEPS = [
    ("1.  prior",
     r"$\pi_w^{-} = \mathcal{N}(\mu_w^{-},\,\Sigma_w^{-})$"),
    ("2.  probe",
     r"$y_w = h(z_w,\,x_w) + \eta_w$"),
    ("3.  posterior",
     r"$q(z_w \mid y_{1:w})\;\;\arg\max\,\mathcal{L}_\mathrm{ELBO}$"),
    ("4.  control",
     r"$u_w = -W^{(j)}\!\odot(\mu_w - z_\mathrm{ref})$"),
    ("5.  drift",
     r"$z_{w+1} = z_w + u_w + \xi_w$"),
]


def _draw_steps(ax: plt.Axes) -> None:
    P = FIG1_PALETTE
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()

    n = len(STEPS)
    box_h = 0.13
    pad_top, pad_bot = 0.92, 0.05
    box_xs = (0.18, 0.92)             # left, right edges of every step box
    centres_y = np.linspace(pad_top - box_h / 2,
                            pad_bot + box_h / 2, n)

    # Boxes
    for (label, eq), cy in zip(STEPS, centres_y):
        box = FancyBboxPatch(
            (box_xs[0], cy - box_h / 2),
            width=box_xs[1] - box_xs[0], height=box_h,
            boxstyle="round,pad=0.005",
            linewidth=0.8,
            edgecolor="#272727",
            facecolor="#FAFAFA",
            zorder=2,
        )
        ax.add_patch(box)
        ax.text(box_xs[0] + 0.02, cy + 0.025, label,
                fontsize=8.0, fontweight="bold",
                ha="left", va="center", color="#272727",
                zorder=3)
        ax.text(box_xs[0] + 0.02, cy - 0.030, eq,
                fontsize=7.0, ha="left", va="center", color="#444444",
                zorder=3)

    # Forward arrows between consecutive boxes
    for top_cy, bot_cy in zip(centres_y[:-1], centres_y[1:]):
        ax.annotate(
            "", xy=(0.55, bot_cy + box_h / 2 + 0.005),
            xytext=(0.55, top_cy - box_h / 2 - 0.005),
            arrowprops=dict(arrowstyle="->", lw=1.0, color="#272727"),
        )

    # Loop-back arrow: from step 5 (bottom) back to step 1 (top), curved
    # leftward of the boxes so it never crosses any node.
    loop = FancyArrowPatch(
        posA=(box_xs[0] - 0.005, centres_y[-1]),
        posB=(box_xs[0] - 0.005, centres_y[0]),
        connectionstyle="arc3,rad=-0.85",
        arrowstyle="-|>",
        mutation_scale=14,
        lw=1.6,
        color=P["highlight"],
        zorder=4,
    )
    ax.add_patch(loop)
    ax.text(0.045, 0.5, "next\nwindow",
            fontsize=6.5, ha="center", va="center",
            color=P["highlight"], fontweight="bold",
            rotation=90)


def _draw_inset(ax: plt.Axes) -> None:
    """Schematic posterior-contraction: 5 ellipses converging to z_ref.

    Synthetic numbers chosen for visual clarity; the design doc flags this
    as illustrative.
    """
    P = FIG1_PALETTE
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.spines["right"].set_visible(False); ax.spines["top"].set_visible(False)
    ax.spines["left"].set_position("zero"); ax.spines["bottom"].set_position("zero")
    ax.set_xticks([]); ax.set_yticks([])

    # Schematic posterior means at w in {0, 5, 10, 20, 49}, drifting toward
    # z_ref as the prior tightens via successive Bayesian updates.
    # Coordinates are in arbitrary "first 2 PCs" units.
    rng = np.random.default_rng(0)
    target = np.array([0.0, 0.0])
    starts = np.array([0.65, 0.55])
    decays = np.array([0.90, 0.55, 0.30, 0.15, 0.05])
    sd_decays = np.array([0.55, 0.40, 0.28, 0.18, 0.10])

    mus = []
    for d in decays:
        # Add small jitter so the trajectory is not a straight line.
        jitter = rng.normal(0, 0.02, size=2)
        mus.append(target + starts * d + jitter)
    mus = np.array(mus)

    # Trajectory line (between mu_w points)
    ax.plot(mus[:, 0], mus[:, 1], color=P["fab"],
            lw=1.4, alpha=0.7, zorder=2)

    # 1-sigma ellipses, fading colour with decreasing size.
    for w_idx, (mu, sd) in enumerate(zip(mus, sd_decays)):
        alpha = 0.18 + 0.10 * w_idx     # later ellipses slightly more opaque
        e = Ellipse(xy=mu, width=sd, height=sd * 0.7,
                    facecolor=P["fab_light"], edgecolor=P["fab"],
                    alpha=alpha, lw=0.8, zorder=3)
        ax.add_patch(e)
        ax.scatter(*mu, s=24, color=P["fab"], zorder=4,
                   edgecolors="white", linewidths=0.6)

    # z_ref star
    ax.scatter(*target, s=110, marker="*", color=P["oracle"],
               zorder=5, edgecolors="white", linewidths=0.6)
    ax.text(target[0] + 0.06, target[1] - 0.02, r"$z_\mathrm{ref}$",
            fontsize=8, ha="left", va="top", color=P["oracle"],
            fontweight="bold")

    # Axis labels (in the bottom-right corner, away from the trajectory)
    ax.text(0.95, -0.95, "PC$_1$", fontsize=7, ha="right", va="bottom",
            color="#666666")
    ax.text(-0.95, 0.95, "PC$_2$", fontsize=7, ha="left", va="top",
            color="#666666", rotation=0)

    # Window-index annotations beside each mu point.
    w_labels = ["$w{=}0$", "$w{=}5$", "$w{=}10$", "$w{=}20$", "$w{=}49$"]
    for (mu_x, mu_y), lab in zip(mus, w_labels):
        ax.annotate(lab, xy=(mu_x, mu_y),
                    xytext=(mu_x + 0.06, mu_y + 0.06),
                    fontsize=6.5, color="#444444",
                    arrowprops=dict(arrowstyle="-", lw=0.4,
                                    color="#888888"))

    ax.set_title("posterior $q(z_w\\mid y_{1:w})$ contracts toward $z_\\mathrm{ref}$",
                 fontsize=7.5, pad=4, fontweight="bold")


def render_panel_c(ax_steps: plt.Axes,
                   ax_inset: Optional[plt.Axes] = None) -> None:
    _draw_steps(ax_steps)
    if ax_inset is not None:
        _draw_inset(ax_inset)


def main() -> None:
    apply_fig1_style()
    fig = plt.figure(figsize=(5.0, 4.0))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[0.45, 0.55], wspace=0.18,
        top=0.92, bottom=0.06, left=0.05, right=0.97,
    )
    ax_steps = fig.add_subplot(gs[0])
    ax_inset = fig.add_subplot(gs[1])
    render_panel_c(ax_steps, ax_inset)
    fig.suptitle("c   Closed-loop calibration cycle",
                 fontsize=10, x=0.05, y=0.96, ha="left", fontweight="bold")

    out = OUT_DIR / "fig1_panel_c"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}.pdf + .png")


if __name__ == "__main__":
    main()

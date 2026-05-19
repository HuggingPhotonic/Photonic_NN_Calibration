"""Panel d -- rank-anisotropy mechanism cartoon.

Pure vector schematic per `docs/fig1_design/03_panel_d_mechanism.md`.
No data dependencies. Two visible objects on a 2D coordinate frame:

    * FAB prior ellipsoid (red, broad-on-phi, narrow-on-theta)
    * Task-gradient cone V_T (blue, narrow vertical sheet)

and their intersection (green stadium) representing the identifiable
subspace where data and prior agree. A small bottom-right strip shows the
predicted ordering of the four photonic primitives.

Both standalone (``python panel_d_mechanism.py`` -> ``fig1_panel_d.pdf``)
and importable (``render_panel_d(ax, inset_ax)``) so ``compose_fig1.py``
can place it into a parent figure without re-running the layout.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import FIG1_PALETTE, OUT_DIR, apply_fig1_style  # noqa: E402


# ----------------------------------------------------------------------------
# Architecture-strip data (qualitative; encodes the prediction not the
# measurement).
# ----------------------------------------------------------------------------
ARCH_STRIP = [
    # (name, prior shape: (width, height), benefits-from-FAB?)
    ("Clements", (1.30, 0.18), True),
    ("Reck",     (1.30, 0.18), True),
    ("MRR",      (0.55, 0.55), False),
    ("PIN",      (0.55, 0.55), False),
]


def _draw_main_cartoon(ax: plt.Axes) -> None:
    P = FIG1_PALETTE

    # Coordinate frame -- spines act as the (phi, theta) axes.
    ax.set_xlim(-2.05, 2.05)
    ax.set_ylim(-1.30, 1.30)
    ax.set_aspect("equal")
    ax.spines["left"].set_position("zero")
    ax.spines["bottom"].set_position("zero")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

    # Axis end-arrows
    ax.annotate("", xy=(2.0, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8,
                                color="#272727"))
    ax.annotate("", xy=(0, 1.20), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8,
                                color="#272727"))
    ax.text(1.95, -0.10, r"$\varphi$  block", fontsize=8,
            ha="right", va="top")
    ax.text(0.05, 1.20, r"$\theta$  block", fontsize=8,
            ha="left", va="top")

    # 1. FAB prior ellipsoid: broad on phi, narrow on theta.
    prior_w, prior_h = 3.0, 0.45
    prior = Ellipse(xy=(0, 0), width=prior_w, height=prior_h,
                    facecolor=P["prior_fill"], edgecolor=P["prior_edge"],
                    alpha=0.45, lw=1.4, zorder=2)
    ax.add_patch(prior)

    # 2. Task-gradient cone: narrow vertical sheet aligned with theta.
    task_w, task_h = 0.32, 2.0
    task = Rectangle(xy=(-task_w / 2, -task_h / 2),
                     width=task_w, height=task_h,
                     facecolor=P["task_fill"], edgecolor=P["task_edge"],
                     alpha=0.55, lw=1.4, zorder=3)
    ax.add_patch(task)

    # 3. Intersection: stadium (= ellipse intersected with a thin strip is
    # itself a small ellipse with the strip's width).
    inter = Ellipse(xy=(0, 0), width=task_w, height=prior_h,
                    facecolor=P["intersect_fill"],
                    edgecolor=P["intersect_edge"],
                    alpha=0.85, lw=1.0, zorder=4)
    ax.add_patch(inter)

    # 4. Annotations -- all in the white margin around the shapes.
    ax.annotate(
        "identifiable subspace\n(data + prior agree)",
        xy=(task_w / 2, prior_h / 2 - 0.04),
        xytext=(0.85, 0.95),
        arrowprops=dict(arrowstyle="-", lw=0.6, color="#444444"),
        fontsize=7.5, ha="left", va="top",
        color=P["intersect_edge"], fontweight="bold",
    )
    ax.annotate(
        r"task gradient $V_T$" + "\n" + r"$\mathrm{rank}_{90\%}\!\approx\!8/240$",
        xy=(-task_w / 2, 0.55),
        xytext=(-2.0, 0.85),
        arrowprops=dict(arrowstyle="-", lw=0.6, color="#444444"),
        fontsize=7.5, ha="left", va="top",
        color=P["task_edge"], fontweight="bold",
    )
    ax.annotate(
        r"FAB prior $\Sigma_\mathrm{FAB}$" + "\n" +
        r"$\sigma_\theta\!\ll\!\sigma_\varphi$  (block-anisotropic)",
        xy=(prior_w / 2 - 0.10, -0.10),
        xytext=(-2.0, -0.95),
        arrowprops=dict(arrowstyle="-", lw=0.6, color="#444444"),
        fontsize=7.5, ha="left", va="top",
        color=P["prior_edge"], fontweight="bold",
    )

    # Outside-the-intersection annotations
    ax.text(1.55, 0.10, "prior-determined\n(no data leverage)",
            fontsize=6.5, ha="left", va="bottom",
            color="#666666", style="italic")


def _draw_arch_strip(ax: plt.Axes) -> None:
    """4-cell qualitative ordering strip showing which architectures benefit."""
    P = FIG1_PALETTE
    ax.set_xlim(0, 4); ax.set_ylim(-0.55, 1.45)
    ax.set_aspect("auto")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

    # Header
    ax.text(2.0, 1.30, r"predicted FAB benefit",
            fontsize=7.5, fontweight="bold", ha="center", va="bottom",
            color="#272727")

    for i, (name, (w, h), benefits) in enumerate(ARCH_STRIP):
        cx = i + 0.5
        cy = 0.55
        # The prior ellipse for this architecture
        e = Ellipse(xy=(cx, cy), width=w * 0.55, height=h * 0.85,
                    facecolor=P["prior_fill"],
                    edgecolor=P["prior_edge"],
                    alpha=0.55, lw=1.0)
        ax.add_patch(e)
        # The task-gradient cone (always the same narrow vertical sheet)
        ax.add_patch(Rectangle(xy=(cx - 0.08, cy - 0.45),
                               width=0.16, height=0.90,
                               facecolor=P["task_fill"],
                               edgecolor=P["task_edge"],
                               alpha=0.45, lw=0.8))
        # Architecture label -- colour-coded by predicted benefit (green ->
        # FAB helps; grey -> FAB ~ NO).  No separate tick / cross marker.
        label_color = P["intersect_edge"] if benefits else "#888888"
        ax.text(cx, -0.05, name, fontsize=7.5, ha="center", va="top",
                fontweight="bold", color=label_color)
        # Subtitle row: "FAB benefits" or "FAB indistinct" in italic
        subtitle = "FAB benefits" if benefits else "FAB ~ NO"
        ax.text(cx, -0.25, subtitle, fontsize=6.5, ha="center", va="top",
                style="italic", color=label_color)


def render_panel_d(ax_main: plt.Axes,
                   ax_strip: Optional[plt.Axes] = None) -> None:
    """Public entry: draw panel d into the supplied axes.

    `ax_main` gets the cartoon; `ax_strip` (optional) gets the architecture
    ordering strip. If `ax_strip` is None, the strip is skipped (caller
    can handle layout differently).
    """
    _draw_main_cartoon(ax_main)
    if ax_strip is not None:
        _draw_arch_strip(ax_strip)


def main() -> None:
    apply_fig1_style()
    fig = plt.figure(figsize=(4.6, 3.6))
    gs = fig.add_gridspec(
        2, 1, height_ratios=[0.78, 0.22], hspace=0.25,
        top=0.92, bottom=0.05, left=0.05, right=0.97,
    )
    ax_main = fig.add_subplot(gs[0])
    ax_strip = fig.add_subplot(gs[1])
    render_panel_d(ax_main, ax_strip)
    ax_main.set_title("d   Rank-anisotropy mechanism",
                      loc="left", fontsize=10, pad=4)

    out = OUT_DIR / "fig1_panel_d"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}.pdf + .png")


if __name__ == "__main__":
    main()

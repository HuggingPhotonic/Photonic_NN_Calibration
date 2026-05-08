"""Publication-figure style helpers.

Codifies the matplotlib conventions used for the paper figures, derived from
the `scientific-figure-making` skill at
`/Users/fans/code/figures4papers/scientific-figure-making/`.

Use:
    from src.viz.figure_style import apply_publication_style, PALETTE
    apply_publication_style()                # at the top of any figure script
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, y, color=PALETTE['fab'])
    fig.tight_layout(pad=2)
    fig.savefig('foo.pdf', dpi=300, bbox_inches='tight')

Two presets are available:
    - 'paper'   small subfigure / Methods plot, font 8-12, axes linewidth 0.8
    - 'large'   ultra-wide multi-metric panel, font 18-24, axes linewidth 2-3

The default preset is 'paper'.
"""
from __future__ import annotations

from typing import Literal

import matplotlib as mpl

# ---------------------------------------------------------------------------
# Semantic palette
# ---------------------------------------------------------------------------
# Anchors:
#   blue        method-of-interest (FAB, our framework)
#   blue_alt    secondary baseline (e.g. Bayesian arm in MAP-vs-Bayesian)
#   greens      incremental-improvement bands (e.g. Δ vs no-prior)
#   reds        contrasts / comparators (MM, NO; software baselines)
#   neutrals    grays for backgrounds, calibration baselines, drift trajectories
#   accents     reserved for highlight overlays (oracle marker, threshold line)

PALETTE = {
    # Anchors -- "our method"
    "fab":        "#0F4D92",   # primary blue: FAB / proposed framework
    "fab_light":  "#3775BA",   # secondary blue
    # Comparator priors / baselines
    "mm":         "#E9A6A1",   # warm pink: moment-matched isotropic
    "no":         "#B64342",   # deeper red: weakly informative
    "ridge":      "#767676",   # neutral grey: ridge software corrector
    "mlp":        "#D55E00",   # vermilion: MLP software corrector
    # Reference lines
    "oracle":     "#272727",   # near-black: oracle / upper-bound marker
    "drifted":    "#CFCECE",   # light grey: uncalibrated drift trajectory
    "threshold":  "#42949E",   # teal: pre-registered admissibility threshold
    # Improvement bands (use with alpha)
    "gain_a":     "#DDF3DE",
    "gain_b":     "#AADCA9",
    "gain_c":     "#8BCF8B",
    # Loss bands (use with alpha)
    "loss_a":     "#F6CFCB",
    "loss_b":     "#E9A6A1",
    "loss_c":     "#B64342",
    # Neutrals
    "neutral_dark":  "#272727",
    "neutral_mid":   "#767676",
    "neutral_light": "#CFCECE",
    # Architecture-specific accents (used in cross-architecture figures)
    "clements":   "#0F4D92",
    "reck":       "#3775BA",
    "mrr":        "#9A4D8E",
    "pin":        "#42949E",
}


# ---------------------------------------------------------------------------
# Style presets
# ---------------------------------------------------------------------------

_PAPER_PRESET = {
    # Vector-export-safe text
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    # Typography
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    # Spines
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    # Lines
    "lines.linewidth": 1.2,
    "lines.markersize": 4.0,
    # Grid (subtle)
    "axes.grid": False,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.3,
    # Legends
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    # Saving
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.dpi": 120,
}

_LARGE_PRESET = {
    **_PAPER_PRESET,
    "font.size": 18,
    "axes.labelsize": 22,
    "axes.titlesize": 24,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
    "axes.linewidth": 2.5,
    "xtick.major.width": 2.5,
    "ytick.major.width": 2.5,
    "lines.linewidth": 2.5,
    "lines.markersize": 8.0,
}


def apply_publication_style(preset: Literal["paper", "large"] = "paper") -> None:
    """Install the publication style preset on the global matplotlib rcParams.

    Args:
        preset: ``'paper'`` for small subfigures / Methods plots (default),
            ``'large'`` for ultra-wide multi-metric panels.
    """
    if preset == "paper":
        mpl.rcParams.update(_PAPER_PRESET)
    elif preset == "large":
        mpl.rcParams.update(_LARGE_PRESET)
    else:
        raise ValueError(
            f"unknown preset {preset!r}; expected 'paper' or 'large'"
        )


def color_for(role: str) -> str:
    """Return a palette colour by semantic role; raises if the role is unknown.

    Prefer this over indexing :data:`PALETTE` directly so that typos surface
    early.
    """
    try:
        return PALETTE[role]
    except KeyError as exc:
        raise KeyError(
            f"unknown palette role {role!r}; available roles are "
            f"{sorted(PALETTE)}"
        ) from exc


__all__ = ["apply_publication_style", "color_for", "PALETTE"]

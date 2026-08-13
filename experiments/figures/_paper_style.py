"""Paper-wide unified visualisation style.

Single source of truth for font, size, line width, palette, and role-to-colour
mapping across every figure in the manuscript. Every paper figure script must
import from this module:

    from _paper_style import apply_paper_style, PALETTE, ROLE_COLORS
    apply_paper_style()

Editing this file propagates the change to every figure on the next render.

Per nature-figure skill SKILL.md and references:
- Wong / Okabe-Ito CVD-safe palette
- Arial sans-serif stack with editable SVG text (svg.fonttype = 'none')
- Top + right spines OFF, frameless legend
- Font size hierarchy targeted at single-column 89 mm and double-column 183 mm
"""
from __future__ import annotations
from typing import Tuple
import matplotlib as mpl
import matplotlib.pyplot as plt

# ── UNIFIED Wong / Okabe-Ito CVD-safe palette ────────────────────────────
PALETTE = {
    'blue':         '#0072B2',   # method 1 / Clements / FAB hero
    'orange':       '#E69F00',   # method 2 / MM (moment-matched isotropic)
    'vermilion':    '#D55E00',   # method 3 / NO (weakly informative) / PIN / Cheng 2020 ref
    'green':        '#009E73',   # method 4 / Reck / Bandyopadhyay 2024 ref
    'purple':       '#CC79A7',   # method 5 / MRR
    'skyblue':      '#56B4E9',   # secondary / theory line
    'yellow':       '#F0E442',   # avoid solo; use only against dark
    'black':        '#000000',   # oracle / theory
    'grey':         '#999999',   # drifted / reference
    'neutral_mid':  '#666666',
    'neutral_dark': '#1A1A1A',
    'band_light_blue': '#E8F2F9',  # group-aniso background band
    'band_light_grey': '#F4F4F4',  # group-iso background band
}

# ── Role-to-colour map (semantic; cross-figure consistent) ───────────────
ROLE_COLORS = {
    # Calibration priors
    'FAB':            PALETTE['blue'],
    'Weak':           PALETTE['orange'],     # legacy alias for MM
    'No prior':       PALETTE['vermilion'],  # legacy alias for NO
    'MM':             PALETTE['orange'],     # moment-matched isotropic prior
    'WEAK':             PALETTE['vermilion'],  # weakly informative isotropic prior
    'oracle':         PALETTE['black'],
    'drifted':        PALETTE['grey'],
    'theory':         PALETTE['black'],
    # Architectures
    'Clements':       PALETTE['blue'],
    'Reck':           PALETTE['green'],
    'MRR':            PALETTE['purple'],
    'PIN':            PALETTE['vermilion'],
    # Published Si-photonic references
    'Milanizadeh 2019':   PALETTE['neutral_mid'],
    'Cheng 2020':         PALETTE['vermilion'],
    'Bandyopadhyay 2024': PALETTE['green'],
}

# ── Line-style conventions ───────────────────────────────────────────────
LINE_STYLES = {
    'oracle':           dict(color=PALETTE['black'],   ls='--', lw=1.4, alpha=0.85),
    'drifted':          dict(color=PALETTE['grey'],    ls=':',  lw=1.4, alpha=0.85),
    'theory':           dict(color=PALETTE['black'],   ls='--', lw=1.0, alpha=0.7),
    'hero':             dict(lw=2.5, alpha=1.0),                 # method line, color set per-figure
    'baseline':         dict(lw=2.0, alpha=0.95),
    'reference':        dict(lw=1.4, alpha=0.85),
    'per_seed_trace':   dict(lw=0.7, alpha=0.18),
}

# ── Figure-size presets (Nature column-width compliant) ──────────────────
FIG_SIZES = {
    'single_compact':   (3.5, 2.6),    # 89 × 66 mm
    'single':           (3.5, 3.5),    # 89 × 89 mm
    'single_tall':      (3.5, 5.0),    # 89 × 127 mm
    'wide_short':       (7.2, 2.4),    # 183 × 61 mm — 3-panel horizontal
    'wide':             (7.2, 4.0),    # 183 × 102 mm — 3-panel taller
    'wide_tall':        (7.2, 5.4),    # 183 × 137 mm — 2-row 3-col
    'wide_very_tall':   (7.2, 9.0),    # 183 × 229 mm — 4-row composite
    'double_short':     (7.2, 3.2),    # 183 × 81 mm — bar / scatter
}


def apply_paper_style(font_size: int = 9) -> None:
    """Apply the unified Nature-style rcParams.

    Call once at the top of every paper figure script, before creating any
    figure. Default font_size=9 matches Nature reduction-to-final-size
    (figures rendered to fit 89 mm or 183 mm column, so labels at the
    rendered size end up 8–10 pt).

    Parameters
    ----------
    font_size : int
        Base font size in points; tick labels scale accordingly.
    """
    # Editable SVG text (mandatory)
    plt.rcParams['font.family']      = 'sans-serif'
    plt.rcParams['font.sans-serif']  = ['Arial', 'DejaVu Sans', 'Liberation Sans']
    plt.rcParams['svg.fonttype']     = 'none'
    plt.rcParams['pdf.fonttype']     = 42
    plt.rcParams['ps.fonttype']      = 42

    # Font sizes (paper-wide hierarchy)
    plt.rcParams['font.size']         = font_size
    plt.rcParams['axes.titlesize']    = font_size + 1.0   # panel title
    plt.rcParams['axes.labelsize']    = font_size + 1.0   # axis label
    plt.rcParams['xtick.labelsize']   = font_size - 0.5
    plt.rcParams['ytick.labelsize']   = font_size - 0.5
    plt.rcParams['legend.fontsize']   = font_size - 0.5
    plt.rcParams['figure.titlesize']  = font_size + 2.0   # suptitle

    # Line widths
    plt.rcParams['axes.linewidth']    = 1.0
    plt.rcParams['lines.linewidth']   = 1.5
    plt.rcParams['lines.markersize']  = 6
    plt.rcParams['xtick.major.width'] = 1.0
    plt.rcParams['ytick.major.width'] = 1.0
    plt.rcParams['xtick.minor.width'] = 0.7
    plt.rcParams['ytick.minor.width'] = 0.7
    plt.rcParams['xtick.major.size']  = 3.5
    plt.rcParams['ytick.major.size']  = 3.5

    # Spine + legend
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.spines.top']   = False
    plt.rcParams['legend.frameon']    = False

    # Hatch line width (for MNIST-vs-Fashion encoding)
    plt.rcParams['hatch.linewidth']   = 0.7

    # No automatic grid; explicit per-axes when needed
    plt.rcParams['axes.grid']         = False

    # Tight layout default
    plt.rcParams['figure.constrained_layout.use'] = False
    plt.rcParams['figure.dpi']                    = 100
    plt.rcParams['savefig.dpi']                   = 300
    plt.rcParams['savefig.bbox']                  = 'tight'


def set_panel_label(ax, letter: str, *, x: float = -0.20, y: float = 1.10,
                    fontsize: int = 12) -> None:
    """Place a bold lowercase panel label (a, b, c, ...) at the top-left
    of an axes via transAxes coordinates.

    Default offset (x=-0.20, y=1.10) sits clearly in the top-left margin of
    the axes box, outside the data area but above the axis label.
    """
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=fontsize, fontweight='bold',
            va='top', ha='left')


def standard_legend(fig, handles, labels, *, ncol: int | None = None,
                    y: float = 0.94, fontsize: int | None = None,
                    handlelength: float = 1.6, columnspacing: float = 1.4) -> None:
    """Place a single shared figure-level legend below the suptitle.

    Per nature-figure SKILL.md "Mandatory layout rules":
    - Always horizontal strip just below the title.
    - Single row when entries fit; if not, ncol must still be ≤ 6.
    - Frameless, never inside the data axes.
    """
    if ncol is None:
        ncol = max(1, min(len(handles), 6))
    if fontsize is None:
        fontsize = plt.rcParams['legend.fontsize']
    fig.legend(handles, labels,
               loc='upper center', bbox_to_anchor=(0.5, y),
               ncol=ncol, fontsize=fontsize, frameon=False,
               handlelength=handlelength, columnspacing=columnspacing)


def save_figure(fig, out_path_no_ext: str, *,
                formats: Tuple[str, ...] = ('svg', 'png'),
                dpi: int = 300, close: bool = True) -> None:
    """Standardised save: SVG primary (editable) + PNG raster preview."""
    from pathlib import Path
    p = Path(out_path_no_ext)
    p.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        out = p.with_suffix(f'.{fmt}')
        if fmt == 'png':
            fig.savefig(out, dpi=dpi, bbox_inches='tight')
        else:
            fig.savefig(out, bbox_inches='tight')
        print(f'saved {out}')
    if close:
        plt.close(fig)

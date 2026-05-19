#!/usr/bin/env python3
"""Mechanism — FAB block-anisotropy alignment with the unidentified subspace
predicts the FAB-MM gap.

Visualisation: horizontal grouped bar chart over the 8-cell evidence grid.
Bars grouped by FAB-anisotropy class with a coloured background band per group.
MNIST cells are hatched (NOT alpha-faded) so that all bar colours stay fully
saturated regardless of dataset.

Output: experiments/figures/section23_rank_vs_fabweak_correlation.{svg,png}
"""
from __future__ import annotations
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

# ── Import paper-wide unified style ──────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from _paper_style import (
    apply_paper_style, PALETTE, ROLE_COLORS, FIG_SIZES,
    set_panel_label, standard_legend, save_figure,
)
apply_paper_style(font_size=9)

POINTS = [
    # (arch_short, dataset, FAB-MM Δ in raw acc points at w=49, n_paired, fab_anisotropic)
    # Refreshed 2026-05-17 from strict n=12 alignment across all 8 class cells.
    ("Clem", "Fashion", +0.293, 12, True),
    ("Clem", "MNIST",   +0.190, 12, True),
    ("Reck", "Fashion", +0.125, 12, True),
    ("Reck", "MNIST",   +0.239, 12, True),
    ("MRR",  "Fashion", -0.021, 12, False),
    ("MRR",  "MNIST",   -0.006, 12, False),
    ("PIN",  "Fashion", -0.024, 12, False),
    ("PIN",  "MNIST",   +0.018, 12, False),
]
ARCH_FULL = {
    "Clem": "Clements 16-mode",
    "Reck": "Reck 16-mode",
    "MRR":  "MRR signed-hybrid",
    "PIN":  "PIN 4-class",
}
ARCH_COLOR = {
    "Clem": PALETTE['blue'],
    "Reck": PALETTE['green'],
    "MRR":  PALETTE['purple'],
    "PIN":  PALETTE['vermilion'],
}

aniso = sorted([p for p in POINTS if p[4]], key=lambda p: -p[2])
iso   = sorted([p for p in POINTS if not p[4]], key=lambda p: -p[2])
aniso_d = np.array([p[2] for p in aniso])
iso_d   = np.array([p[2] for p in iso])
aniso_mean = aniso_d.mean()
aniso_ci   = 1.96 * aniso_d.std(ddof=1) / math.sqrt(len(aniso_d))
iso_mean   = iso_d.mean()
iso_ci     = 1.96 * iso_d.std(ddof=1) / math.sqrt(len(iso_d))
t, p_t     = stats.ttest_ind(aniso_d, iso_d, equal_var=False)
cohen_d    = (aniso_mean - iso_mean) / np.sqrt((aniso_d.var(ddof=1) + iso_d.var(ddof=1)) / 2)

# ── Compose figure ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8.0, 4.8))

n_aniso, n_iso = len(aniso), len(iso)
bar_h = 0.72
gap   = 1.2
y_aniso = np.arange(n_aniso, 0, -1) + n_iso + gap
y_iso   = np.arange(n_iso,   0, -1)

# Group background bands (very pale, only x>0 side for aniso, full range for iso)
ax.axhspan(min(y_aniso) - 0.6, max(y_aniso) + 0.6,
           facecolor=PALETTE['band_light_blue'], alpha=0.55, zorder=0)
ax.axhspan(min(y_iso) - 0.6, max(y_iso) + 0.6,
           facecolor=PALETTE['band_light_grey'], alpha=0.65, zorder=0)

def _draw_bars(y_positions, cells):
    for y, p in zip(y_positions, cells):
        color = ARCH_COLOR[p[0]]
        is_mnist = (p[1] == 'MNIST')
        bar_kwargs = dict(height=bar_h, color=color,
                          edgecolor=PALETTE['neutral_dark'], linewidth=1.2,
                          zorder=3)
        if is_mnist:
            # Hatch pattern + slightly transparent fill so hatch shows through
            bar_kwargs.update(hatch='///', alpha=1.0)
        ax.barh(y, p[2], **bar_kwargs)
        # Numeric label — positioned outside the bar end, in white space.
        # Larger offset prevents overlap with the dotted group-mean line
        # which sits at the group's mean Δ.
        offset = 0.014 if p[2] >= 0 else -0.014
        ha     = 'left' if p[2] >= 0 else 'right'
        ax.text(p[2] + offset, y, f'{p[2]*100:+.1f} pp',
                va='center', ha=ha,
                fontsize=9.0, color=PALETTE['neutral_dark'])

_draw_bars(y_aniso, aniso)
_draw_bars(y_iso, iso)

# Y-tick labels: short, readable
all_y = list(y_aniso) + list(y_iso)
all_lab = [f'{p[0]} · {p[1]}  (n={p[3]})' for p in (aniso + iso)]
ax.set_yticks(all_y)
ax.set_yticklabels(all_lab, fontsize=10)

# Group separator + zero line
sep_y = (min(y_aniso) + max(y_iso)) / 2.0
ax.axhline(sep_y, color=PALETTE['neutral_mid'], lw=1.0, ls='-', alpha=0.45, zorder=1)
ax.axvline(0, color='k', lw=1.0, alpha=0.6, zorder=1)

# Group mean lines (vertical dotted, contained within each group, NOT through bars)
ax.plot([aniso_mean, aniso_mean],
        [min(y_aniso) - 0.55, max(y_aniso) + 0.55],
        color=PALETTE['blue'], lw=1.8, ls=':', zorder=4)
ax.plot([iso_mean, iso_mean],
        [min(y_iso) - 0.55, max(y_iso) + 0.55],
        color=PALETTE['neutral_mid'], lw=1.8, ls=':', zorder=4)

# Group-mean numerical values are reported in the figure subtitle (below)
# alongside the Welch-t result, NOT as in-plot text annotations.
# The dotted vertical lines visually anchor the means; the subtitle gives
# the numbers without ever overlapping bars or the group-separator line.

# Group banners (right side, with colored background)
ax_x_max = 0.34
banner_x_left = 1.005
def _banner(y_mid, text, color, bg):
    ax.text(banner_x_left, y_mid, text,
            transform=ax.get_yaxis_transform(),
            va='center', ha='left', fontsize=10.5,
            color=color, fontweight='bold',
            bbox=dict(facecolor=bg, edgecolor=color, linewidth=1.2,
                      boxstyle='round,pad=0.3'))
_banner(np.mean(y_aniso),
        'anisotropic\nFAB\n($\\sigma_\\theta\\!\\ll\\!\\sigma_\\varphi$)',
        PALETTE['blue'], '#E8F2F9')
_banner(np.mean(y_iso),
        'isotropic\nFAB\n(matched-block)',
        PALETTE['neutral_mid'], '#EAEAEA')

# (Welch t result rendered as in-axes subtitle below — keeps numerical
# annotations OUT of the data area without duplicating the LaTeX caption.)

ax.set_xlabel(r'FAB$-$MM  cal accuracy gap at $w_\mathrm{end}$  (pp)', fontsize=11)
ax.set_xlim(-0.08, 0.36)
ax.set_xticks([-0.05, 0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
ax.set_xticklabels(['-5', '0', '5', '10', '15', '20', '25', '30'])
ax.spines['bottom'].set_linewidth(1.4)
ax.spines['left'].set_linewidth(1.4)
ax.tick_params(axis='x', labelsize=10)

# Welch t + group means as a small inset annotation above the plotting axes.
# This is statistical metadata (p-value, effect size); the formal figure
# title lives in the LaTeX caption.
# Legend — single row at top of figure
arch_handles = [mpatches.Patch(facecolor=ARCH_COLOR[a],
                                edgecolor=PALETTE['neutral_dark'],
                                linewidth=1.0, label=ARCH_FULL[a])
                for a in ['Clem', 'Reck', 'MRR', 'PIN']]
# Dataset encoding: solid vs hatched (using a neutral grey demo patch)
ds_handles = [
    mpatches.Patch(facecolor=PALETTE['neutral_mid'],
                   edgecolor=PALETTE['neutral_dark'],
                   linewidth=1.0, label='Fashion-MNIST'),
    mpatches.Patch(facecolor=PALETTE['neutral_mid'],
                   edgecolor=PALETTE['neutral_dark'],
                   linewidth=1.0, hatch='///', label='MNIST'),
]
fig.legend(handles=arch_handles + ds_handles,
           loc='upper center', bbox_to_anchor=(0.5, 1.00),
           ncol=6, fontsize=8.5, frameon=False, handlelength=1.6, columnspacing=1.4,
           handleheight=1.5)

# Welch t + group means as a small inset annotation BELOW the legend, with
# explicit vertical gap so the two text blocks don't visually collide.
fig.text(0.5, 0.92,
         f'aniso mean +{aniso_mean*100:.1f} $\\pm$ {aniso_ci*100:.1f} pp  vs  '
         f'iso mean ${iso_mean*100:+.1f}\\pm$ {iso_ci*100:.1f} pp    '
         f'(Welch $t$ $p = {p_t:.3f}$, Cohen $d = {cohen_d:+.2f}$)',
         ha='center', va='top', fontsize=9.5, color=PALETTE['neutral_dark'],
         fontstyle='italic')

plt.tight_layout(pad=1.2, rect=[0, 0, 0.83, 0.88])

out_dir = Path('experiments/figures')
out_dir.mkdir(parents=True, exist_ok=True)
out_svg = out_dir / 'section23_rank_vs_fabweak_correlation.svg'
out_png = out_dir / 'section23_rank_vs_fabweak_correlation.png'
plt.savefig(out_svg, bbox_inches='tight')
plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f'saved {out_svg}')
print(f'saved {out_png}')

print()
print(f'Anisotropic-FAB (n={len(aniso)}): mean Δ = {aniso_mean:+.3f} ± {aniso_ci:.3f}')
print(f'Isotropic-FAB   (n={len(iso)}): mean Δ = {iso_mean:+.3f} ± {iso_ci:.3f}')
print(f'Welch t-test p = {p_t:.4f}, Cohen d = {cohen_d:+.2f}')

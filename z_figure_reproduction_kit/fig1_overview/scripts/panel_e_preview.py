"""Panel e -- result preview, full-width bar strip.

Per `docs/fig1_design/04_panel_e_preview.md`. Visual modality picked to be
*different* from Fig 4's hero (which uses a dumbbell): horizontal bars for
FAB recovery only, with a small NO-position marker overlaid at the same y
to keep the FAB-vs-NO comparison legible without re-using the dumbbell
shape. Sorted by FAB descending. The figure says "FAB closes the gap on
the top half of cells; the rank-anisotropy mechanism predicts the
boundary".

Reuses :func:`section23_unified_recovery_hybrid._terminal_summary` so the
numbers in panel e are byte-identical to Fig 4.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))     # so we can import the hybrid loader
from _common import FIG1_PALETTE, OUT_DIR, apply_fig1_style  # noqa: E402

from section23_unified_recovery_hybrid import (   # noqa: E402
    _cell_data, _terminal_summary, ARCHES, TASKS,
)


def _load_summary(dataset: str = "fashion") -> list[dict]:
    cells: dict[tuple[str, str], dict] = {}
    for arch in ARCHES:
        for task in TASKS:
            d = _cell_data(arch, task, dataset)
            if d is not None:
                cells[(arch, task)] = d
    return sorted(_terminal_summary(cells),
                  key=lambda r: r["fab_mean"], reverse=True)


def _draw_preview(ax: plt.Axes, summary: list[dict]) -> None:
    P = FIG1_PALETTE
    n = len(summary)
    y = np.arange(n)
    bar_h = 0.62

    fab_x = np.array([r["fab_mean"] for r in summary])
    fab_e = np.array([r["fab_sd"]   for r in summary])
    no_x  = np.array([r["no_mean"]  for r in summary])

    # FAB horizontal bars -- the dominant visual element.
    ax.barh(y, fab_x, height=bar_h, xerr=fab_e,
            color=P["fab"], edgecolor="black", linewidth=0.5,
            error_kw=dict(lw=0.8, capthick=0.8, ecolor="#272727",
                          capsize=2),
            zorder=2, label="FAB recovery")

    # NO marker: small grey diamond at the same y, encoding the
    # unstructured-baseline value without redrawing a full bar.
    ax.scatter(no_x, y, marker="D", color=P["no"], s=22,
               edgecolors="white", linewidths=0.5, zorder=4,
               label="WEAK (weakly informative)")

    # Mid-bar value annotations (placed AT the right end of each bar's
    # error bar, never inside).
    for i, (fab, sd) in enumerate(zip(fab_x, fab_e)):
        ax.text(fab + sd + 0.025, y[i], f"{fab:+.2f}",
                ha="left", va="center", fontsize=7.5,
                fontweight="bold", color=P["fab"])

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in summary], fontsize=8)
    ax.invert_yaxis()
    # Reference vertical lines (light, behind the bars)
    ax.axvline(0, color="#BABABA", lw=0.6, zorder=0)
    ax.axvline(1, color=P["oracle"], lw=0.6, ls=":", zorder=0,
               alpha=0.55)
    # Visual divider between top-4 (rank-anisotropy benefits) and bottom-4
    # (mechanism predicts no advantage). Drawn at y = 3.5 between rows 3
    # and 4 of an 8-row plot.
    ax.axhline(3.5, color="#888888", lw=0.6, ls="--", alpha=0.6, zorder=1)

    ax.set_xlim(-0.10, 1.25)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel(r"recovery ratio  $r$  at  $w=49$",
                  fontsize=8.5, labelpad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def render_panel_e(ax: plt.Axes, dataset: str = "fashion") -> None:
    summary = _load_summary(dataset)
    _draw_preview(ax, summary)


def main() -> None:
    apply_fig1_style()
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    render_panel_e(ax, dataset="fashion")
    ax.set_title("e   Result preview: terminal recovery on Fashion-MNIST",
                 loc="left", fontsize=10, pad=6)

    # Bottom legend (out of the data envelope, no occlusion risk).
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32),
              ncol=2, frameon=False, fontsize=8)

    out = OUT_DIR / "fig1_panel_e"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".pdf", bbox_inches="tight")
    fig.savefig(str(out) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}.pdf + .png")


if __name__ == "__main__":
    main()

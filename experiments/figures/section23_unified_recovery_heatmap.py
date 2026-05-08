"""Heatmap reformulation of the §2.3 cross-architecture recovery figure.

Reuses :mod:`section23_unified_recovery` for data loading -- this script only
re-projects the same per-cell, per-window time series into a heatmap layout so
the FAB advantage across the 8-cell architecture x task matrix is legible at a
single glance instead of requiring eye-tracking across an 8-panel line-plot
grid.

Two heatmaps are stacked, sharing the same x-axis (window 0..49):

    Top:    FAB recovery ratio  r_FAB(w) = (cal_FAB(w) - drifted(w)) /
                                            (oracle - drifted(w))
            -- 8 rows (Clem/Reck/MRR/PIN x class/recon) x 50 columns
            -- sequential blue colormap, 0..1 (clipped at 1.05 / -0.2)

    Bottom: FAB-vs-NO advantage  Delta(w) = r_FAB(w) - r_NO(w)
            -- same shape, diverging colormap centered at 0
            -- positive (orange) = FAB beats unstructured prior

Output:
    z_paper_writing/figures/section23_recovery_heatmap_fashion.{pdf,png}
    z_paper_writing/figures/section23_recovery_heatmap_mnist.{pdf,png}

The figure complements (rather than replaces) the line-plot grid: the line
plot retains the per-window uncertainty bands, while this heatmap surfaces the
"where does FAB win and by how much" structure that is buried in the line
plot's small inter-curve gaps.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Reuse the existing data loaders verbatim.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
from section23_unified_recovery import CONFIG, _load_arm  # noqa: E402
from src.viz import apply_publication_style  # noqa: E402

# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------
ARCHES = ("clem", "reck", "mrr", "pin")
TASKS = ("class", "recon")
ARCH_LABEL = {"clem": "Clements", "reck": "Reck", "mrr": "MRR", "pin": "PIN"}
TASK_LABEL = {"class": "Class.", "recon": "Recon."}

W_TOTAL = 50  # canonical horizon


def _row_labels() -> list[str]:
    return [f"{ARCH_LABEL[a]} · {TASK_LABEL[t]}"
            for a in ARCHES for t in TASKS]


# ----------------------------------------------------------------------------
# Per-cell recovery
# ----------------------------------------------------------------------------


def _recovery_per_window(
    cells: Iterable[str], dataset: str
) -> dict[str, np.ndarray]:
    """Return per-cell per-window paired-mean recovery ratio for FAB and NO.

    Shapes:
        out['fab'] -> (n_cells, W_TOTAL)
        out['npr'] -> (n_cells, W_TOTAL)
    Cells where the data is missing or short are padded with NaN.
    """
    fab_grid = np.full((len(ARCHES) * len(TASKS), W_TOTAL), np.nan)
    npr_grid = np.full_like(fab_grid, np.nan)

    for i, arch in enumerate(ARCHES):
        for j, task in enumerate(TASKS):
            row = i * len(TASKS) + j
            key = (arch, task, dataset)
            if key not in CONFIG:
                continue
            cfg = CONFIG[key]
            metric = cfg["metric"]
            schema = cfg["schema"]

            try:
                d_fab = _load_arm(cfg["fab"], metric, schema)
                d_npr = _load_arm(cfg["npr"], metric, schema)
            except Exception:
                continue
            if not d_fab or not d_npr:
                continue

            # Use minimum window count across arms; truncate to W_TOTAL.
            cal_f, unc_f, ora_f = d_fab["cal"], d_fab["unc"], d_fab["ora"]
            cal_n, unc_n, ora_n = d_npr["cal"], d_npr["unc"], d_npr["ora"]
            if min(cal_f.shape[0], cal_n.shape[0]) == 0:
                continue
            W = min(cal_f.shape[1], cal_n.shape[1], W_TOTAL)

            def _ratio(cal, unc, ora):
                # Per-seed recovery ratio, then mean across seeds at each window.
                eps = 1e-12
                denom = np.where(np.abs(ora - unc) < eps, np.nan, ora - unc)
                rec = (cal - unc) / denom
                return np.nanmean(rec, axis=0)

            r_f = _ratio(cal_f[:, :W], unc_f[:, :W], ora_f[:, :W])
            r_n = _ratio(cal_n[:, :W], unc_n[:, :W], ora_n[:, :W])

            # Clip to [-0.2, 1.2] for display sanity (the underlying data is
            # already bounded, but a denominator collapse on near-zero gaps
            # can produce extreme outliers).
            fab_grid[row, :W] = np.clip(r_f, -0.2, 1.2)
            npr_grid[row, :W] = np.clip(r_n, -0.2, 1.2)

    return {"fab": fab_grid, "npr": npr_grid}


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------


def _draw_heatmap_pair(dataset: str, out_path: Path) -> None:
    apply_publication_style("paper")
    mpl.rcParams.update({
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
    })

    grids = _recovery_per_window(
        cells=[(a, t) for a in ARCHES for t in TASKS],
        dataset=dataset,
    )
    fab = grids["fab"]
    delta = grids["fab"] - grids["npr"]

    n_rows = fab.shape[0]
    fig, axes = plt.subplots(
        2, 1, figsize=(10.5, 4.6), sharex=True,
        gridspec_kw={"hspace": 0.18},
    )

    # ----- Top heatmap: FAB recovery -----
    ax_top = axes[0]
    im_top = ax_top.imshow(
        fab, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0,
        interpolation="nearest", origin="upper",
    )
    ax_top.set_yticks(range(n_rows))
    ax_top.set_yticklabels(_row_labels())
    ax_top.set_title(
        "a   FAB recovery ratio  $r(w) = (\\mathrm{cal} - \\mathrm{drifted})"
        " / (\\mathrm{oracle} - \\mathrm{drifted})$",
        loc="left", fontweight="bold",
    )
    cb_top = fig.colorbar(im_top, ax=ax_top, fraction=0.025, pad=0.012)
    cb_top.set_label("recovery ratio $r$")
    cb_top.ax.tick_params(labelsize=7)

    # Overlay numeric annotation at terminal window (w=W_TOTAL-1) so the
    # rightmost column carries a quantitative summary.
    for row in range(n_rows):
        v = fab[row, -1]
        if np.isnan(v):
            continue
        ax_top.text(
            W_TOTAL - 0.3, row, f"{v:+.2f}",
            va="center", ha="left", fontsize=7,
            color="black" if v < 0.55 else "white",
        )

    # ----- Bottom heatmap: FAB-vs-NO advantage -----
    ax_bot = axes[1]
    vmax = float(np.nanmax(np.abs(delta))) or 1.0
    vmax = min(vmax, 1.0)  # cap so the colormap stays interpretable
    im_bot = ax_bot.imshow(
        delta, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        interpolation="nearest", origin="upper",
    )
    ax_bot.set_yticks(range(n_rows))
    ax_bot.set_yticklabels(_row_labels())
    ax_bot.set_xlabel("deployment window $w$")
    ax_bot.set_title(
        "b   FAB advantage over weakly-informative prior  "
        "$\\Delta(w) = r_\\mathrm{FAB}(w) - r_\\mathrm{NO}(w)$",
        loc="left", fontweight="bold",
    )
    cb_bot = fig.colorbar(im_bot, ax=ax_bot, fraction=0.025, pad=0.012)
    cb_bot.set_label("$\\Delta r$")
    cb_bot.ax.tick_params(labelsize=7)

    for row in range(n_rows):
        v = delta[row, -1]
        if np.isnan(v):
            continue
        ax_bot.text(
            W_TOTAL - 0.3, row, f"{v:+.2f}",
            va="center", ha="left", fontsize=7,
            color="black" if abs(v) < 0.4 else "white",
        )

    # x-ticks every 10 windows
    for ax in axes:
        ax.set_xticks(np.arange(0, W_TOTAL, 10))
        ax.set_xticklabels([f"{w}" for w in range(0, W_TOTAL, 10)])
        # Light row separators.
        for r in range(1, n_rows):
            ax.axhline(r - 0.5, color="white", lw=0.6, alpha=0.7)

    fig.suptitle(
        f"Cross-architecture deployment recovery on "
        f"{'Fashion-MNIST' if dataset == 'fashion' else 'MNIST'}: "
        f"per-window matrix",
        fontsize=11, fontweight="bold", y=1.02,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path) + ".pdf", bbox_inches="tight")
    fig.savefig(str(out_path) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}.pdf + .png")


def main() -> None:
    fig_dir = HERE.parent.parent / "z_paper_writing" / "figures"
    _draw_heatmap_pair("fashion", fig_dir / "section23_recovery_heatmap_fashion")
    _draw_heatmap_pair("mnist", fig_dir / "section23_recovery_heatmap_mnist")


if __name__ == "__main__":
    main()

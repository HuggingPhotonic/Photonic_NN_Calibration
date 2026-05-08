"""Hybrid hero-strip + detail-grid §2.3 cross-architecture recovery figure (v2).

Design changes from v1:

  * MM (moment-matched) prior re-introduced as a third arm. The §2 narrative
    treats FAB / MM / NO as three contrasts; the figure now shows all three.
  * Hero strip switched from paired horizontal bars to a *dumbbell* plot:
    each cell renders three coloured dots (FAB, MM, NO) on a single
    grey spine, sorted by FAB recovery descending. Far less ink than three
    separate bars, no risk of bar-edge collision, and the eye reads the
    spread between the three priors without effort.
  * Single shared legend placed in a top strip directly under the figure
    title, well above the data; the bottom row's "deployment window w" axis
    label can no longer collide with it.
  * Colour discipline: FAB = blue (proposed), MM = neutral grey (dataset-
    agnostic comparator), NO = deep red (unstructured baseline). No more
    arbitrary palette swaps inside the figure.
  * Detail grid: panel titles trimmed to architecture-only on the leftmost
    column ("Clements", "Reck", ...), with task labels on the column
    headers above the first row only. Y-axis labels appear only on the
    leftmost panels.

Reads:
    Same per-cell paths as `section23_unified_recovery.CONFIG`.

Writes:
    z_paper_writing/figures/section23_recovery_hybrid_fashion.{pdf,png}
    z_paper_writing/figures/section23_recovery_hybrid_mnist.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
from section23_unified_recovery import CONFIG, _load_arm  # noqa: E402
from src.viz import apply_publication_style, color_for  # noqa: E402

ARCHES = ("clem", "reck", "mrr", "pin")
TASKS = ("class", "recon")
ARCH_LABEL = {"clem": "Clements", "reck": "Reck", "mrr": "MRR", "pin": "PIN"}
TASK_LABEL = {"class": "Classification", "recon": "Reconstruction"}
W_TOTAL = 50

# ----------------------------------------------------------------------------
# Disciplined arm palette: FAB = proposed, MM = neutral comparator, NO =
# unstructured baseline. Oracle / drifted are reference styles only.
# ----------------------------------------------------------------------------
ARM_COLOR = {
    "fab":  "#0F4D92",   # deep blue, proposed
    "mm":   "#767676",   # medium grey, moment-matched comparator
    "no":   "#B64342",   # deep red, unstructured baseline
}
ARM_LABEL = {
    "fab":  "FAB (block-anisotropic prior)",
    "mm":   "MM (moment-matched isotropic)",
    "no":   "NO (weakly informative)",
}
ARM_MARKER = {"fab": "o", "mm": "s", "no": "v"}
ORACLE_COLOR = "#272727"
DRIFTED_COLOR = "#A8A8A8"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------


def _safe_recovery(cal: np.ndarray, unc: np.ndarray, ora: np.ndarray
                   ) -> np.ndarray:
    eps = 1e-12
    denom = np.where(np.abs(ora - unc) < eps, np.nan, ora - unc)
    return (cal - unc) / denom


def _cell_data(arch: str, task: str, dataset: str
               ) -> dict[str, dict[str, np.ndarray]] | None:
    key = (arch, task, dataset)
    if key not in CONFIG:
        return None
    cfg = CONFIG[key]
    out: dict[str, dict[str, np.ndarray]] = {}
    for arm_key, cfg_key in (("fab", "fab"), ("mm", "weak"), ("no", "npr")):
        try:
            d = _load_arm(cfg[cfg_key], cfg["metric"], cfg["schema"])
        except Exception:
            return None
        if not d or d["cal"].size == 0:
            return None
        out[arm_key] = d
    return out


def _terminal_summary(cells: dict[tuple[str, str], dict]) -> list[dict]:
    rows = []
    for (arch, task), data in cells.items():
        d_fab = data["fab"]; d_mm = data["mm"]; d_no = data["no"]
        W = min(d_fab["cal"].shape[1], d_mm["cal"].shape[1],
                d_no["cal"].shape[1], W_TOTAL)

        def _term(d):
            r = _safe_recovery(d["cal"][:, :W], d["unc"][:, :W],
                               d["ora"][:, :W])[:, -1]
            r = r[np.isfinite(r)]
            if r.size == 0:
                return float("nan"), 0.0
            return float(np.clip(np.mean(r), -0.2, 1.2)), float(np.std(r))

        fab_m, fab_s = _term(d_fab)
        mm_m,  mm_s  = _term(d_mm)
        no_m,  no_s  = _term(d_no)
        if any(np.isnan(v) for v in (fab_m, mm_m, no_m)):
            continue
        rows.append({
            "arch": arch, "task": task,
            "label": f"{ARCH_LABEL[arch]} · {TASK_LABEL[task][:5]}.",
            "fab_mean": fab_m, "fab_sd": fab_s,
            "mm_mean":  mm_m,  "mm_sd":  mm_s,
            "no_mean":  no_m,  "no_sd":  no_s,
        })
    return rows


# ----------------------------------------------------------------------------
# Hero strip: dumbbell plot
# ----------------------------------------------------------------------------


def _draw_hero_dumbbell(ax, summary: list[dict]) -> None:
    """One row per cell; spine + 3 dots (FAB / MM / NO).

    Sort: FAB descending. Cell labels on the left (y-tick), FAB numeric
    annotation on the right of each row (the headline number). MM and NO
    have no inline annotation -- their values are read from x-axis position.
    """
    summary = sorted(summary, key=lambda r: r["fab_mean"], reverse=True)
    n = len(summary)
    y = np.arange(n)

    # Spine: horizontal grey line from min to max arm value per cell.
    # Drawn slightly thicker so the dumbbell reads as a continuous shape
    # at the new compressed row spacing.
    for i, r in enumerate(summary):
        xs = [r["no_mean"], r["mm_mean"], r["fab_mean"]]
        ax.plot([min(xs), max(xs)], [y[i], y[i]],
                color="#D0D0D0", lw=2.6, zorder=1, solid_capstyle="round")

    # Dots: one per arm.
    fab_x = [r["fab_mean"] for r in summary]
    mm_x  = [r["mm_mean"]  for r in summary]
    no_x  = [r["no_mean"]  for r in summary]
    fab_e = [r["fab_sd"]   for r in summary]
    mm_e  = [r["mm_sd"]    for r in summary]
    no_e  = [r["no_sd"]    for r in summary]

    ax.errorbar(no_x,  y, xerr=no_e,  fmt=ARM_MARKER["no"],  color=ARM_COLOR["no"],
                ms=7, mec="white", mew=0.7, capsize=2.5, elinewidth=0.9,
                zorder=2)
    ax.errorbar(mm_x,  y, xerr=mm_e,  fmt=ARM_MARKER["mm"],  color=ARM_COLOR["mm"],
                ms=7, mec="white", mew=0.7, capsize=2.5, elinewidth=0.9,
                zorder=2)
    ax.errorbar(fab_x, y, xerr=fab_e, fmt=ARM_MARKER["fab"], color=ARM_COLOR["fab"],
                ms=9, mec="white", mew=0.7, capsize=2.5, elinewidth=0.9,
                zorder=3)

    # Numeric annotation: only the FAB value (the headline).  Placed strictly
    # to the right of the rightmost arm + its error bar, never inside the
    # spine.
    pad = 0.025
    for i, r in enumerate(summary):
        rightmost = max(r["fab_mean"] + r["fab_sd"],
                        r["mm_mean"]  + r["mm_sd"],
                        r["no_mean"]  + r["no_sd"])
        ax.text(rightmost + pad, y[i],
                f"{r['fab_mean']:+.2f}",
                ha="left", va="center", fontsize=8.0,
                color=ARM_COLOR["fab"], fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in summary], fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color="#BABABA", lw=0.6, zorder=0)
    ax.axvline(1, color=ORACLE_COLOR, lw=0.6, ls=":", zorder=0,
               alpha=0.55)
    ax.set_xlim(-0.15, 1.30)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel(r"recovery ratio  $r$  at  $w=49$",
                  fontsize=9, labelpad=6)
    ax.tick_params(axis="x", labelsize=8)
    # Tight x-tick alignment with reference markers; "oracle" / "no
    # improvement" are explained in the legend, not annotated on the axis.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ----------------------------------------------------------------------------
# Detail grid
# ----------------------------------------------------------------------------


def _draw_detail_grid(grid_axes,
                      cells: dict[tuple[str, str], dict],
                      dataset: str) -> None:
    """4x2 small line plots; only one Y-axis label per column."""
    for i, arch in enumerate(ARCHES):
        for j, task in enumerate(TASKS):
            ax = grid_axes[i, j]
            data = cells.get((arch, task))
            if data is None:
                ax.set_axis_off()
                continue
            d_fab = data["fab"]; d_mm = data["mm"]; d_no = data["no"]
            W = min(d_fab["cal"].shape[1], d_mm["cal"].shape[1],
                    d_no["cal"].shape[1], W_TOTAL)
            w_axis = np.arange(W)

            ora_m = np.nanmean(d_fab["ora"][:, :W], 0)
            unc_m = np.nanmean(d_fab["unc"][:, :W], 0)
            fab_m  = np.nanmean(d_fab["cal"][:, :W], 0)
            fab_sd = np.nanstd(d_fab["cal"][:, :W], 0)
            mm_m   = np.nanmean(d_mm["cal"][:, :W], 0)
            mm_sd  = np.nanstd(d_mm["cal"][:, :W], 0)
            no_m   = np.nanmean(d_no["cal"][:, :W], 0)
            no_sd  = np.nanstd(d_no["cal"][:, :W], 0)

            # Reference lines (zorder behind arms).
            ax.plot(w_axis, ora_m, color=ORACLE_COLOR,
                    lw=1.0, ls="--", zorder=1.0)
            ax.plot(w_axis, unc_m, color=DRIFTED_COLOR,
                    lw=0.9, ls=":", zorder=1.0)

            # All three arms get a shaded SD band so the uncertainty
            # visualisation is symmetric. NO and MM use a lower alpha so
            # FAB stays visually dominant.
            ax.fill_between(w_axis, no_m - no_sd, no_m + no_sd,
                            color=ARM_COLOR["no"], alpha=0.10, lw=0,
                            zorder=1.5)
            ax.fill_between(w_axis, mm_m - mm_sd, mm_m + mm_sd,
                            color=ARM_COLOR["mm"], alpha=0.12, lw=0,
                            zorder=1.7)
            ax.fill_between(w_axis, fab_m - fab_sd, fab_m + fab_sd,
                            color=ARM_COLOR["fab"], alpha=0.18, lw=0,
                            zorder=1.9)

            # Arm mean lines on top of their bands.
            ax.plot(w_axis, no_m, color=ARM_COLOR["no"],
                    lw=1.1, alpha=0.95, zorder=2.5)
            ax.plot(w_axis, mm_m, color=ARM_COLOR["mm"],
                    lw=1.1, alpha=0.95, zorder=2.7)
            ax.plot(w_axis, fab_m, color=ARM_COLOR["fab"],
                    lw=1.6, zorder=3.5)

            # Tighten y-limits to actual envelope (oracle, drifted, all three
            # arms +/- their bands), with 5% padding only.
            stack = np.concatenate([
                ora_m, unc_m,
                fab_m - fab_sd, fab_m + fab_sd,
                mm_m  - mm_sd,  mm_m  + mm_sd,
                no_m  - no_sd,  no_m  + no_sd,
            ])
            stack = stack[np.isfinite(stack)]
            if stack.size:
                lo, hi = float(stack.min()), float(stack.max())
                pad = max(0.02, 0.05 * (hi - lo))
                ax.set_ylim(lo - pad, hi + pad)

            ax.set_xlim(0, W - 1)
            ax.set_xticks([0, 25, 49])
            ax.tick_params(labelsize=7, pad=2)

            # Architecture label only on leftmost column, in the panel's
            # upper-left margin (figure-coord text, no overlap with data).
            if j == 0:
                ax.text(-0.22, 0.5, ARCH_LABEL[arch],
                        transform=ax.transAxes,
                        fontsize=9, fontweight="bold",
                        ha="right", va="center")
            # Task labels only on the topmost row. The panel letter "b" is
            # folded into the leftmost column header so the grid carries its
            # own panel identifier without a separate strip.
            if i == 0:
                if j == 0:
                    title_text = "b   Classification"
                else:
                    title_text = TASK_LABEL[task]
                ax.set_title(title_text,
                             loc="center", fontsize=10, fontweight="bold",
                             pad=6, color="#272727")
            # x-axis label only on bottom row.
            if i == len(ARCHES) - 1:
                ax.set_xlabel("deployment window  $w$", fontsize=8, labelpad=2)
            else:
                ax.set_xticklabels([])
            # y-axis label only on leftmost column; class -> accuracy,
            # recon -> PSNR (or whatever the loader's normalised metric is).
            if j == 0:
                ax.set_ylabel("accuracy", fontsize=8, labelpad=2)
            elif j == 1:
                ax.set_ylabel("PSNR (dB)", fontsize=8, labelpad=2)


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------


def _draw_dataset(dataset: str, out_path: Path) -> None:
    apply_publication_style("paper")
    mpl.rcParams.update({
        "axes.titlesize": 10,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
    })

    cells: dict[tuple[str, str], dict] = {}
    for arch in ARCHES:
        for task in TASKS:
            d = _cell_data(arch, task, dataset)
            if d is not None:
                cells[(arch, task)] = d

    summary = _terminal_summary(cells)

    # Tighter 2-zone layout. Title at very top, legend just below it
    # (with explicit white-space buffer), body underneath.
    fig = plt.figure(figsize=(13.5, 5.4))
    outer = GridSpec(
        nrows=2, ncols=1,
        height_ratios=[0.09, 0.91],
        hspace=0.04, figure=fig,
        top=0.88, bottom=0.090, left=0.045, right=0.985,
    )

    # Row 0: legend strip (title sits above it via fig.suptitle).
    ax_legend = fig.add_subplot(outer[0])
    ax_legend.set_axis_off()
    legend_handles = [
        plt.Line2D([0], [0], color=ORACLE_COLOR, lw=1.4, ls="--",
                   label=r"oracle  ($z=z_\mathrm{ref}$)"),
        plt.Line2D([0], [0], color=DRIFTED_COLOR, lw=1.4, ls=":",
                   label="drifted (uncalibrated)"),
        plt.Line2D([0], [0], marker=ARM_MARKER["fab"], color=ARM_COLOR["fab"],
                   lw=1.6, markersize=7, mec="white", mew=0.6,
                   label=ARM_LABEL["fab"]),
        plt.Line2D([0], [0], marker=ARM_MARKER["mm"], color=ARM_COLOR["mm"],
                   lw=1.4, markersize=6, mec="white", mew=0.6,
                   label=ARM_LABEL["mm"]),
        plt.Line2D([0], [0], marker=ARM_MARKER["no"], color=ARM_COLOR["no"],
                   lw=1.4, markersize=6, mec="white", mew=0.6,
                   label=ARM_LABEL["no"]),
    ]
    ax_legend.legend(handles=legend_handles, loc="center", ncol=5,
                     frameon=False, handlelength=2.3, columnspacing=2.4,
                     fontsize=8.5, borderaxespad=0.0)

    # Row 1: body (hero + detail grid). Panel headers attach to ax titles.
    body = outer[1].subgridspec(
        nrows=1, ncols=2,
        width_ratios=[0.36, 0.64],
        wspace=0.30,
    )
    ax_hero = fig.add_subplot(body[0, 0])
    _draw_hero_dumbbell(ax_hero, summary)
    ax_hero.set_title("a   Terminal recovery, ranked by FAB",
                      loc="left", fontsize=10, fontweight="bold", pad=8)

    grid = body[0, 1].subgridspec(
        nrows=len(ARCHES), ncols=len(TASKS),
        hspace=0.40, wspace=0.20,
    )
    grid_axes = np.empty((len(ARCHES), len(TASKS)), dtype=object)
    for i in range(len(ARCHES)):
        for j in range(len(TASKS)):
            grid_axes[i, j] = fig.add_subplot(grid[i, j])
    _draw_detail_grid(grid_axes, cells, dataset)

    # Panel "b" letter is folded into the leftmost column-header title
    # (set in _draw_detail_grid) so the figure does not need a separate
    # text strip above the grid -- saves vertical space and avoids any
    # collision with the legend row.

    # Suptitle at the very top, well above the legend strip.
    fig.suptitle(
        f"Cross-architecture deployment recovery on "
        f"{'Fashion-MNIST' if dataset == 'fashion' else 'MNIST'} "
        r"($\sigma_\theta=0.020$ rad/window, $W=50$)",
        fontsize=12, fontweight="bold", y=0.965,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path) + ".pdf", bbox_inches="tight")
    fig.savefig(str(out_path) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}.pdf + .png")


def main() -> None:
    fig_dir = HERE.parent.parent / "z_paper_writing" / "figures"
    _draw_dataset("fashion", fig_dir / "section23_recovery_hybrid_fashion")
    _draw_dataset("mnist", fig_dir / "section23_recovery_hybrid_mnist")


if __name__ == "__main__":
    main()

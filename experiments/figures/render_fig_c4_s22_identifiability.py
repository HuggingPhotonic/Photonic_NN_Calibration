#!/usr/bin/env python3
"""§2.2 identifiability evidence figure (Clements N=8, 12-window confirmatory).

Renders ``figures/regenerated/fig_c4_s22_identifiability.pdf`` (and a PNG
preview) from the per-seed records in ``outputs/clements_c4_n60/seed_*.json``.

Replaces the long-deleted Apr-18 generator. The previous PDF used a Times-style
matplotlib default that did not match the rest of the manuscript (Arial via
``_paper_style``); panels and content are unchanged, only the typography is
unified.

Layout (2 x 2):
    a  per-dimension posterior entropy h_theta on theta block (nats), frozen
       transition, high SNR. FAB / MM / NO box+strip.
    b  same as a but at low SNR.
    c  RMS theta residual (rad), frozen transition, low SNR. Same priors.
    d  Convergence-fraction grid for every prior x transition x SNR
       configuration (3 x 6 = 18 cells); 0.9 admissibility threshold marked
       on the colour bar.

Box conventions follow paper text:
    box     = IQR of per-seed means (each seed averaged over 12 windows)
    line    = median of per-seed means
    whisker = 1.5 x IQR
    dots    = the per-seed means (strip-plot inside the box)

Run from repo root::

    python experiments/figures/render_fig_c4_s22_identifiability.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors

# ── Unified paper style ───────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paper_style import (  # noqa: E402  (import after sys.path tweak)
    PALETTE,
    apply_paper_style,
    set_panel_label,
)

apply_paper_style(font_size=12.5)  # on-page ~7.5 bp at f=0.606

# ── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = HERE.parent.parent
DATA_DIR = REPO_ROOT / "outputs" / "clements_c4_n60"
OUT_BASE = REPO_ROOT / "figures" / "regenerated" / "fig_c4_s22_identifiability"

# ── Schema constants ─────────────────────────────────────────────────────
PRIORS: Tuple[str, str, str] = ("fabrication_scale", "weak_gaussian", "no_prior")
PRIOR_LABEL = {
    "fabrication_scale": "FAB",
    "weak_gaussian":     "Moment-\nmatched",
    "no_prior":          "WEAK",
}
PRIOR_COLOR = {
    "fabrication_scale": PALETTE["blue"],       # FAB
    "weak_gaussian":     PALETTE["orange"],     # MM
    "no_prior":          PALETTE["vermilion"],  # NO
}

TRANSITIONS = ("frozen", "posterior_relay", "physics_relay")
TRANSITION_LABEL = {
    "frozen":          "Identity",
    "posterior_relay": "Warm-start",
    "physics_relay":   "Kalman",
}
SNRS = ("hi_snr", "low_snr")
SNR_LABEL = {"hi_snr": "hi-SNR", "low_snr": "lo-SNR"}

# ── Data loading ─────────────────────────────────────────────────────────
def load_records() -> List[dict]:
    """Read every record from every seed file in DATA_DIR."""
    records: List[dict] = []
    for f in sorted(DATA_DIR.glob("seed_*.json")):
        try:
            data = json.loads(f.read_text())
        except Exception as e:  # pragma: no cover
            print(f"skip {f.name}: {e}", file=sys.stderr)
            continue
        if not isinstance(data, list):
            continue
        records.extend(data)
    return records


def per_seed_means(records: List[dict], metric: str,
                   transition: str, snr: str) -> Dict[str, np.ndarray]:
    """Return {prior: ndarray of per-seed means} aggregating 12 windows.

    Each per-seed value is the mean of ``metric`` over the records that match
    (prior, transition, snr) for that seed.
    """
    by_prior_seed: Dict[str, Dict[int, List[float]]] = {p: defaultdict(list) for p in PRIORS}
    for r in records:
        if r["transition"] != transition or r["snr_condition"] != snr:
            continue
        prior = r["mode"]
        if prior not in by_prior_seed:
            continue
        by_prior_seed[prior][r["seed"]].append(float(r[metric]))
    out: Dict[str, np.ndarray] = {}
    for prior in PRIORS:
        means = [float(np.mean(v)) for v in by_prior_seed[prior].values() if v]
        out[prior] = np.asarray(means, dtype=float)
    return out


def convergence_grid(records: List[dict]) -> Tuple[np.ndarray, List[str]]:
    """Return (grid[3 priors x 6 conditions], column_labels).

    Columns are ordered: Frozen hi/lo, Posterior relay hi/lo, Physics relay hi/lo.
    """
    bucket: Dict[Tuple[str, str, str], List[int]] = defaultdict(list)
    for r in records:
        key = (r["mode"], r["transition"], r["snr_condition"])
        bucket[key].append(1 if r["converged"] else 0)

    columns = [(t, s) for t in TRANSITIONS for s in SNRS]
    grid = np.zeros((len(PRIORS), len(columns)), dtype=float)
    for i, prior in enumerate(PRIORS):
        for j, (t, s) in enumerate(columns):
            arr = bucket.get((prior, t, s))
            grid[i, j] = float(np.mean(arr)) if arr else float("nan")
    col_labels = [SNR_LABEL[s] for (_t, s) in columns]
    return grid, col_labels


# ── Plot helpers ─────────────────────────────────────────────────────────
def boxstrip(ax, series_by_prior: Dict[str, np.ndarray], *, ylabel: str,
             rng_seed: int = 0) -> None:
    """Draw box (IQR + 1.5*IQR whiskers, no fliers) + per-seed strip dots.

    The box face is filled with the prior colour at low alpha; per-seed dots
    are jittered horizontally with the same colour at higher alpha.
    """
    rng = np.random.default_rng(rng_seed)
    positions = np.arange(len(PRIORS), dtype=float)
    box_data = [series_by_prior[p] for p in PRIORS]

    bp = ax.boxplot(
        box_data,
        positions=positions,
        widths=0.55,
        notch=False,
        showfliers=False,
        patch_artist=True,
        whis=1.5,
        medianprops=dict(color=PALETTE["neutral_dark"], lw=1.2),
        whiskerprops=dict(color=PALETTE["neutral_dark"], lw=1.0),
        capprops=dict(color=PALETTE["neutral_dark"], lw=1.0),
        boxprops=dict(linewidth=1.0),
    )
    for patch, prior in zip(bp["boxes"], PRIORS):
        patch.set_facecolor(PRIOR_COLOR[prior])
        patch.set_alpha(0.25)
        patch.set_edgecolor(PRIOR_COLOR[prior])

    for pos, prior in zip(positions, PRIORS):
        ys = series_by_prior[prior]
        if ys.size == 0:
            continue
        xs = pos + rng.uniform(-0.12, 0.12, size=ys.size)
        ax.scatter(
            xs, ys,
            s=14, color=PRIOR_COLOR[prior], alpha=0.75,
            edgecolor="white", linewidth=0.4, zorder=3,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([PRIOR_LABEL[p] for p in PRIORS])
    # Slightly smaller y-label so the longer "(nats/dim)" form fits within the
    # panel height instead of overflowing up into the a/b panel letters.
    ax.set_ylabel(ylabel, fontsize=11.5)
    ax.tick_params(axis="x", which="both", length=0, pad=4)


def convergence_panel(ax, grid: np.ndarray, col_labels: List[str]) -> None:
    """Heatmap of per-cell converged fractions, with an admissibility cbar.

    The 0.9 admissibility threshold is marked as a horizontal dash on the
    colour bar.
    """
    cmap = plt.get_cmap("cividis")
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    im = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")

    # Annotate every cell with its converged fraction; pick text colour for
    # contrast against the background.
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            if not np.isfinite(v):
                continue
            # Dark text on light cells, white text on dark low-fraction cells.
            txt_color = "white" if v < 0.55 else PALETTE["neutral_dark"]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=11, color=txt_color)

    ax.set_xticks(np.arange(grid.shape[1]))
    # 45-degree rotation lets the full "hi-SNR"/"lo-SNR" labels fit the
    # half-column width without shrinking the heatmap or narrowing column 1.
    ax.set_xticklabels(col_labels, fontsize=9.0, rotation=45, ha="right",
                       rotation_mode="anchor")
    # Group labels sit below the rotated ticks.
    for x, label in zip((0.5, 2.5, 4.5), ("Identity", "Warm-start", "Kalman")):
        ax.text(x, -0.42, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=10.0, clip_on=False)
    ax.set_yticks(np.arange(grid.shape[0]))
    ax.set_yticklabels(
        ["FAB prior", "Moment-\nmatched", "WEAK"],
        fontsize=12,
    )
    ax.tick_params(axis="both", which="both", length=0)
    # Suppress all spines on the heatmap; the data is the visual.
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label("converged fraction", fontsize=12)
    cbar.ax.tick_params(labelsize=11)
    # 0.9 admissibility threshold
    cbar.ax.axhline(0.9, color=PALETTE["neutral_dark"], lw=1.0, ls="--")


# ── Figure assembly ──────────────────────────────────────────────────────
def build_figure(records: List[dict]) -> plt.Figure:
    # Equal columns (column 1 not compressed); width sized so the on-page font
    # at \linewidth (~5.15 in, single-column sn-nature) lands at ~7.3 bp
    # (12.5 * 5.15 / 8.8), i.e. ~73% of the 10 bp body. Panel d stays readable
    # at this half-column width via 45-degree-rotated SNR tick labels.
    fig, axes = plt.subplots(
        2, 2, figsize=(8.8, 7.4),
        gridspec_kw=dict(wspace=0.62, hspace=0.55),
    )
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Panels a, b — entropy_theta_per_dim under frozen transition
    ent_hi = per_seed_means(records, "entropy_theta_per_dim", "frozen", "hi_snr")
    ent_lo = per_seed_means(records, "entropy_theta_per_dim", "frozen", "low_snr")
    boxstrip(ax_a, ent_hi, ylabel=r"Posterior entropy $h_\theta$ (nats/dim)",
             rng_seed=11)
    boxstrip(ax_b, ent_lo, ylabel=r"Posterior entropy $h_\theta$ (nats/dim)",
             rng_seed=12)
    ax_a.text(0.5, 1.02, "Identity transition, high SNR",
              transform=ax_a.transAxes, ha="center", va="bottom", fontsize=11)
    ax_b.text(0.5, 1.02, "Identity transition, low SNR",
              transform=ax_b.transAxes, ha="center", va="bottom", fontsize=11)

    # Panel c — RMS theta residual at low SNR
    rms_lo = per_seed_means(records, "rms_residual_theta", "frozen", "low_snr")
    boxstrip(ax_c, rms_lo, ylabel=r"RMS $\theta$ residual (rad)", rng_seed=21)
    ax_c.text(0.5, 1.02, "Identity transition, low SNR",
              transform=ax_c.transAxes, ha="center", va="bottom", fontsize=11)

    # Panel d — convergence-fraction heatmap
    grid, col_labels = convergence_grid(records)
    convergence_panel(ax_d, grid, col_labels)
    ax_d.text(0.5, 1.02, "Per-condition convergence fraction",
              transform=ax_d.transAxes, ha="center", va="bottom", fontsize=11)

    # Panel labels (a, b, c, d)
    set_panel_label(ax_a, "a", x=-0.26, y=1.15)
    set_panel_label(ax_b, "b", x=-0.24, y=1.15)
    set_panel_label(ax_c, "c", x=-0.26, y=1.15)
    set_panel_label(ax_d, "d", x=-0.16, y=1.15)

    return fig


def main() -> None:
    if not DATA_DIR.exists():  # pragma: no cover
        raise SystemExit(f"data dir not found: {DATA_DIR}")
    records = load_records()
    n_seeds = len({r["seed"] for r in records})
    print(f"loaded {len(records)} records across {n_seeds} seeds")

    fig = build_figure(records)
    OUT_BASE.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_BASE.with_suffix(".pdf")
    svg_path = OUT_BASE.with_suffix(".svg")
    png_path = OUT_BASE.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {pdf_path}")
    print(f"saved {svg_path}")
    print(f"saved {png_path}")


if __name__ == "__main__":
    main()

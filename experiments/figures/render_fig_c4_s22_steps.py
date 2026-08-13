#!/usr/bin/env python3
"""§2.2 optimizer step-count distribution figure (Clements N=8).

Renders ``figures/regenerated/fig_c4_s22_steps.pdf`` (and a PNG preview)
from the per-record ``steps`` field in ``outputs/clements_c4_n60/seed_*.json``.

Replaces the long-deleted Apr-18 generator. The previous PDF used a Times-style
matplotlib default that did not match the rest of the manuscript (Arial via
``_paper_style``); panel content is unchanged, only the typography is unified.

Single-panel box+strip plot of optimizer step counts under each prior, pooled
over every converged configuration (one combination of seed, window,
transition and SNR level). The IQR + whiskers + dot strip rule out the
``the physics-informed prior wins by accumulating extra iteration work''
alternative explanation against the FAB column.

Each configuration -- one (seed, mode, transition, snr) cell -- is treated as
one observation; we average over windows for that cell (``n cells'' = number
of configurations, not number of records). Only converged configurations are
used.

Run from repo root::

    python experiments/figures/render_fig_c4_s22_steps.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

# ── Unified paper style ───────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paper_style import (  # noqa: E402  (import after sys.path tweak)
    PALETTE,
    apply_paper_style,
)

apply_paper_style(font_size=7.5)  # on-page ~7.7 bp at f=1.03 (figW5.0, full tw)

# ── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = HERE.parent.parent
DATA_DIR = REPO_ROOT / "outputs" / "clements_c4_n60_50seed"
OUT_BASE = REPO_ROOT / "figures" / "regenerated" / "fig_c4_s22_steps"

# ── Schema constants ─────────────────────────────────────────────────────
PRIORS: Tuple[str, str, str] = ("fabrication_scale", "weak_gaussian", "no_prior")
PRIOR_LABEL = {
    "fabrication_scale": "FAB",
    "weak_gaussian":     "MM",
    "no_prior":          "WEAK",
}
PRIOR_COLOR = {
    "fabrication_scale": PALETTE["blue"],       # FAB
    "weak_gaussian":     PALETTE["orange"],     # MM
    "no_prior":          PALETTE["vermilion"],  # NO
}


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


def per_config_steps(records: List[dict]) -> Dict[str, np.ndarray]:
    """Return ``{prior: ndarray of per-configuration mean step count}``.

    A *configuration* is one (seed, mode, transition, snr) cell. We average
    the per-window step counts within a configuration and keep only those
    cells whose every window converged. This matches the ``n cells'' column
    in Table~\\ref{tab:c4-steps}.
    """
    bucket: Dict[str, Dict[Tuple[int, str, str], List[Tuple[int, bool]]]] = {
        p: defaultdict(list) for p in PRIORS
    }
    for r in records:
        prior = r["mode"]
        if prior not in bucket:
            continue
        key = (int(r["seed"]), str(r["transition"]), str(r["snr_condition"]))
        bucket[prior][key].append((int(r["steps"]), bool(r["converged"])))

    out: Dict[str, np.ndarray] = {}
    for prior in PRIORS:
        means = []
        for key, entries in bucket[prior].items():
            if not entries or not all(c for _, c in entries):
                continue
            means.append(float(np.mean([s for s, _ in entries])))
        out[prior] = np.asarray(means, dtype=float)
    return out


# ── Plot helpers ─────────────────────────────────────────────────────────
def boxstrip(ax, series_by_prior: Dict[str, np.ndarray], *,
             rng_seed: int = 0) -> None:
    """Draw box (IQR + 1.5*IQR whiskers, no fliers) + per-config strip dots."""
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
        xs = pos + rng.uniform(-0.16, 0.16, size=ys.size)
        ax.scatter(
            xs, ys,
            s=10, color=PRIOR_COLOR[prior], alpha=0.55,
            edgecolor="white", linewidth=0.3, zorder=3,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([PRIOR_LABEL[p] for p in PRIORS])
    ax.set_ylabel("optimizer steps")
    ax.tick_params(axis="x", which="both", length=0, pad=4)


# ── Figure assembly ──────────────────────────────────────────────────────
def build_figure(records: List[dict]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))

    series = per_config_steps(records)
    print("  per-prior configuration counts (converged only):")
    for p in PRIORS:
        arr = series[p]
        if arr.size:
            print(
                f"    {PRIOR_LABEL[p]:>3}: n={arr.size:4d}  "
                f"mean={arr.mean():7.1f}  median={np.median(arr):7.1f}  "
                f"Q1={np.percentile(arr, 25):7.1f}  "
                f"Q3={np.percentile(arr, 75):7.1f}"
            )
        else:
            print(f"    {PRIOR_LABEL[p]:>3}: n=0")

    boxstrip(ax, series, rng_seed=11)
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

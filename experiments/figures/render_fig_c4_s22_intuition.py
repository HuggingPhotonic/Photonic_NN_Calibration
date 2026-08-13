#!/usr/bin/env python3
"""§2.2 prior-shape intuition figure (Clements N=8, 12-window confirmatory).

Renders ``figures/regenerated/fig_c4_s22_intuition.pdf`` (and a PNG
preview) from the per-seed records in ``outputs/clements_c4_n60/seed_*.json``.

Replaces the long-deleted Apr-18 generator. The previous PDF used a Times-style
matplotlib default that did not match the rest of the manuscript (Arial via
``_paper_style``); panel content is unchanged, only the typography is unified.

Layout (1 x 2):
    a  per-parameter prior standard deviation across the 56 phase parameters
       (28 splitting angles theta + 28 external phases phi) for the three
       priors. FAB is block-structured (sigma_theta = 0.0953, sigma_phi
       = pi/sqrt(3)). MM is flat at the RMS of the FAB block variances. NO
       is flat at 4x MM.
    b  per-seed posterior std on the theta block: x = sigma_theta(FAB),
       y = sigma_theta(MM) and sigma_theta(NO). Each dot is one seed.
       The y=x diagonal is plotted; every cluster sits above the diagonal,
       confirming the per-seed paired-narrowing claim. Frozen transition,
       hi-SNR only, per caption text.

Run from repo root::

    python experiments/figures/render_fig_c4_s22_intuition.py
"""
from __future__ import annotations

import json
import math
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
    set_panel_label,
)

apply_paper_style(font_size=11)  # on-page ~7.5 bp at f=0.686

# ── Paths ────────────────────────────────────────────────────────────────
REPO_ROOT = HERE.parent.parent
DATA_DIR = REPO_ROOT / "outputs" / "clements_c4_n60"
OUT_BASE = REPO_ROOT / "figures" / "regenerated" / "fig_c4_s22_intuition"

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

# Block split: first 28 entries are theta (splitting angles), next 28 are phi
# (external phases). Verified empirically against posterior_std magnitudes
# (theta block ~0.05-0.13 rad, phi block ~0.1-7 rad across modes).
N_THETA = 28
N_PHI = 28
N_PARAMS = N_THETA + N_PHI

# Prior shape constants (from outputs/clements_c4_n60/fab_std_provenance.json
# and run_provenance.json:resolved_config.prior). FAB sigma_theta is the
# Monte-Carlo push-forward through the directional-coupler LUT;
# FAB sigma_phi = pi/sqrt(3) is the moment-matched value for uniform on
# (-pi, pi]. Controls (MM, NO) are isotropic Gaussians.
FAB_SIGMA_THETA = 0.0953
FAB_SIGMA_PHI = math.pi / math.sqrt(3)  # ≈ 1.8138 rad
# MM matches the FAB total variance under an isotropic constraint
MM_SIGMA = math.sqrt(
    (N_THETA * FAB_SIGMA_THETA**2 + N_PHI * FAB_SIGMA_PHI**2) / N_PARAMS
)
# NO is the weakly informative control at 4x MM
NO_SIGMA = 4.0 * MM_SIGMA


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


def per_seed_sigma_theta(
    records: List[dict], *, transition: str, snr: str
) -> Dict[str, Dict[int, float]]:
    """Per-seed posterior sigma_theta = sqrt(mean(posterior_std[0:28]^2)),
    averaged across deployment windows, restricted to (transition, snr).

    Returns ``{prior_mode: {seed: sigma_theta_mean}}``.
    """
    bucket: Dict[str, Dict[int, List[float]]] = {p: defaultdict(list) for p in PRIORS}
    for r in records:
        if r["transition"] != transition or r["snr_condition"] != snr:
            continue
        prior = r["mode"]
        if prior not in bucket:
            continue
        post_std = np.asarray(r["posterior_std"], dtype=float)
        if post_std.size != N_PARAMS:
            continue
        sigma_theta = float(np.sqrt(np.mean(post_std[:N_THETA] ** 2)))
        bucket[prior][int(r["seed"])].append(sigma_theta)

    out: Dict[str, Dict[int, float]] = {}
    for prior in PRIORS:
        out[prior] = {seed: float(np.mean(vs)) for seed, vs in bucket[prior].items() if vs}
    return out


# ── Panel a: prior shape ─────────────────────────────────────────────────
def panel_prior_shape(ax) -> None:
    idx = np.arange(N_PARAMS)

    # FAB block-structured prior
    fab_sigma = np.where(idx < N_THETA, FAB_SIGMA_THETA, FAB_SIGMA_PHI)
    mm_sigma = np.full(N_PARAMS, MM_SIGMA)
    no_sigma = np.full(N_PARAMS, NO_SIGMA)

    ax.plot(idx, fab_sigma, color=PALETTE["blue"], lw=1.8, ls="-",
            drawstyle="steps-post", label="FAB", zorder=4)
    ax.plot(idx, mm_sigma, color=PALETTE["orange"], lw=1.6, ls="--",
            label="MM", zorder=3)
    ax.plot(idx, no_sigma, color=PALETTE["vermilion"], lw=1.6, ls=":",
            label="WEAK", zorder=3)

    # Vertical separator at the theta/phi boundary
    ax.axvline(N_THETA - 0.5, color=PALETTE["neutral_dark"], lw=0.8, ls="-",
               alpha=0.45, zorder=1)

    # Block annotations sit ABOVE the NO line at the top of the frame, with
    # extra headroom so the text never collides with the dotted NO trace.
    y_top = NO_SIGMA * 1.32
    y_label = NO_SIGMA * 1.16  # comfortably above WEAK line, below frame top
    ax.text(N_THETA / 2 - 0.5, y_label,
            r"$\theta$ block",
            ha="center", va="center", fontsize=11,
            color=PALETTE["neutral_dark"])
    ax.text(N_THETA + N_PHI / 2 - 0.5, y_label,
            r"$\varphi$ block",
            ha="center", va="center", fontsize=11,
            color=PALETTE["neutral_dark"])

    ax.set_xlim(-0.5, N_PARAMS - 0.5)
    ax.set_ylim(0.0, y_top)
    ax.set_xlabel("parameter index")
    ax.set_ylabel(r"prior $\sigma$ (rad)")
    # Legend in the lower-left corner: well below FAB-phi line (1.81) and
    # block labels above. Anchored low so it shares no vertical band with
    # the block-name annotations.
    ax.legend(loc="lower left", bbox_to_anchor=(0.02, 0.18),
              frameon=False, handlelength=2.2)


# ── Panel b: per-seed posterior sigma_theta scatter ──────────────────────
def panel_seed_scatter(ax, sigma: Dict[str, Dict[int, float]]) -> None:
    fab_map = sigma["fabrication_scale"]
    mm_map = sigma["weak_gaussian"]
    no_map = sigma["no_prior"]

    seeds_mm = sorted(set(fab_map) & set(mm_map))
    seeds_no = sorted(set(fab_map) & set(no_map))

    x_mm = np.array([fab_map[s] for s in seeds_mm])
    y_mm = np.array([mm_map[s] for s in seeds_mm])
    x_no = np.array([fab_map[s] for s in seeds_no])
    y_no = np.array([no_map[s] for s in seeds_no])

    # MM cluster
    ax.scatter(x_mm, y_mm, s=22, color=PALETTE["orange"], alpha=0.85,
               edgecolor="white", linewidth=0.4, label="MM (vs FAB)",
               zorder=3)
    # NO cluster
    ax.scatter(x_no, y_no, s=22, color=PALETTE["vermilion"], alpha=0.85,
               edgecolor="white", linewidth=0.4, label="WEAK (vs FAB)",
               zorder=3)

    # Identity line covers the union of both axes
    all_vals = np.concatenate([x_mm, y_mm, x_no, y_no])
    lo = float(min(0.0, np.nanmin(all_vals)))
    hi = float(np.nanmax(all_vals)) * 1.05
    ax.plot([lo, hi], [lo, hi], color=PALETTE["neutral_dark"],
            ls="--", lw=1.0, alpha=0.7, label=r"$y\!=\!x$", zorder=2)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"per-seed $\sigma_{\theta}$ under FAB (rad)")
    ax.set_ylabel(r"per-seed $\sigma_{\theta}$ under control (rad)")
    ax.legend(loc="lower right", frameon=False, handlelength=1.6)

    # Sanity print: how many seeds sit above the diagonal?
    above_mm = int(np.sum(y_mm > x_mm))
    above_no = int(np.sum(y_no > x_no))
    print(f"  panel b: {above_mm}/{len(x_mm)} seeds above diagonal vs MM")
    print(f"  panel b: {above_no}/{len(x_no)} seeds above diagonal vs NO")


# ── Figure assembly ──────────────────────────────────────────────────────
def build_figure(records: List[dict]) -> plt.Figure:
    fig, axes = plt.subplots(
        1, 2, figsize=(7.6, 3.6),
        gridspec_kw=dict(wspace=0.40),
    )
    ax_a, ax_b = axes[0], axes[1]

    panel_prior_shape(ax_a)

    sigma = per_seed_sigma_theta(records, transition="frozen", snr="hi_snr")
    print(
        "  panel b counts:",
        {PRIOR_LABEL[p]: len(sigma[p]) for p in PRIORS},
    )
    panel_seed_scatter(ax_b, sigma)

    set_panel_label(ax_a, "a", x=-0.22, y=1.12)
    set_panel_label(ax_b, "b", x=-0.22, y=1.12)
    return fig


def main() -> None:
    if not DATA_DIR.exists():  # pragma: no cover
        raise SystemExit(f"data dir not found: {DATA_DIR}")
    records = load_records()
    n_seeds = len({r["seed"] for r in records})
    print(f"loaded {len(records)} records across {n_seeds} seeds")
    print(
        f"  prior constants: FAB sigma_theta={FAB_SIGMA_THETA}, "
        f"FAB sigma_phi={FAB_SIGMA_PHI:.4f}, "
        f"MM sigma={MM_SIGMA:.4f}, WEAK sigma={NO_SIGMA:.4f}"
    )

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

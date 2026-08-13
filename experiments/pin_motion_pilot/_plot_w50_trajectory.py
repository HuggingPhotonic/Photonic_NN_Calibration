"""Render Fig. 7 -- W=50 motion-recovery trajectory under canonical drift.

Reads:
    _remote_data/pin_motion_v2_section25_W50/seed_*_act_*_eps_20_W_50.json
    (30 files = 3 actions x 10 seeds; produced by Nandi jobs 30880 and 31151)

Writes:
    figures/regenerated/section25_w50_trajectory.{png,pdf,svg}

Layout: 4 panels, one row, each spanning the W=50 deployment horizon.
    a)  MPJPE vs window           -- oracle / uncalibrated / calibrated
    b)  Yan-classifier FID vs window
    c)  Skeleton-diversity vs window
    d)  Pooled motion-recovery fraction vs window with PASS_T1=0.30 threshold

Pooling convention:
    For each window w, every metric m(w) is the per-action mean of the per-seed
    measurements (5 seeds per action, 3 actions = 15 runs per window). The
    shaded band is the +- 1 SD across the 15 runs at that window.

Recovery fraction at window w:
    r(w) = (mpjpe_uncal(w) - mpjpe_cal(w)) / (mpjpe_uncal(w) - mpjpe_oracle(w))
The plot uses the per-window definition rather than the cumulative one so that
the +0.50 +- 0.05 plateau the manuscript text claims is directly visible.

The script is deterministic given the inputs; it does not consume any random
seed of its own.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------------------------------------------------------
# Unified paper-style (single source of truth across the manuscript).
# ----------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "figures"))
from _paper_style import apply_paper_style, ROLE_COLORS, PALETTE  # noqa: E402


def color_for(role: str) -> str:
    """Map legacy role names used in this script to the unified ROLE_COLORS /
    PALETTE entries from _paper_style. Keeps the call sites unchanged.
    """
    mapping = {
        "oracle":      ROLE_COLORS["oracle"],
        "drifted":     ROLE_COLORS["drifted"],
        "fab":         ROLE_COLORS["FAB"],
        "no":          ROLE_COLORS["WEAK"],
        "clements":    ROLE_COLORS["Clements"],
        "reck":        ROLE_COLORS["Reck"],
        "mrr":         ROLE_COLORS["MRR"],
        "pin":         ROLE_COLORS["PIN"],
        "threshold":   PALETTE["neutral_mid"],
        "neutral_mid": PALETTE["neutral_mid"],
        "gain_a":      PALETTE["band_light_blue"],
    }
    return mapping[role]

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
DATA_ROOT = REPO / "_remote_data" / "pin_motion_v2_section25_W50"
FIG_OUT = REPO / "figures" / "regenerated" / "section25_w50_trajectory"

ACTIONS = (1, 5, 15)               # a01 high-arm-wave, a05 punch, a15 side-kick
ACTION_LABELS = {1: "wave", 5: "punch", 15: "kick"}
PASS_T1 = 0.30                     # pre-registered admissibility threshold
W_TOTAL = 50

# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------


def _load_run(path: Path) -> tuple[int, int, list[dict]]:
    """Return (action, seed, per_window_records)."""
    raw = json.loads(path.read_text())
    action = int(raw["action"])
    seeds = raw["seeds"]
    if len(seeds) != 1:
        raise ValueError(f"{path} contains {len(seeds)} seeds; expected 1")
    seed = int(seeds[0])
    per_window = raw["ladder"][0]["seed_results"][0]["per_window"]
    if len(per_window) != W_TOTAL:
        raise ValueError(
            f"{path} has {len(per_window)} windows; expected {W_TOTAL}"
        )
    return action, seed, per_window


def _per_window_arrays(records: list[list[dict]]) -> dict[str, np.ndarray]:
    """Stack per-run per-window records into arrays of shape (n_runs, W).

    The keys returned are the union of all metric names that appear in the
    first record. Missing values fall back to NaN; np.nanmean/nanstd are used
    downstream so partially-missing metrics still pool correctly.
    """
    fields = [
        k for k in records[0][0]
        if isinstance(records[0][0][k], (int, float)) and k != "w"
    ]
    out = {f: np.full((len(records), W_TOTAL), np.nan, dtype=float)
           for f in fields}
    for i, rec in enumerate(records):
        for w_idx, win in enumerate(rec):
            for f in fields:
                v = win.get(f)
                if v is not None:
                    out[f][i, w_idx] = float(v)
    return out


def _pool(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean across runs at each window, std across runs)."""
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)


# ----------------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------------


def _three_line_panel(
    ax,
    arrs: dict[str, np.ndarray],
    keys: tuple[str, str, str],
    labels: tuple[str, str, str],
    ylabel: str,
    title: str,
) -> None:
    """Plot (oracle, uncal, cal) trajectories with +- 1 SD bands."""
    w = np.arange(W_TOTAL)
    palette = ("oracle", "drifted", "fab")
    for key, label, role in zip(keys, labels, palette):
        mean, sd = _pool(arrs[key])
        c = color_for(role)
        ax.fill_between(w, mean - sd, mean + sd, color=c, alpha=0.15, lw=0)
        ax.plot(w, mean, color=c, lw=1.6, label=label)
    ax.set_xlim(0, W_TOTAL - 1)
    ax.set_xlabel("deployment window w")
    ax.set_ylabel(ylabel)
    # Panel sub-label (a/b/c + metric tag) — inset above the axes, not a
    # formal title. The LaTeX caption holds the figure title.
    ax.text(0.0, 1.02, title, transform=ax.transAxes,
            fontsize=plt.rcParams['axes.titlesize'],
            fontweight="bold", ha="left", va="bottom")
    # Per-axes legend suppressed; a shared figure-level legend is added in main().


def _recovery_panel(
    ax,
    by_action_arrs: dict[int, dict[str, np.ndarray]],
) -> None:
    """Per-window pooled prediction-recovery fraction.

    Visual upgrade over the original "single pooled line" version: this
    overlays a colour-coded line per action (3 colours -- wave / punch /
    kick) on top of the pooled mean.  The reader can see at a glance that
    all three actions follow the same plateau, instead of having to take
    the pooled-mean curve on faith.
    """
    eps = 1e-12
    w = np.arange(W_TOTAL)

    # Per-action mean recovery.
    action_colors = {
        1:  color_for("clements"),   # blue   -- wave
        5:  color_for("mrr"),        # purple -- punch
        15: color_for("pin"),        # teal   -- kick
    }
    action_label = {1: "wave (a01)", 5: "punch (a05)", 15: "kick (a15)"}

    pooled_recs: list[np.ndarray] = []
    for action, arrs in by_action_arrs.items():
        denom = arrs["mpjpe_uncal_vs_gt"] - arrs["mpjpe_oracle_vs_gt"]
        denom = np.where(np.abs(denom) < eps, np.nan, denom)
        rec = (arrs["mpjpe_uncal_vs_gt"] - arrs["mpjpe_cal_vs_gt"]) / denom
        mean = np.nanmean(rec, axis=0)
        ax.plot(w, mean, color=action_colors[action], lw=1.4, alpha=0.85,
                label=action_label[action], zorder=2)
        pooled_recs.append(rec)

    # Pooled mean across all three actions, drawn thicker on top.
    rec_pooled = np.vstack(pooled_recs)
    pooled_mean = np.nanmean(rec_pooled, axis=0)
    pooled_sd = np.nanstd(rec_pooled, axis=0)

    ax.fill_between(w, pooled_mean - pooled_sd, pooled_mean + pooled_sd,
                    color=color_for("fab"), alpha=0.12, lw=0, zorder=1)
    ax.plot(w, pooled_mean, color=color_for("fab"), lw=2.4,
            label="pooled r(w)", zorder=3)
    ax.axhline(PASS_T1, color=color_for("threshold"), lw=1.2, ls="--",
               label=f"PASS-T1 = {PASS_T1:.2f}")
    ax.axhline(0.0, color=color_for("neutral_mid"), lw=0.8, ls=":", alpha=0.7)

    # Plateau band derived from the pooled mean.
    plateau_mask = (w >= 5) & (w <= 49)
    plateau_mean = float(np.nanmean(pooled_mean[plateau_mask]))
    plateau_sd = float(np.nanstd(pooled_mean[plateau_mask]))
    ax.axhspan(plateau_mean - plateau_sd, plateau_mean + plateau_sd,
               color=color_for("gain_a"), alpha=0.55, zorder=0,
               label=f"w in [5,49]: {plateau_mean:+.2f} ± {plateau_sd:.2f}")

    ax.set_xlim(0, W_TOTAL - 1)
    ax.set_ylim(-0.2, 1.05)
    ax.set_xlabel("deployment window w")
    ax.set_ylabel("recovery fraction r(w)")
    ax.text(0.0, 1.02, "d  Motion-recovery fraction",
            transform=ax.transAxes,
            fontsize=plt.rcParams['axes.titlesize'],
            fontweight="bold", ha="left", va="bottom")
    # Panel d's legend lives at the top of the figure (added in main()) so it
    # never overlaps the recovery curves. We expose handles via the axes so
    # main() can pick them up.


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------


def main() -> None:
    apply_paper_style(font_size=14.5)  # on-page ~7.5 bp at f=0.515

    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(
            f"missing {DATA_ROOT}; run `bash scripts/fetch_remote_data.sh "
            f"pin_motion_v2_section25_W50`"
        )

    files = sorted(DATA_ROOT.glob("seed_*_act_*_eps_20_W_50.json"))
    if not files:
        raise FileNotFoundError(f"no JSONs in {DATA_ROOT}")

    by_action: dict[int, list[list[dict]]] = defaultdict(list)
    for f in files:
        action, _seed, per_window = _load_run(f)
        if action in ACTIONS:
            by_action[action].append(per_window)

    # Stack across actions: pooled = concat all 15 runs (or 30 if N=10 expansion).
    pooled = sum((by_action[a] for a in ACTIONS), [])
    arrs = _per_window_arrays(pooled)

    n_runs_total = arrs["mpjpe_cal_vs_gt"].shape[0]
    print(f"loaded {n_runs_total} runs across {len(ACTIONS)} actions "
          f"({sorted({a: len(by_action[a]) for a in ACTIONS}.items())})")

    # 2x2 layout. Taller canvas so the panels aren't squashed flat (width is
    # unchanged, so the on-page font is unaffected); the extra height also gives
    # room for the 3-row legend below.
    fig, axes2d = plt.subplots(2, 2, figsize=(8.2, 7.2))
    axes = axes2d.flatten()

    # Panel a -- MPJPE
    _three_line_panel(
        axes[0], arrs,
        keys=("mpjpe_oracle_vs_gt", "mpjpe_uncal_vs_gt", "mpjpe_cal_vs_gt"),
        labels=("trained-state ref.", "drifted", "calibrated"),
        ylabel="MPJPE vs ground truth (m)",
        title="a  MPJPE",
    )

    # Panel b -- FID
    _three_line_panel(
        axes[1], arrs,
        keys=("fid_oracle", "fid_uncal", "fid_cal"),
        labels=("trained-state ref.", "drifted", "calibrated"),
        ylabel="Yan-classifier FID",
        title="b  FID",
    )

    # Panel c -- diversity
    _three_line_panel(
        axes[2], arrs,
        keys=("diversity_oracle", "diversity_uncal", "diversity_cal"),
        labels=("trained-state ref.", "drifted", "calibrated"),
        ylabel="skeleton diversity",
        title="c  Diversity",
    )

    # Panel d -- per-action + pooled recovery
    by_action_arrs = {
        a: _per_window_arrays(by_action[a]) for a in ACTIONS
        if a in by_action and by_action[a]
    }
    _recovery_panel(axes[3], by_action_arrs)

    # Shared legends at the very top of the figure so no curve is occluded.
    # Two stacked rows (a/b/c trajectory legend on top, panel d recovery
    # legend below) avoid the side-by-side collision the previous layout
    # produced when many entries had to fit on one line.
    h_abc, l_abc = axes[0].get_legend_handles_labels()
    h_d,   l_d   = axes[3].get_legend_handles_labels()
    # d-legend: reorder so a 3-column block reads as two tidy rows (the three
    # actions on top; pooled / threshold / plateau below) instead of one long
    # 6-wide strip. Three compact rows total, none spanning the full width.
    _order = [0, 3, 1, 4, 2, 5]
    h_d = [h_d[i] for i in _order]
    l_d = [l_d[i] for i in _order]
    leg_abc = fig.legend(h_abc, l_abc, loc="upper center",
                         bbox_to_anchor=(0.5, 0.995), ncol=3,
                         frameon=False, fontsize=13,
                         handlelength=1.6, columnspacing=1.8)
    fig.add_artist(leg_abc)
    fig.legend(h_d, l_d, loc="upper center",
               bbox_to_anchor=(0.5, 0.945), ncol=3,
               frameon=False, fontsize=12.5,
               handlelength=1.5, columnspacing=1.8)

    # Suptitle dropped — the LaTeX caption supplies the figure title.
    # Reserve top margin for the three-row legend.
    fig.tight_layout(rect=[0, 0, 1, 0.85], h_pad=2.0, w_pad=1.6)

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(FIG_OUT) + ".pdf", bbox_inches="tight")
    fig.savefig(str(FIG_OUT) + ".svg", bbox_inches="tight")
    fig.savefig(str(FIG_OUT) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {FIG_OUT}.pdf + .svg + .png")


if __name__ == "__main__":
    main()

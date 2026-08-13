"""Render the K_GN-ablation mechanism figure (Extended Data, §2.5).

Replaces the original cached `pin_motion_v2_K_mechanism.png` (6 panels, busy)
with a focused 3-panel layout that elevates the "decoupling" scatter to the
lead position so the reader's first glance lands on the headline message:
*more Gauss-Newton iterations gives a better probe fit but a worse motion
outcome*.

Reads:
    _remote_data/pin_motion_v2_K_sweep/K_<K>_seed_*_act_*_eps_20_W_15.json
        for K in {3, 7, 10}
    _remote_data/pin_motion_v2_section25_W50/seed_*_act_*_eps_20_W_50.json
        truncated to the first 15 windows for K=5 (the canonical recipe;
        the W=50 production run uses the same K_GN=5 setting as the W=15
        ablation, so it is an honest comparator at matched W=15)

Writes:
    figures/regenerated/section25_K_mechanism.{pdf,png,svg}

Layout:
    a   Probe-fit (-ELBO_final) vs motion-error (MPJPE_cal): per-(seed, window)
        scatter, coloured by K. The decoupling -- K=10 cloud moves rightward
        without moving downward -- is the central mechanistic point.
    b   Pooled recovery fraction vs deployment window, one line per K.
    c   Per-action final-window MPJPE_cal: grouped bars across K levels.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "figures"))
from _paper_style import apply_paper_style, ROLE_COLORS, PALETTE  # noqa: E402


def color_for(role: str) -> str:
    """Map legacy role names to the unified ROLE_COLORS / PALETTE entries."""
    mapping = {
        "fab":         ROLE_COLORS["FAB"],
        "no":          ROLE_COLORS["WEAK"],
        "threshold":   PALETTE["neutral_mid"],
        "neutral_mid": PALETTE["neutral_mid"],
    }
    return mapping[role]

K_DATA_ROOT = REPO / "_remote_data" / "pin_motion_v2_K_sweep"
K5_DATA_ROOT = REPO / "_remote_data" / "pin_motion_v2_section25_W50"
FIG_OUT = REPO / "figures" / "regenerated" / "section25_K_mechanism"

K_VALUES = (3, 5, 7, 10)
W_TRUNC = 15  # K=5 W=50 data truncated to first 15 windows for honest match

ACTIONS = (1, 5, 15)
ACTION_LABELS = {1: "wave (a01)", 5: "punch (a05)", 15: "kick (a15)"}

# Distinct K colours -- light-to-dark blue gradient + red highlight for K=10
K_COLOR = {
    3:  "#9CC4E4",
    5:  color_for("fab"),
    7:  "#1E5A9A",
    10: color_for("no"),
}
K_MARKER = {3: "v", 5: "o", 7: "s", 10: "^"}


# ----------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------


def _load_run(path: Path) -> tuple[int, int, int, list[dict]]:
    """Return (K_GN, action, seed, per_window_records[:W_TRUNC])."""
    raw = json.loads(path.read_text())
    cfg = raw.get("config", {})
    K = int(cfg.get("iekf_K", -1))
    action = int(raw["action"])
    seed = int(raw["seeds"][0])
    pw = raw["ladder"][0]["seed_results"][0]["per_window"]
    return K, action, seed, pw[:W_TRUNC]


def _load_all() -> dict[tuple[int, int], list[list[dict]]]:
    """Return {(K, action) -> list[per_window]} across seeds."""
    cells: dict[tuple[int, int], list[list[dict]]] = defaultdict(list)

    # K=3, 7, 10 from the K_GN sweep folder
    for f in sorted(K_DATA_ROOT.glob("K_*_seed_*_act_*_eps_20_W_15.json")):
        K, act, _seed, pw = _load_run(f)
        if K in K_VALUES and act in ACTIONS:
            cells[(K, act)].append(pw)

    # K=5 from the W=50 canonical run, truncated to W_TRUNC
    for f in sorted(K5_DATA_ROOT.glob("seed_*_act_*_eps_20_W_50.json")):
        K, act, _seed, pw = _load_run(f)
        if K == 5 and act in ACTIONS:
            cells[(5, act)].append(pw)

    return cells


def _stack(arrs: list[list[dict]], key: str) -> np.ndarray:
    """Stack a per-window field across runs into shape (n_runs, W_TRUNC)."""
    out = np.full((len(arrs), W_TRUNC), np.nan, dtype=float)
    for i, run in enumerate(arrs):
        for w_idx, win in enumerate(run[:W_TRUNC]):
            v = win.get(key)
            if v is not None:
                out[i, w_idx] = float(v)
    return out


# ----------------------------------------------------------------------------
# Panels
# ----------------------------------------------------------------------------


def _panel_scatter(ax, cells: dict[tuple[int, int], list[list[dict]]]) -> None:
    """Lead panel: probe-fit vs motion-error, colour = K."""
    for K in K_VALUES:
        x_all, y_all = [], []
        for act in ACTIONS:
            runs = cells.get((K, act), [])
            if not runs:
                continue
            mpjpe_cal = _stack(runs, "mpjpe_cal_vs_gt")
            elbo = _stack(runs, "vi_final_elbo")
            # x = -ELBO  (higher = worse probe fit; reader sees lower=better)
            x_all.append(-elbo.flatten())
            y_all.append(mpjpe_cal.flatten())
        if not x_all:
            continue
        x = np.concatenate(x_all)
        y = np.concatenate(y_all)
        good = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[good], y[good], color=K_COLOR[K], marker=K_MARKER[K],
                   s=18, alpha=0.45, edgecolors="none",
                   label=f"$K_\\mathrm{{GN}}={K}$")
    ax.set_xlabel(r"probe-fit  $-\mathcal{L}_{\mathrm{ELBO}}$  (lower = better)")
    ax.set_ylabel("MPJPE$_\\mathrm{cal}$ vs ground truth (m)")
    # Panel sub-label as inset (formal title comes from LaTeX caption).
    ax.text(0.0, 1.02, "a   Decoupling: probe fit vs motion outcome",
            transform=ax.transAxes,
            fontsize=plt.rcParams['axes.titlesize'],
            fontweight="bold", ha="left", va="bottom")
    ax.set_xscale("symlog", linthresh=1e-4)


def _panel_recovery(ax, cells: dict[tuple[int, int], list[list[dict]]]) -> None:
    """Pooled per-window recovery fraction by K."""
    w = np.arange(W_TRUNC)
    for K in K_VALUES:
        runs = []
        for act in ACTIONS:
            runs.extend(cells.get((K, act), []))
        if not runs:
            continue
        cal = _stack(runs, "mpjpe_cal_vs_gt")
        unc = _stack(runs, "mpjpe_uncal_vs_gt")
        ora = _stack(runs, "mpjpe_oracle_vs_gt")
        eps = 1e-12
        denom = np.where(np.abs(unc - ora) < eps, np.nan, unc - ora)
        rec = (unc - cal) / denom
        mean = np.nanmean(rec, axis=0)
        ax.plot(w, mean, color=K_COLOR[K], lw=1.8, marker=K_MARKER[K],
                ms=4, label=f"$K_\\mathrm{{GN}}={K}$")
    ax.axhline(0.30, color=color_for("threshold"), lw=1.0, ls="--",
               label=r"$\mathrm{PASS}_{T1}=0.30$")
    ax.axhline(0.0, color=color_for("neutral_mid"), lw=0.6, ls=":")
    ax.set_xlabel("deployment window $w$")
    ax.set_ylabel(r"pooled $r_\mathrm{motion}(w)$")
    ax.text(0.0, 1.02, r"b   Recovery trajectory by $K_\mathrm{GN}$",
            transform=ax.transAxes,
            fontsize=plt.rcParams['axes.titlesize'],
            fontweight="bold", ha="left", va="bottom")
    ax.set_xlim(0, W_TRUNC - 1)


def _panel_final_bars(ax,
                      cells: dict[tuple[int, int], list[list[dict]]]) -> None:
    """Grouped bar chart: final-window MPJPE per (action, K)."""
    n_actions = len(ACTIONS)
    n_K = len(K_VALUES)
    x = np.arange(n_actions)
    bar_w = 0.8 / n_K

    for k_idx, K in enumerate(K_VALUES):
        means, sds = [], []
        for act in ACTIONS:
            runs = cells.get((K, act), [])
            if not runs:
                means.append(np.nan); sds.append(0.0); continue
            cal = _stack(runs, "mpjpe_cal_vs_gt")
            terminal = cal[:, -1]
            terminal = terminal[np.isfinite(terminal)]
            means.append(float(np.mean(terminal)) if terminal.size else np.nan)
            sds.append(float(np.std(terminal)) if terminal.size else 0.0)
        offsets = (k_idx - (n_K - 1) / 2) * bar_w
        ax.bar(x + offsets, means, width=bar_w * 0.95,
               yerr=sds, color=K_COLOR[K],
               edgecolor="black", linewidth=0.4,
               capsize=2, error_kw=dict(lw=0.7, capthick=0.7),
               label=f"$K_\\mathrm{{GN}}={K}$")
    ax.set_xticks(x)
    ax.set_xticklabels([ACTION_LABELS[a] for a in ACTIONS], fontsize=11)
    ax.set_ylabel("MPJPE$_\\mathrm{cal}$ at $w=14$ (m)")
    ax.text(0.0, 1.02, r"c   Final-window error by action $\times$ $K_\mathrm{GN}$",
            transform=ax.transAxes,
            fontsize=plt.rcParams['axes.titlesize'],
            fontweight="bold", ha="left", va="bottom")


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------


def main() -> None:
    apply_paper_style(font_size=11)  # on-page ~7.5 bp at f=0.683

    if not K_DATA_ROOT.is_dir():
        raise FileNotFoundError(
            f"missing {K_DATA_ROOT}; run "
            f"`bash scripts/fetch_remote_data.sh pin_motion_v2_K_sweep`"
        )

    cells = _load_all()
    counts = {k: len(v) for k, v in sorted(cells.items())}
    print(f"loaded cells (K, action) -> n_runs:  {counts}")

    # 3x1 vertical stack: each panel renders ~full-linewidth wide at print
    # (no horizontal compression), comfortable height. figsize ~5.5 x 7.5 in.
    fig, axes = plt.subplots(3, 1, figsize=(5.8, 7.8),
                             gridspec_kw={"hspace": 0.85})
    _panel_scatter(axes[0], cells)
    _panel_recovery(axes[1], cells)
    _panel_final_bars(axes[2], cells)

    # Single shared legend at the top of the figure (deduplicated across panels).
    seen, handles, labels = set(), [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in seen:
                handles.append(h)
                labels.append(lab)
                seen.add(lab)
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, 1.00), ncol=len(handles),
               frameon=False, fontsize=11, handlelength=1.6,
               columnspacing=1.2)

    # Suptitle dropped — figure title is supplied by the LaTeX caption.
    fig.tight_layout()

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(FIG_OUT) + ".pdf", bbox_inches="tight")
    fig.savefig(str(FIG_OUT) + ".svg", bbox_inches="tight")
    fig.savefig(str(FIG_OUT) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {FIG_OUT}.pdf + .svg + .png")


if __name__ == "__main__":
    main()

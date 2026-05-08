#!/usr/bin/env python3
"""Plot 50w × 5-seed MRR hybrid trajectories (fab/weak/no_prior)."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODE_COLORS = {
    "fabrication_scale": "#1f77b4",
    "weak_gaussian": "#ff7f0e",
    "no_prior": "#2ca02c",
}
MODE_LABEL = {
    "fabrication_scale": "fab",
    "weak_gaussian": "weak (isotropic RMS — MRR: ≡ fab)",
    "no_prior": "no_prior",
}
# fab plotted with thick line, weak with thin dashed + markers so both visible
# when overlapping (byte-identical on MRR by design: fab_std is already isotropic).
MODE_STYLE = {
    "fabrication_scale": dict(lw=3.0, ls="-",  marker=None, zorder=2),
    "weak_gaussian":     dict(lw=1.2, ls="--", marker="o", ms=3.5, markevery=3, zorder=3),
    "no_prior":          dict(lw=2.0, ls="-",  marker=None, zorder=2),
}
# Enforce a drawing order: fab first (underneath), weak on top with markers,
# no_prior separate. Dict insertion order is honored by matplotlib.
DRAW_ORDER = ["fabrication_scale", "weak_gaussian", "no_prior"]


def harvest(run_dir: Path) -> dict[str, np.ndarray]:
    """Return per-mode arrays of shape (n_seeds, n_windows)."""
    per_mode: dict[str, list[list[float]]] = defaultdict(list)
    per_mode_cal: dict[str, list[list[float]]] = defaultdict(list)
    per_mode_w: dict[str, list[list[float]]] = defaultdict(list)
    oracle_per_seed: list[float] = []
    for sf in sorted(run_dir.glob("seed_*.json")):
        d = json.loads(sf.read_text())
        oracle_per_seed.append(float(d.get("oracle_acc", float("nan"))))
        for mk, wins in d.items():
            if not mk.startswith("mode_") or not isinstance(wins, list):
                continue
            mode = mk.replace("mode_", "")
            per_mode[mode].append([w["acc_true"] for w in wins])
            per_mode_cal[mode].append([w["acc_cal"] for w in wins])
            per_mode_w[mode].append([w.get("w_shrink_mean", float("nan")) for w in wins])
    return {
        "uncal": {m: np.asarray(v) for m, v in per_mode.items()},
        "cal":   {m: np.asarray(v) for m, v in per_mode_cal.items()},
        "w_bar": {m: np.asarray(v) for m, v in per_mode_w.items()},
        "oracle": float(np.nanmean(oracle_per_seed)),
    }


def _mean_sem(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = a.mean(axis=0)
    sem = a.std(axis=0, ddof=0) / math.sqrt(a.shape[0])
    return mean, sem


def main() -> None:
    out_dir = Path("outputs/mrr_pilot_signed_hybrid_hybrid_5seed_w50")
    data = harvest(out_dir)
    n_windows = next(iter(data["uncal"].values())).shape[1]
    w_axis = np.arange(n_windows)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)

    # Panel (a): acc_uncal vs acc_cal per mode
    ax = axes[0, 0]
    for mode in DRAW_ORDER:
        if mode not in data["cal"]:
            continue
        col = MODE_COLORS[mode]
        style = MODE_STYLE[mode]
        m_cal, s_cal = _mean_sem(data["cal"][mode])
        m_unc, _ = _mean_sem(data["uncal"][mode])
        ax.fill_between(w_axis, m_cal - s_cal, m_cal + s_cal, alpha=0.18, color=col)
        ax.plot(w_axis, m_cal, color=col, label=f"{MODE_LABEL[mode]} (cal)", **style)
        ax.plot(w_axis, m_unc, color=col, lw=0.9, ls=":", alpha=0.65)
    ax.axhline(data["oracle"], color="k", lw=1.0, ls=":", label=f"oracle = {data['oracle']:.3f}")
    ax.set_ylabel("test accuracy")
    ax.set_title("(a) MRR hybrid-σ: cal (solid/dashed) vs uncal (dotted)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel (b): Δ = acc_cal - acc_uncal per mode (cumulative improvement)
    ax = axes[0, 1]
    for mode in DRAW_ORDER:
        if mode not in data["cal"]:
            continue
        col = MODE_COLORS[mode]
        style = MODE_STYLE[mode]
        delta = data["cal"][mode] - data["uncal"][mode]
        m, s = _mean_sem(delta)
        ax.fill_between(w_axis, m - s, m + s, alpha=0.18, color=col)
        ax.plot(w_axis, m, color=col, label=MODE_LABEL[mode], **style)
    ax.axhline(0.0, color="k", lw=0.7, ls="--")
    ax.set_ylabel("Δ = acc_cal − acc_uncal")
    ax.set_title("(b) per-window calibration gain")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel (c): Kalman-gain w_shrink per mode
    ax = axes[1, 0]
    for mode in DRAW_ORDER:
        if mode not in data["w_bar"]:
            continue
        col = MODE_COLORS[mode]
        style = MODE_STYLE[mode]
        a = data["w_bar"][mode]
        m, s = _mean_sem(a)
        ax.fill_between(w_axis, m - s, m + s, alpha=0.18, color=col)
        ax.plot(w_axis, m, color=col, label=MODE_LABEL[mode], **style)
    ax.set_xlabel("window w")
    ax.set_ylabel(r"$\bar w_{\mathrm{shrink}} = \sigma_{\mathrm{prior}}^2 / (\sigma_{\mathrm{prior}}^2 + \sigma_{\mathrm{eff}}^2)$")
    ax.set_title("(c) mean Kalman-gain over dims")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)

    # Panel (d): paired Δ per seed at a few windows (w = 0, 9, 24, 49)
    ax = axes[1, 1]
    snap_w = [0, 9, 24, 49]
    width = 0.22
    modes = list(data["cal"].keys())
    x = np.arange(len(snap_w))
    for i, mode in enumerate(modes):
        delta = data["cal"][mode] - data["uncal"][mode]
        m = delta[:, snap_w].mean(axis=0)
        s = delta[:, snap_w].std(axis=0, ddof=0) / math.sqrt(delta.shape[0])
        ax.bar(x + (i - 1) * width, m, width, yerr=s, capsize=3,
               color=MODE_COLORS[mode], label=MODE_LABEL[mode])
    ax.axhline(0.0, color="k", lw=0.7, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([f"w={w}" for w in snap_w])
    ax.set_xlabel("snapshot window")
    ax.set_ylabel("Δ (5-seed mean ± SEM)")
    ax.set_title("(d) Δ at milestone windows")
    ax.grid(axis="y", alpha=0.25)

    plt.suptitle(
        f"MRR signed-hybrid calibration — 5 seeds × 50 windows × 3 modes  "
        f"(θ_step_std = 0.03 rad, θ_rms@w50 ≈ 0.21 rad)",
        y=1.0,
    )
    plt.tight_layout()

    fig_path = Path("outputs/mrr_pilot_signed_hybrid_hybrid_5seed_w50/fig_50w.png")
    plt.savefig(fig_path, dpi=140, bbox_inches="tight")
    print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()

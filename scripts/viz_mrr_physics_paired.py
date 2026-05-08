#!/usr/bin/env python3
"""Paired FROZEN-vs-PHYSICS_RELAY viz on 10w and 50w MRR hybrid.

Panels:
  (a) acc_cal trajectories per mode, FROZEN (dashed) vs PHYSICS_RELAY (solid),
      with oracle horizontal dashed line.
  (b) Δ = acc_cal(PHYSICS) - acc_cal(FROZEN) trajectories; mean ± SEM band.
  (c) w_shrink_mean trajectories (shows σ_prior→σ_post contraction).
  (d) floor_fired count per mode (bar chart): FROZEN vs PHYSICS.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODE_COLORS = {
    "fabrication_scale": "#1f77b4",
    "weak_gaussian":     "#ff7f0e",
    "no_prior":          "#2ca02c",
}
MODE_LABEL = {
    "fabrication_scale": "fab",
    "weak_gaussian":     "weak",
    "no_prior":          "no_prior",
}
DRAW_ORDER = ["fabrication_scale", "weak_gaussian", "no_prior"]


def harvest(run_dir: Path) -> dict[str, object]:
    """Return per-mode arrays of shape (n_seeds, n_windows) for cal/uncal/w_shrink/floor."""
    per_mode_cal: dict[str, list[list[float]]] = defaultdict(list)
    per_mode_unc: dict[str, list[list[float]]] = defaultdict(list)
    per_mode_w:   dict[str, list[list[float]]] = defaultdict(list)
    per_mode_fl:  dict[str, list[list[int]]]   = defaultdict(list)
    oracle = []
    for sf in sorted(run_dir.glob("seed_*.json")):
        d = json.loads(sf.read_text())
        oracle.append(float(d.get("oracle_acc", float("nan"))))
        for mk, wins in d.items():
            if not mk.startswith("mode_") or not isinstance(wins, list):
                continue
            mode = mk.replace("mode_", "")
            per_mode_cal[mode].append([w["acc_cal"] for w in wins])
            per_mode_unc[mode].append([w["acc_true"] for w in wins])
            per_mode_w[mode].append([w.get("w_shrink_mean", float("nan")) for w in wins])
            per_mode_fl[mode].append([int(w.get("floor_fired", 0)) for w in wins])
    return {
        "cal":    {m: np.asarray(v) for m, v in per_mode_cal.items()},
        "uncal":  {m: np.asarray(v) for m, v in per_mode_unc.items()},
        "w_bar":  {m: np.asarray(v) for m, v in per_mode_w.items()},
        "floor":  {m: np.asarray(v) for m, v in per_mode_fl.items()},
        "oracle": float(np.nanmean(oracle)) if oracle else float("nan"),
        "n_seeds": len(oracle),
    }


def _mean_sem(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = a.mean(axis=0)
    sem = a.std(axis=0, ddof=0) / math.sqrt(a.shape[0])
    return mean, sem


def _paired_delta(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Paired difference mean/SEM, assuming same seed ordering and same shape."""
    n_common = min(a.shape[0], b.shape[0])
    d = b[:n_common] - a[:n_common]
    mean = d.mean(axis=0)
    sem = d.std(axis=0, ddof=0) / math.sqrt(d.shape[0])
    return mean, sem


def main(
    frozen_dir: Path,
    physics_dir: Path,
    out_path: Path,
    title_tag: str = "",
) -> None:
    A = harvest(frozen_dir)
    B = harvest(physics_dir)
    modes = [m for m in DRAW_ORDER if m in A["cal"] and m in B["cal"]]
    n_windows = next(iter(A["cal"].values())).shape[1]
    w_axis = np.arange(n_windows)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)

    # (a) acc_cal: FROZEN (dashed) vs PHYSICS (solid)
    ax = axes[0, 0]
    for mode in modes:
        col = MODE_COLORS[mode]
        mA, sA = _mean_sem(A["cal"][mode])
        mB, sB = _mean_sem(B["cal"][mode])
        ax.fill_between(w_axis, mB - sB, mB + sB, alpha=0.18, color=col)
        ax.plot(w_axis, mA, color=col, lw=1.6, ls="--", label=f"{MODE_LABEL[mode]} (FROZEN)")
        ax.plot(w_axis, mB, color=col, lw=2.4, ls="-",  label=f"{MODE_LABEL[mode]} (PHYSICS)")
    ax.axhline(A["oracle"], color="k", lw=0.9, ls=":", label=f"oracle={A['oracle']:.3f}")
    ax.set_xlabel("window w")
    ax.set_ylabel("acc_cal (test)")
    ax.set_title("(a) FROZEN vs PHYSICS_RELAY — acc_cal per mode")
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    ax.grid(alpha=0.25)

    # (b) paired Δ per window
    ax = axes[0, 1]
    for mode in modes:
        col = MODE_COLORS[mode]
        m, s = _paired_delta(A["cal"][mode], B["cal"][mode])
        ax.fill_between(w_axis, m - s, m + s, alpha=0.18, color=col)
        ax.plot(w_axis, m, color=col, lw=2.0, label=MODE_LABEL[mode])
    ax.axhline(0.0, color="k", lw=0.7, ls="--")
    ax.set_xlabel("window w")
    ax.set_ylabel("Δ acc_cal = PHYSICS − FROZEN")
    ax.set_title("(b) paired Δ per window (n_seeds matches; SEM band)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (c) w_shrink
    ax = axes[1, 0]
    for mode in modes:
        col = MODE_COLORS[mode]
        mA, sA = _mean_sem(A["w_bar"][mode])
        mB, sB = _mean_sem(B["w_bar"][mode])
        ax.fill_between(w_axis, mB - sB, mB + sB, alpha=0.18, color=col)
        ax.plot(w_axis, mA, color=col, lw=1.6, ls="--", label=f"{MODE_LABEL[mode]} (FROZEN)")
        ax.plot(w_axis, mB, color=col, lw=2.4, ls="-",  label=f"{MODE_LABEL[mode]} (PHYSICS)")
    ax.set_xlabel("window w")
    ax.set_ylabel(r"$\bar w_{\mathrm{shrink}}$")
    ax.set_title("(c) Kalman gain per mode")
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    ax.grid(alpha=0.25)

    # (d) floor_fired per mode
    ax = axes[1, 1]
    x = np.arange(len(modes))
    width = 0.38
    fA = [A["floor"][m].sum(axis=1).mean() for m in modes]
    fB = [B["floor"][m].sum(axis=1).mean() for m in modes]
    fAs = [A["floor"][m].sum(axis=1).std(ddof=0)/math.sqrt(A["floor"][m].shape[0]) for m in modes]
    fBs = [B["floor"][m].sum(axis=1).std(ddof=0)/math.sqrt(B["floor"][m].shape[0]) for m in modes]
    ax.bar(x - width/2, fA, width, yerr=fAs, capsize=3, label="FROZEN",
           color="#888888", edgecolor="black")
    ax.bar(x + width/2, fB, width, yerr=fBs, capsize=3, label="PHYSICS",
           color="#4477aa", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels([MODE_LABEL[m] for m in modes])
    ax.set_ylabel(f"# floor-fired per seed (max = {n_windows})")
    ax.set_title("(d) safety-floor rollbacks per seed")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    plt.suptitle(
        f"FROZEN vs PHYSICS_RELAY — {title_tag}  "
        f"(n_seeds: FROZEN={A['n_seeds']}, PHYSICS={B['n_seeds']}; "
        f"σ_step=0.03 rad, oracle={A['oracle']:.3f})",
        y=1.0,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--frozen-dir", type=Path, required=True)
    p.add_argument("--physics-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--title-tag", type=str, default="hybrid σ-controller")
    args = p.parse_args()
    main(args.frozen_dir, args.physics_dir, args.out, args.title_tag)

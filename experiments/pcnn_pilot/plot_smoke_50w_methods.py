"""Compare PCNN 50-window calibration across three methods.

Reads three JSONs (kalman-pool, adaptive-probes, sign-breaking) and renders
a 2-panel comparison:

  (left)  MNIST accuracy vs window: oracle (green), uncal (red, shared),
          three cal curves — one per method.
  (right) Recovery % vs window per method (capped for readability).

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot.plot_smoke_50w_methods \
        --root outputs/pcnn_pilot_hybrid/smoke_50w_methods_remote \
        --output outputs/pcnn_pilot_hybrid/smoke_50w_methods_remote/compare_50w.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHODS = [
    ("kalman-pool", "tab:orange", "o", "kalman-pool"),
    ("adaptive-probes", "tab:purple", "^", "adaptive-probes (P=500)"),
    ("sign-breaking", "tab:blue", "s", "sign-breaking (Δλ=0.5 nm)"),
]


def load_method(root: Path, method: str) -> dict:
    f = root / method / f"smoke_50w_{method}.json"
    with open(f) as g:
        return json.load(g)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rec-clip", type=float, default=100.0,
                        help="Clip recovery %% y-axis to ±this (for readability)")
    args = parser.parse_args()

    data = {m[0]: load_method(args.root, m[0]) for m in METHODS}
    first = next(iter(data.values()))
    oracle = first["accuracy_oracle"]
    n_windows = first["n_windows"]
    ws = np.arange(n_windows)

    # All methods share the same drift/obs/test seed → shared uncal curve.
    uncal = np.array([w["accuracy_uncal"]
                      for w in first["seeds"][0]["windows"]])

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))

    ax = axes[0]
    ax.axhline(oracle, color="tab:green", lw=2.0,
               label=f"oracle = {oracle:.3f}", zorder=3)
    ax.axhline(0.10, color="grey", lw=1.0, ls=":", alpha=0.6,
               label="MNIST random floor = 0.10")
    ax.plot(ws, uncal, "-", color="tab:red", lw=1.8,
            label="uncal (z_ref + drift)", zorder=2)

    for method, color, marker, label in METHODS:
        d = data[method]
        cal = np.array([w["accuracy_cal"]
                        for w in d["seeds"][0]["windows"]])
        ax.plot(ws, cal, "-" + marker, color=color, lw=1.8, markersize=5.0,
                label=f"cal — {label}", zorder=2, markevery=max(1, n_windows // 25))

    ax.set_xlabel("window index $w$  (σ=0.03 rad/win, IID Brownian, N=3136)")
    ax.set_ylabel("MNIST test accuracy")
    ax.set_title(
        f"PCNN Hybrid (K={first['kernel_size']}, Cout={first['out_channels']})"
        f"  —  50-window calibration, single seed per method"
    )
    ax.set_xticks(np.arange(0, n_windows, 5))
    ax.set_ylim(0.05, 0.95)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=9)

    # Recovery % panel
    ax = axes[1]
    ax.axhline(100.0, color="tab:green", lw=1.0, ls="--", alpha=0.5,
               label="perfect recovery")
    ax.axhline(0.0, color="k", lw=0.8)

    for method, color, marker, label in METHODS:
        d = data[method]
        cal = np.array([w["accuracy_cal"]
                        for w in d["seeds"][0]["windows"]])
        denom = oracle - uncal
        rec = np.where(np.abs(denom) > 1e-6, (cal - uncal) / denom * 100.0, 0.0)
        rec_clipped = np.clip(rec, -args.rec_clip, 120.0)
        ax.plot(ws, rec_clipped, "-" + marker, color=color, lw=1.8,
                markersize=5.0, label=label,
                markevery=max(1, n_windows // 25))

    ax.set_xlabel("window index $w$")
    ax.set_ylabel(f"recovery %   (cal − uncal) / (oracle − uncal) × 100  [clipped to ±{args.rec_clip:.0f}]")
    ax.set_title("Per-window calibration gain")
    ax.set_xticks(np.arange(0, n_windows, 5))
    ax.set_ylim(-args.rec_clip, 120)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", framealpha=0.95, fontsize=9)

    fig.suptitle(
        "PCNN §2.3 three-method comparison  —  sign-breaking attacks "
        "cos-symmetry (w=9 rec ≈ 80%), kalman-pool & adaptive-probes collapse by w=9",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"wrote {args.output}")

    # Tabular dump for the log
    print(f"\noracle = {oracle:.4f}, n_windows = {n_windows}")
    hdr = f"{'w':>3}  {'uncal':>7}"
    for method, _, _, _ in METHODS:
        hdr += f"  {method[:13]:>13}"
    print(hdr)
    for w in ws:
        row = f"{w:>3}  {uncal[w]:>7.4f}"
        for method, _, _, _ in METHODS:
            cal_w = data[method]["seeds"][0]["windows"][w]["accuracy_cal"]
            row += f"  {cal_w:>13.4f}"
        print(row)


if __name__ == "__main__":
    main()

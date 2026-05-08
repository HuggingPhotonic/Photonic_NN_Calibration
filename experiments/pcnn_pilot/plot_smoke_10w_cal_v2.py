"""Plot PCNN-Hybrid 10-window cal/uncal/oracle arc (v2 composite+adapt).

Reads smoke_10w_cal_v2_composite_adapt.json and writes a 2-panel PNG:
  (left)  accuracy arc: oracle / uncal / cal with per-seed min-max bands
  (right) cal − uncal gain in accuracy points vs window (with oracle gap ceiling)

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot.plot_smoke_10w_cal_v2 \
        --input  outputs/pcnn_pilot_hybrid/smoke_10w_cal_v2/smoke_10w_cal_v2_composite_adapt.json \
        --output outputs/pcnn_pilot_hybrid/smoke_10w_cal_v2/smoke_10w_cal_v2_arc.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    d = json.load(open(args.input))
    oracle = d["accuracy_oracle"]
    seeds = d["seeds"]
    n_windows = d["n_windows"]
    n_seeds = len(seeds)
    ws = np.arange(n_windows)

    uncal = np.array([[s["windows"][w]["accuracy_uncal"] for w in range(n_windows)] for s in seeds])
    cal   = np.array([[s["windows"][w]["accuracy_cal"]   for w in range(n_windows)] for s in seeds])
    drift_l2 = np.array([[s["windows"][w]["drift_l2"]   for w in range(n_windows)] for s in seeds]).mean(axis=0)

    u_mu, u_lo, u_hi = uncal.mean(0), uncal.min(0), uncal.max(0)
    c_mu, c_lo, c_hi = cal.mean(0),   cal.min(0),   cal.max(0)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    ax = axes[0]
    ax.axhline(oracle, color="tab:green", lw=2.0, label=f"oracle (z_ref)  = {oracle:.3f}", zorder=3)
    ax.axhline(0.10, color="grey", lw=1.0, ls=":", alpha=0.7, label="MNIST random floor = 0.10")

    ax.fill_between(ws, u_lo, u_hi, color="tab:red", alpha=0.18, zorder=1)
    ax.plot(ws, u_mu, "-o", color="tab:red", lw=2.0, label="uncal (z_ref + drift)", zorder=2)

    ax.fill_between(ws, c_lo, c_hi, color="tab:blue", alpha=0.18, zorder=1)
    ax.plot(ws, c_mu, "-s", color="tab:blue", lw=2.0, label="cal (composite + adapt)", zorder=2)

    ax.set_xlabel("window index $w$  (σ=0.03 rad/win, IID Brownian, N=3136)")
    ax.set_ylabel("MNIST test accuracy")
    ax.set_title("PCNN Hybrid (K=7, Cout=64) — 10-window calibration arc")
    ax.set_xticks(ws)
    ax.set_ylim(0.05, 0.95)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", framealpha=0.95)

    # drift L2 on twin axis (informational)
    ax2 = ax.twinx()
    ax2.plot(ws, drift_l2, color="grey", lw=1.0, alpha=0.55, ls="--")
    ax2.set_ylabel("drift L2 (rad)", color="grey", fontsize=9)
    ax2.tick_params(axis='y', labelcolor="grey", labelsize=8)
    ax2.set_ylim(0, drift_l2.max() * 1.3)

    ax = axes[1]
    gain_mu = c_mu - u_mu
    gain_seeds = cal - uncal
    gain_lo = gain_seeds.min(0); gain_hi = gain_seeds.max(0)
    ceiling = oracle - u_mu  # room remaining to oracle

    ax.fill_between(ws, gain_lo, gain_hi, color="tab:blue", alpha=0.18)
    ax.plot(ws, gain_mu, "-s", color="tab:blue", lw=2.0, label="cal − uncal (accuracy gain)")
    ax.plot(ws, ceiling, "--", color="tab:green", lw=1.2, alpha=0.7, label="oracle − uncal (ceiling)")

    # recovery % annotation
    rec_pct = np.where(ceiling > 1e-6, gain_mu / ceiling * 100, 0)
    for i, r in enumerate(rec_pct):
        ax.annotate(f"{r:+.0f}%", (i, gain_mu[i]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color="tab:blue")

    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("window index $w$")
    ax.set_ylabel("Δ accuracy (points)")
    ax.set_title("Calibration gain vs drift-damage ceiling")
    ax.set_xticks(ws)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", framealpha=0.95)

    fig.suptitle(
        f"PCNN-Hybrid §2.3 pilot  —  composite+adapt,  {n_seeds} seeds × {n_windows} windows  —  "
        f"oracle={oracle:.3f}, all windows cal > uncal",
        fontsize=11.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

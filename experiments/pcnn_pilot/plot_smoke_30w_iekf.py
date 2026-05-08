"""Plot iekf-sign (30w) against the 3-method sign-breaking 50w runs.

Renders a 2-panel comparison:
  (left)  accuracy vs window: oracle, uncal (shared), three old methods +
          new iekf-sign
  (right) recovery % per window (clipped)

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot.plot_smoke_30w_iekf \
        --iekf-json outputs/pcnn_pilot_hybrid/smoke_30w_iekf_local/smoke_50w_iekf-sign.json \
        --methods-root outputs/pcnn_pilot_hybrid/smoke_50w_methods_remote \
        --output outputs/pcnn_pilot_hybrid/smoke_30w_iekf_local/compare_iekf_vs_3methods.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OLD_METHODS = [
    ("kalman-pool", "tab:orange", "o"),
    ("adaptive-probes", "tab:purple", "^"),
    ("sign-breaking", "tab:blue", "s"),
]


def load_json(p: Path) -> dict:
    with open(p) as f:
        return json.load(f)


def acc_arrays(rec: dict) -> tuple[np.ndarray, np.ndarray]:
    ws = rec["seeds"][0]["windows"]
    return (
        np.array([w["accuracy_uncal"] for w in ws]),
        np.array([w["accuracy_cal"] for w in ws]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iekf-json", type=Path, required=True)
    parser.add_argument("--methods-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rec-clip", type=float, default=100.0)
    args = parser.parse_args()

    iekf = load_json(args.iekf_json)
    old = {
        m: load_json(args.methods_root / m / f"smoke_50w_{m}.json")
        for m, _, _ in OLD_METHODS
    }

    oracle = iekf["accuracy_oracle"]
    n_iekf = iekf["n_windows"]          # 30
    n_old = next(iter(old.values()))["n_windows"]  # 50
    w_iekf = np.arange(n_iekf)
    w_old = np.arange(n_old)

    uncal_iekf, cal_iekf = acc_arrays(iekf)
    uncal_old = acc_arrays(next(iter(old.values())))[0]  # all old share drift

    # ——— Regime boundaries (see MRR derivation: t1=t2=0.9, α=0.98) ———
    # FWHM_θ = 2(1-t1t2α)/√(t1t2α) = 0.464 rad; HWHM = 0.232 rad.
    # σ_step = 0.03; w_lin ≈ (HWHM/σ_step)² − 1 ≈ 58, w_fwhm ≈ 238.
    # Task-info floor: from measured uncal curve, crosses 0.12 at w≈14.
    W_TASK_FLOOR = 14
    W_LIN_HWHM = 58

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))

    ax = axes[0]
    ax.axvspan(0, W_TASK_FLOOR, alpha=0.12, color="tab:green", zorder=0,
               label=f"informative regime (uncal > floor, w ≤ {W_TASK_FLOOR})")
    ax.axvline(W_TASK_FLOOR, color="tab:green", lw=1.0, ls="--", alpha=0.7,
               zorder=1)
    ax.axhline(oracle, color="tab:green", lw=2.0, zorder=3,
               label=f"oracle = {oracle:.3f}")
    ax.axhline(0.10, color="grey", lw=1.0, ls=":", alpha=0.6,
               label="MNIST random floor = 0.10")
    ax.plot(w_old, uncal_old, "-", color="tab:red", lw=1.8,
            label="uncal (z_ref + drift)", zorder=2)

    # old three
    for m, color, marker in OLD_METHODS:
        _, cal = acc_arrays(old[m])
        ax.plot(w_old, cal, "-" + marker, color=color, lw=1.6, markersize=4.5,
                label=f"cal — {m}", alpha=0.75, zorder=2,
                markevery=max(1, n_old // 25))

    # new iekf-sign
    ax.plot(w_iekf, cal_iekf, "-D", color="tab:cyan", lw=2.2, markersize=6.0,
            label="cal — iekf-sign (Δλ=0.5 nm, 3 iter)",
            zorder=4, markevery=max(1, n_iekf // 20))

    ax.set_xlabel("window index $w$  (σ=0.03 rad/win, N=3136)")
    ax.set_ylabel("MNIST test accuracy")
    ax.set_title(
        f"PCNN Hybrid K=7 Cout=64  —  iekf-sign (30w) vs prior 3 methods (50w)"
    )
    ax.set_xticks(np.arange(0, n_old, 5))
    ax.set_ylim(0.05, 0.95)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=8.5)

    # Recovery panel
    ax = axes[1]
    ax.axvspan(0, W_TASK_FLOOR, alpha=0.12, color="tab:green", zorder=0,
               label=f"informative regime (w ≤ {W_TASK_FLOOR})")
    ax.axvline(W_TASK_FLOOR, color="tab:green", lw=1.0, ls="--", alpha=0.7,
               zorder=1)
    ax.axhline(100.0, color="tab:green", lw=1.0, ls="--", alpha=0.5,
               label="perfect recovery")
    ax.axhline(0.0, color="k", lw=0.8)

    for m, color, marker in OLD_METHODS:
        un, ca = acc_arrays(old[m])
        denom = oracle - un
        rec = np.where(np.abs(denom) > 1e-6, (ca - un) / denom * 100.0, 0.0)
        rec_c = np.clip(rec, -args.rec_clip, 120.0)
        ax.plot(w_old, rec_c, "-" + marker, color=color, lw=1.6, markersize=4.5,
                label=m, alpha=0.75, markevery=max(1, n_old // 25))

    denom = oracle - uncal_iekf
    rec_iekf = np.where(np.abs(denom) > 1e-6,
                        (cal_iekf - uncal_iekf) / denom * 100.0, 0.0)
    rec_iekf_c = np.clip(rec_iekf, -args.rec_clip, 120.0)
    ax.plot(w_iekf, rec_iekf_c, "-D", color="tab:cyan", lw=2.2, markersize=6.0,
            label="iekf-sign", markevery=max(1, n_iekf // 20))

    ax.set_xlabel("window index $w$")
    ax.set_ylabel(f"recovery %  [clipped to ±{args.rec_clip:.0f}]")
    ax.set_title("Per-window calibration gain")
    ax.set_xticks(np.arange(0, n_old, 5))
    ax.set_ylim(-args.rec_clip, 120)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", framealpha=0.95, fontsize=8.5)

    fig.suptitle(
        f"Regime: per-ring σ_step=0.03 rad ≪ MRR HWHM=0.232 rad (hit at w≈{W_LIN_HWHM}); "
        f"uncal reaches MNIST random floor at w≈{W_TASK_FLOOR}  —  "
        "'informative regime' shaded. IEKF decay past w>15 is chain-bias, not physics.",
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"wrote {args.output}")

    # Tabular dump
    print(f"\noracle = {oracle:.4f}")
    print(f"{'w':>3}  {'uncal':>7}  {'iekf-sign':>10}  "
          f"{'sign-brk':>9}  {'kalman':>8}  {'ad-probe':>9}")
    for w in range(n_iekf):
        row = f"{w:>3}  {uncal_iekf[w]:>7.4f}  {cal_iekf[w]:>10.4f}"
        for m, _, _ in OLD_METHODS:
            _, ca = acc_arrays(old[m])
            row += f"  {ca[w]:>9.4f}"
        print(row)


if __name__ == "__main__":
    main()

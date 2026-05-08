"""§2.5 σ_fab change comparison — old σ=0.05 vs new σ=0.0953 at the §11.9
winning condition (seed 10835, ε=5, W=5).

Compares the four §11.8 reframed-metric-family numbers + parameter
recovery diagnostic. Single-seed at this stage (Nandi N=5 sensitivity
in flight to confirm).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_smoke(json_path: Path) -> dict:
    d = json.load(open(json_path))
    sr = d["ladder"][0]["seed_results"][0]
    f = sr["final"]; r = sr["recovery"]
    return {
        "pred_gain": f["pred_gain"],
        "om_gain": f["om_gain"],
        "d_eff_proxy": f["d_eff_proxy"],
        "mpjpe_cal_vs_gt": f["mpjpe_cal_vs_gt"],
        "mpjpe_oracle_vs_gt": f["mpjpe_oracle_vs_gt"],
        "mpjpe_uncal_vs_gt": f["mpjpe_uncal_vs_gt"],
        "eta_mzi": r["eta_mzi"],
    }


def main():
    OLD = ROOT / "logs/pin_motion_pilot/stage1b_v2_kalman_smoke_eps5_W15_omgain_action1_20260425_031226.json"
    NEW = ROOT / "logs/pin_motion_pilot/stage1b_fab_sigma_sensitivity_action1_20260425_234659.json"
    OUT = ROOT / "experiments/figures/pin_motion_section25_fab_sigma_compare.png"

    # OLD JSON has W=1 + W=5 in ladder; pick W=5
    old_d = json.load(open(OLD))
    old_w5 = next(r for r in old_d["ladder"] if int(r["W"]) == 5)
    old_sr = old_w5["seed_results"][0]
    f_old = old_sr["final"]; r_old = old_sr["recovery"]
    OLD_M = {
        "pred_gain": f_old["pred_gain"], "om_gain": f_old["om_gain"],
        "d_eff_proxy": f_old["d_eff_proxy"],
        "mpjpe_cal_vs_gt": f_old["mpjpe_cal_vs_gt"],
        "mpjpe_oracle_vs_gt": f_old["mpjpe_oracle_vs_gt"],
        "mpjpe_uncal_vs_gt": f_old["mpjpe_uncal_vs_gt"],
        "eta_mzi": r_old["eta_mzi"],
    }
    NEW_M = load_smoke(NEW)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle(
        "§2.5 PIN motion — σ_fab change sensitivity (single seed=10835, ε=5, W=5)\n"
        "old σ=0.05 (no physics) vs new σ=0.0953 (Clements/Reck FDTD MC)",
        fontsize=12, fontweight="bold",
    )

    # Panel A: P2/P3 gains (should be > 0; higher = better)
    ax = axes[0]
    metrics = ["pred_gain (P2)", "om_gain (P3)"]
    old_vals = [OLD_M["pred_gain"], OLD_M["om_gain"]]
    new_vals = [NEW_M["pred_gain"], NEW_M["om_gain"]]
    x = np.arange(len(metrics)); w = 0.35
    ax.bar(x - w/2, old_vals, w, label="σ=0.05 (old, no physics)", color="C7", alpha=0.85)
    ax.bar(x + w/2, new_vals, w, label="σ=0.0953 (new, FDTD MC)", color="C0", alpha=0.85)
    ax.axhline(0.30, color="gray", ls="--", lw=1, alpha=0.7)
    ax.text(1.4, 0.32, "P2 PASS (0.30)", fontsize=8, color="gray", ha="right")
    ax.axhline(0.20, color="gray", ls=":", lw=1, alpha=0.7)
    ax.text(1.4, 0.22, "P3 PASS (0.20)", fontsize=8, color="gray", ha="right")
    for i, (o, n) in enumerate(zip(old_vals, new_vals)):
        delta_pct = (n - o) / abs(o) * 100
        ax.text(i, max(o, n) + 0.04, f"Δ {delta_pct:+.1f}%",
                ha="center", fontsize=9, fontweight="bold",
                color="green" if delta_pct > 0 else "red")
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_ylabel("gain (higher = better)")
    ax.set_title("(A) P2/P3 — primary calibration metrics", fontsize=10)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: MPJPE-vs-GT triple
    ax = axes[1]
    triple = ["uncal", "oracle", "cal"]
    old_vals = [OLD_M["mpjpe_uncal_vs_gt"], OLD_M["mpjpe_oracle_vs_gt"], OLD_M["mpjpe_cal_vs_gt"]]
    new_vals = [NEW_M["mpjpe_uncal_vs_gt"], NEW_M["mpjpe_oracle_vs_gt"], NEW_M["mpjpe_cal_vs_gt"]]
    x = np.arange(len(triple)); w = 0.35
    ax.bar(x - w/2, old_vals, w, label="σ=0.05", color="C7", alpha=0.85)
    ax.bar(x + w/2, new_vals, w, label="σ=0.0953", color="C0", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(triple)
    ax.set_ylabel("MPJPE vs GT (m, lower = better)")
    ax.set_title("(B) P4 — MPJPE-vs-GT triple (descriptive)", fontsize=10)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    # Annotate cal change
    delta_cal = (NEW_M["mpjpe_cal_vs_gt"] - OLD_M["mpjpe_cal_vs_gt"]) / OLD_M["mpjpe_cal_vs_gt"] * 100
    ax.annotate(f"cal Δ {delta_cal:+.1f}%", xy=(2 + w/2, NEW_M["mpjpe_cal_vs_gt"]),
                xytext=(1.5, max(old_vals + new_vals) * 1.2), fontsize=9,
                color="green" if delta_cal < 0 else "red", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8))

    # Panel C: parameter-space recovery diagnostic (P1 null)
    ax = axes[2]
    metrics = ["d_eff_proxy (P5)", "η_mzi (P1, null)"]
    old_vals = [OLD_M["d_eff_proxy"], OLD_M["eta_mzi"]]
    new_vals = [NEW_M["d_eff_proxy"], NEW_M["eta_mzi"]]
    # Use 2 separate subplots-in-one via twin axis trick
    ax2 = ax.twinx()
    ax.bar([0 - w/2], [old_vals[0]], w, label="σ=0.05", color="C7", alpha=0.85)
    ax.bar([0 + w/2], [new_vals[0]], w, label="σ=0.0953", color="C0", alpha=0.85)
    ax2.bar([1 - w/2], [old_vals[1]], w, color="C7", alpha=0.85)
    ax2.bar([1 + w/2], [new_vals[1]], w, color="C0", alpha=0.85)
    ax.axhline(0, color="black", lw=0.5)
    ax2.axhline(0, color="black", lw=0.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(metrics)
    ax.set_ylabel("d_eff_proxy (higher = more contraction)", color="C0", fontsize=9)
    ax2.set_ylabel("η_mzi (param recovery, pre-committed null)", color="C3", fontsize=9)
    ax.set_title("(C) P5 + P1 (param recovery null both σ)", fontsize=10)
    ax.tick_params(axis="y", labelcolor="C0")
    ax2.tick_params(axis="y", labelcolor="C3")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

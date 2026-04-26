"""§11.13 Yan-aligned ε-ladder recovery figure.

Reads merged Yan-aligned Nandi JSON, plots:
  Panel A: pred_recovered_frac vs ε (1, 5, 20) at W=5, mean ± SD across N=5 seeds
  Panel B: mpjpe_recovered_frac vs ε
  Panel C: MPJPE-vs-GT triple (oracle/uncal/cal) at each ε
  Panel D: shrink_w mean across ε
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_merged(path: Path) -> dict[tuple[float, int], dict]:
    d = json.loads(path.read_text())
    out = {}
    for row in d["ladder"]:
        out[(float(row["eps_scale"]), int(row["W"]))] = row["seed_results"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", default=str(
        ROOT / "experiments/figures/pin_motion_section25_yan_aligned_ladder.png"))
    args = ap.parse_args()

    cond = load_merged(Path(args.in_path))
    eps_list = sorted(set(k[0] for k in cond))
    if not eps_list:
        print("no data")
        return

    # Aggregate per ε at W=5 (the §11.13 paper config)
    pred_rec_mean = []; pred_rec_sd = []
    mpjpe_rec_mean = []; mpjpe_rec_sd = []
    mpjpe_orc_mean = []; mpjpe_unc_mean = []; mpjpe_cal_mean = []
    mpjpe_orc_sd = []; mpjpe_unc_sd = []; mpjpe_cal_sd = []
    shrink_mean = []; shrink_sd = []
    n_per_eps = []
    for eps in eps_list:
        srs = cond.get((eps, 5), [])
        if not srs:
            continue
        pr = np.array([s["final"]["pred_recovered_frac"] for s in srs])
        mr = np.array([s["final"]["mpjpe_recovered_frac"] for s in srs])
        mo = np.array([s["final"]["mpjpe_oracle_vs_gt"] for s in srs])
        mu = np.array([s["final"]["mpjpe_uncal_vs_gt"] for s in srs])
        mc = np.array([s["final"]["mpjpe_cal_vs_gt"] for s in srs])
        sw = np.array([s["final"]["shrink_w_mean"] for s in srs])
        n_per_eps.append(len(srs))
        pred_rec_mean.append(pr.mean()); pred_rec_sd.append(pr.std(ddof=1) if len(pr) > 1 else 0)
        mpjpe_rec_mean.append(mr.mean()); mpjpe_rec_sd.append(mr.std(ddof=1) if len(mr) > 1 else 0)
        mpjpe_orc_mean.append(mo.mean()); mpjpe_orc_sd.append(mo.std(ddof=1) if len(mo) > 1 else 0)
        mpjpe_unc_mean.append(mu.mean()); mpjpe_unc_sd.append(mu.std(ddof=1) if len(mu) > 1 else 0)
        mpjpe_cal_mean.append(mc.mean()); mpjpe_cal_sd.append(mc.std(ddof=1) if len(mc) > 1 else 0)
        shrink_mean.append(sw.mean()); shrink_sd.append(sw.std(ddof=1) if len(sw) > 1 else 0)

    eps_arr = np.array(eps_list[:len(pred_rec_mean)])
    physical_mrad = eps_arr * 1.5  # σ_drift_block = 0.0015 → 1.5 mrad/win at ε=1

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.suptitle(
        f"§11.13 Yan-aligned ε ladder — recovery_frac (N={n_per_eps[0]} seeds)\n"
        "σ_drift_block = 1.5 mrad/win (Bogaerts 2020 SiN baseline); W=5; basis-aware shrinkage",
        fontsize=12, fontweight="bold")

    # Panel A: pred_recovered_frac
    ax = axes[0, 0]
    ax.errorbar(eps_arr, pred_rec_mean, yerr=pred_rec_sd, fmt="o-", lw=2,
                markersize=10, capsize=5, color="C0",
                label=f"pred_recovered_frac (N={n_per_eps[0]})")
    ax.axhline(0.30, color="gray", ls="--", lw=1, alpha=0.7)
    ax.text(eps_arr[-1], 0.32, "PASS_T1 (0.30)", ha="right", fontsize=8, color="gray")
    ax.axhline(0, color="black", ls=":", lw=0.5, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xticks(eps_arr); ax.set_xticklabels([f"{e:.0f}\n({m:.1f} mrad)" for e, m in zip(eps_arr, physical_mrad)])
    ax.set_xlabel(r"drift scale $\varepsilon$ (× Yan baseline 1.5 mrad/win)")
    ax.set_ylabel(r"pred_recovered_frac (1.0 = full recovery)")
    ax.set_title("(A) Held-out probe MSE recovery (P2 PCNN-aligned)", fontsize=10)
    ax.legend(loc="best", fontsize=9); ax.grid(alpha=0.3)

    # Panel B: mpjpe_recovered_frac
    ax = axes[0, 1]
    ax.errorbar(eps_arr, mpjpe_rec_mean, yerr=mpjpe_rec_sd, fmt="o-", lw=2,
                markersize=10, capsize=5, color="C2",
                label="mpjpe_recovered_frac")
    ax.axhline(0.30, color="green", ls="--", lw=1, alpha=0.7)
    ax.text(eps_arr[-1], 0.32, "PASS_T1 (0.30)", ha="right", fontsize=8, color="green")
    ax.axhline(0.20, color="orange", ls="--", lw=1, alpha=0.7)
    ax.text(eps_arr[-1], 0.22, "PASS_T2 (0.20)", ha="right", fontsize=8, color="orange")
    ax.axhline(0, color="black", ls=":", lw=0.5, alpha=0.5)
    ax.set_xscale("log"); ax.set_xticks(eps_arr); ax.set_xticklabels([f"{e:.0f}" for e in eps_arr])
    ax.set_xlabel(r"drift scale $\varepsilon$")
    ax.set_ylabel(r"mpjpe_recovered_frac")
    ax.set_title("(B) MPJPE-vs-GT recovery (PRIMARY §11.13 metric)", fontsize=10)
    ax.legend(loc="best", fontsize=9); ax.grid(alpha=0.3)

    # Panel C: MPJPE triple
    ax = axes[1, 0]
    width = 0.25
    x = np.arange(len(eps_arr))
    ax.bar(x - width, mpjpe_orc_mean, width, yerr=mpjpe_orc_sd, color="C2", label="oracle (z_ref)", capsize=3)
    ax.bar(x,         mpjpe_unc_mean, width, yerr=mpjpe_unc_sd, color="C7", label="uncal (z_drifted)", capsize=3)
    ax.bar(x + width, mpjpe_cal_mean, width, yerr=mpjpe_cal_sd, color="C0", label="cal (corrected)", capsize=3)
    ax.set_xticks(x); ax.set_xticklabels([f"ε={e:.0f}\n({m:.1f}mrad)" for e, m in zip(eps_arr, physical_mrad)])
    ax.set_ylabel("MPJPE vs GT (m, lower=better)")
    ax.set_title("(C) MPJPE-vs-GT triple per ε", fontsize=10)
    ax.legend(loc="upper left", fontsize=9); ax.grid(axis="y", alpha=0.3)

    # Panel D: shrink_w
    ax = axes[1, 1]
    ax.errorbar(eps_arr, shrink_mean, yerr=shrink_sd, fmt="o-", lw=2,
                markersize=10, capsize=5, color="C3")
    ax.axhline(0.5, color="gray", ls=":", lw=0.5, alpha=0.5)
    ax.text(eps_arr[-1], 0.52, "neutral 0.5", ha="right", fontsize=8, color="gray")
    ax.set_xscale("log"); ax.set_xticks(eps_arr); ax.set_xticklabels([f"{e:.0f}" for e in eps_arr])
    ax.set_xlabel(r"drift scale $\varepsilon$")
    ax.set_ylabel("shrink_w (J-S weight)")
    ax.set_title("(D) Calibration confidence (shrink_w)", fontsize=10)
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140, bbox_inches="tight", facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

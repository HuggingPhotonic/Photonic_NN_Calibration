"""Plot RMSE / PSNR / SSIM × MNIST / Fashion-MNIST for the 50w × 5-seed
PCNN reconstruction calibration (Nandi job 29622).

Reads the sidecar full_metrics.json files (call_log shape: oracle + 2×N
calls = uncal/cal pairs) under
``outputs/pcnn_pilot_hybrid_remote_50w_recon_metrics/{mnist,fashion_mnist}/seed_*/``.

Output: 6-panel figure (RMSE / PSNR / SSIM rows × MNIST / Fashion cols)
plus a column showing all-three normalised q (1.0 = oracle).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load(pattern: str):
    """Returns dict of stacked arrays for cal/uncal × {rmse,psnr,ssim} +
    oracle metrics dict.
    """
    out_cal = {"rmse": [], "psnr": [], "ssim": []}
    out_unc = {"rmse": [], "psnr": [], "ssim": []}
    oracle = None
    for p in sorted(glob.glob(pattern)):
        log = json.load(open(p))["call_log"]
        if oracle is None:
            oracle = log[0]
        # log[1:] is alternating uncal/cal
        for k in ("rmse", "psnr", "ssim"):
            unc_seed = [log[1 + 2*i][k] for i in range((len(log) - 1) // 2)]
            cal_seed = [log[2 + 2*i][k] for i in range((len(log) - 1) // 2)]
            out_unc[k].append(unc_seed)
            out_cal[k].append(cal_seed)
    out_cal = {k: np.array(v) for k, v in out_cal.items()}
    out_unc = {k: np.array(v) for k, v in out_unc.items()}
    return out_cal, out_unc, oracle


def _band(ax, x, arr, color, label, ls="-", lw=2, alpha_band=0.15):
    mean, lo, hi = arr.mean(0), arr.min(0), arr.max(0)
    ax.fill_between(x, lo, hi, color=color, alpha=alpha_band)
    ax.plot(x, mean, color=color, linewidth=lw, linestyle=ls, label=label)


def main() -> None:
    cM, uM, oM = _load("outputs/pcnn_pilot_hybrid_remote_50w_recon_metrics/mnist/seed_*/smoke_50w_iekf-sign.full_metrics.json")
    cF, uF, oF = _load("outputs/pcnn_pilot_hybrid_remote_50w_recon_metrics/fashion_mnist/seed_*/smoke_50w_iekf-sign.full_metrics.json")
    n = cM["rmse"].shape[1]
    x = np.arange(n)

    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    metrics = [
        ("rmse", "RMSE  (lower=better)", False),
        ("psnr", "PSNR (dB)", True),
        ("ssim", "SSIM",      True),
    ]

    for row, (mkey, ylabel, higher_better) in enumerate(metrics):
        # MNIST col
        ax = axes[row, 0]
        _band(ax, x, cM[mkey], "tab:blue", "cal")
        _band(ax, x, uM[mkey], "tab:blue", "uncal", ls="--", lw=1.4, alpha_band=0.08)
        ax.axhline(oM[mkey], color="k", linestyle=":", linewidth=1.2,
                   label=f"oracle={oM[mkey]:.3f}")
        ax.set_xlabel("window")
        ax.set_ylabel(ylabel)
        ax.set_title(f"({chr(ord('a')+row*2)}) MNIST  —  {mkey.upper()}")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)

        # Fashion col
        ax = axes[row, 1]
        _band(ax, x, cF[mkey], "tab:orange", "cal")
        _band(ax, x, uF[mkey], "tab:orange", "uncal", ls="--", lw=1.4, alpha_band=0.08)
        ax.axhline(oF[mkey], color="k", linestyle=":", linewidth=1.2,
                   label=f"oracle={oF[mkey]:.3f}")
        ax.set_xlabel("window")
        ax.set_ylabel(ylabel)
        ax.set_title(f"({chr(ord('a')+row*2+1)}) Fashion  —  {mkey.upper()}")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)

        # Normalised q = quality / oracle, both datasets
        ax = axes[row, 2]
        if higher_better:
            qM = cM[mkey] / oM[mkey]
            qF = cF[mkey] / oF[mkey]
        else:
            qM = oM[mkey] / cM[mkey]
            qF = oF[mkey] / cF[mkey]
        _band(ax, x, qM, "tab:blue",   "MNIST cal/oracle"   if higher_better else "MNIST oracle/cal")
        _band(ax, x, qF, "tab:orange", "Fashion cal/oracle" if higher_better else "Fashion oracle/cal")
        ax.axhline(1.0, color="k", linestyle=":", linewidth=1)
        ax.set_xlabel("window")
        ax.set_ylabel("q  (1.0 = oracle)")
        ax.set_title(f"normalised  —  {mkey.upper()}")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_ylim(0.0, 1.05)

    plt.tight_layout()
    out = Path("outputs/pcnn_pilot_hybrid_remote_50w_recon_metrics/recon_metrics_3x3.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")

    # Print segment summary table
    print()
    for label, m_cal, m_unc, ora in [("MNIST", cM, uM, oM), ("Fashion", cF, uF, oF)]:
        print(f"--- {label}  (oracle: rmse={ora['rmse']:.4f}  psnr={ora['psnr']:.2f}  ssim={ora['ssim']:.3f}) ---")
        for seg, slc in [("early(0-9)",slice(0,10)),("mid(20-29)",slice(20,30)),("late(40-49)",slice(40,50))]:
            row = []
            for mk in ("rmse","psnr","ssim"):
                cm = float(m_cal[mk][:,slc].mean())
                cs = float(m_cal[mk][:,slc].mean(1).std())
                row.append(f"{mk}={cm:.4f}±{cs:.4f}")
            print(f"  {seg:<12} cal: {'  '.join(row)}")


if __name__ == "__main__":
    main()

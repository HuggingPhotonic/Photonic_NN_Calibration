"""Visualize the local 10-window PIN-FashionMNIST RECON smoke.

Six-panel dashboard:
  a. RMSE trajectory — uncal / cal / oracle
  b. PSNR trajectory — uncal / cal / oracle
  c. Δ(uncal − cal) per window with rec% annotation (>0 = improvement)
  d. SSIM trajectory — uncal / cal / oracle
  e. Shrinkage weights w̄_mzi vs w̄_mrr
  f. VI steps + drift L2 trajectory (twin-y)

Single seed for the local smoke; the Nandi 50w × 5-seed ablation will
produce a follow-up ±1σ-band viz mirroring `viz_nandi_fashion_prior_abl.py`.

Usage:
    PYTHONPATH=. python -m experiments.pin_pilot.viz_local_smoke_recon \
        --json experiments/pin_pilot/artifacts/local_smoke_10w_recon/smoke_10w_recon.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150,
    "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "legend.fontsize": 8,
})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json", type=Path,
        default=Path("experiments/pin_pilot/artifacts/local_smoke_10w_recon/smoke_10w_recon.json"),
    )
    parser.add_argument("--out", type=Path, default=None,
                        help="Output PNG (default: <json_dir>/viz_local_smoke_recon.png)")
    args = parser.parse_args()

    with open(args.json) as f:
        d = json.load(f)
    out_path = args.out if args.out is not None else (
        args.json.parent / "viz_local_smoke_recon.png"
    )

    seed_data = d["seeds"][0]
    windows = seed_data["windows"]
    W = len(windows)
    ww = np.arange(W)

    rmse_oracle = float(d["rmse_oracle"])
    psnr_oracle = float(d["psnr_oracle"])
    ssim_oracle = float(d["ssim_oracle"])

    rmse_u = np.array([w["rmse_uncal"] for w in windows])
    rmse_c = np.array([w["rmse_cal"] for w in windows])
    psnr_u = np.array([w["psnr_uncal"] for w in windows])
    psnr_c = np.array([w["psnr_cal"] for w in windows])
    ssim_u = np.array([w["ssim_uncal"] for w in windows])
    ssim_c = np.array([w["ssim_cal"] for w in windows])
    delta_uc = rmse_u - rmse_c
    rec_frac = np.where(
        np.abs(rmse_u - rmse_oracle) > 1e-9,
        (rmse_u - rmse_c) / (rmse_u - rmse_oracle),
        0.0,
    )
    shrink_mzi = np.array([w["shrink_w_mzi_mean"] for w in windows])
    shrink_mrr = np.array([w["shrink_w_mrr_mean"] for w in windows])
    vi_steps = np.array([w["vi_steps"] for w in windows])
    drift_l2 = np.array([w["drift_l2"] for w in windows])

    keep_map = d.get("keep_map", {})
    classes = ",".join(str(k) for k in keep_map.keys()) if keep_map else "?"

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(
        f"PIN-FashionMNIST §2.3 RECON smoke — local 10w × 1 seed   "
        f"(classes={{{classes}}}, oracle: rmse={rmse_oracle:.4f} / "
        f"psnr={psnr_oracle:.2f}dB / ssim={ssim_oracle:.4f})",
        fontsize=11, fontweight="bold",
    )

    # a. RMSE trajectory.
    ax = axes[0, 0]
    ax.plot(ww, rmse_u, "o-", color="#c62828", lw=1.6, label="uncal")
    ax.plot(ww, rmse_c, "o-", color="#2e7d32", lw=1.8, label="cal")
    ax.axhline(rmse_oracle, color="k", ls=":", lw=1.0,
               label=f"oracle={rmse_oracle:.4f}")
    ax.fill_between(ww, rmse_oracle, rmse_c, alpha=0.10, color="#2e7d32")
    ax.set_xlabel("window"); ax.set_ylabel("RMSE  (lower=better)")
    ax.set_title("a. RMSE trajectory — cal pulls back toward oracle")
    ax.legend(loc="upper left"); ax.grid(alpha=0.25)

    # b. PSNR trajectory.
    ax = axes[0, 1]
    ax.plot(ww, psnr_u, "o-", color="#c62828", lw=1.6, label="uncal")
    ax.plot(ww, psnr_c, "o-", color="#2e7d32", lw=1.8, label="cal")
    ax.axhline(psnr_oracle, color="k", ls=":", lw=1.0,
               label=f"oracle={psnr_oracle:.2f}dB")
    ax.set_xlabel("window"); ax.set_ylabel("PSNR (dB)  (higher=better)")
    ax.set_title("b. PSNR trajectory")
    ax.legend(loc="lower left"); ax.grid(alpha=0.25)

    # c. Δ(uncal − cal) per window + rec% annotation.
    ax = axes[0, 2]
    bars = ax.bar(ww, delta_uc, width=0.7, color="#2e7d32", alpha=0.55,
                  edgecolor="#1b5e20")
    ax.axhline(0, color="k", lw=0.8)
    for i, (b, r) in enumerate(zip(bars, rec_frac)):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.002,
                f"{r*100:.0f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("window"); ax.set_ylabel("Δ RMSE = uncal − cal")
    ax.set_title("c. Calibration gain per window  (label = rec% of uncal-oracle gap)")
    ax.grid(alpha=0.25, axis="y")
    ymax = float(delta_uc.max()) * 1.25 if delta_uc.size else 0.1
    ax.set_ylim(-ymax * 0.05, ymax)

    # d. SSIM trajectory.
    ax = axes[1, 0]
    ax.plot(ww, ssim_u, "o-", color="#c62828", lw=1.6, label="uncal")
    ax.plot(ww, ssim_c, "o-", color="#2e7d32", lw=1.8, label="cal")
    ax.axhline(ssim_oracle, color="k", ls=":", lw=1.0,
               label=f"oracle={ssim_oracle:.4f}")
    ax.set_xlabel("window"); ax.set_ylabel("SSIM  (higher=better)")
    ax.set_title("d. SSIM trajectory — perceptual similarity")
    ax.legend(loc="lower left"); ax.grid(alpha=0.25)
    ax.set_ylim(0.6, 1.0)

    # e. Shrinkage weights.
    ax = axes[1, 1]
    ax.plot(ww, shrink_mzi, "o-", color="#1565c0", lw=1.6, label="w̄_mzi (128 dims)")
    ax.plot(ww, shrink_mrr, "s-", color="#ef6c00", lw=1.6, label="w̄_mrr (1 dim)")
    ax.axhline(1.0, color="k", ls=":", lw=0.6, alpha=0.5)
    ax.axhline(0.0, color="k", ls=":", lw=0.6, alpha=0.5)
    ax.set_xlabel("window"); ax.set_ylabel("shrinkage weight  σ_pri²/(σ_pri²+σ_post²)")
    ax.set_title("e. Per-block shrinkage weight — high w̄ ⇒ posterior trusted")
    ax.legend(loc="lower right"); ax.grid(alpha=0.25)
    ax.set_ylim(-0.05, 1.05)

    # f. VI steps + drift L2 (twin-y).
    ax = axes[1, 2]
    ax.bar(ww, vi_steps, width=0.7, color="#9e9e9e", alpha=0.5, label="VI steps")
    ax.axhline(d.get("vi_max_steps", 1000), color="red", ls=":", lw=0.8,
               alpha=0.6, label=f"max_steps={d.get('vi_max_steps', 1000)}")
    ax.set_xlabel("window"); ax.set_ylabel("VI steps", color="#616161")
    ax.tick_params(axis="y", labelcolor="#616161")
    ax.set_title("f. VI convergence + cumulative drift L2")
    ax2 = ax.twinx()
    ax2.plot(ww, drift_l2, "v-", color="#5d4037", lw=1.8, label="drift L2")
    ax2.set_ylabel("drift L2 (rad)", color="#5d4037")
    ax2.tick_params(axis="y", labelcolor="#5d4037")
    ax.legend(loc="upper left", fontsize=7)
    ax2.legend(loc="lower right", fontsize=7)
    ax.grid(alpha=0.25, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, bbox_inches="tight")
    print(f"wrote {out_path}")

    # Console summary.
    print()
    print(f"  oracle: rmse={rmse_oracle:.4f}  psnr={psnr_oracle:.2f}dB  ssim={ssim_oracle:.4f}")
    print(f"  uncal: rmse μ={rmse_u.mean():.4f} ({rmse_u.min():.4f}-{rmse_u.max():.4f})")
    print(f"  cal:   rmse μ={rmse_c.mean():.4f} ({rmse_c.min():.4f}-{rmse_c.max():.4f})")
    print(f"  Δ(u−c) μ={delta_uc.mean():+.4f}  rec% μ={rec_frac.mean()*100:5.1f}%  "
          f"min/max=[{rec_frac.min()*100:.0f}%, {rec_frac.max()*100:.0f}%]")


if __name__ == "__main__":
    main()

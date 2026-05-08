"""Quick visualization of the 10w MRR signed-hybrid RECON smoke result.

Reads outputs/mrr_pilot_signed_hybrid_recon_smoke/seed_000.json and plots
RMSE / PSNR trajectories across windows for {raw, frozen-committed, cal,
oracle}. PSNR is computed analytically as 20·log10(1/RMSE) since pixels
are in [0, 1].

Sign convention: run_recon.py monkey-patches evaluate_accuracy → -RMSE,
so all "acc_*" fields in the JSON are NEGATIVE RMSE — we flip-sign here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt


def _rmse_to_psnr(rmse: float) -> float:
    if rmse <= 0:
        return float("inf")
    return 20.0 * math.log10(1.0 / rmse)


def main() -> None:
    smoke_dir = Path("outputs/mrr_pilot_signed_hybrid_recon_smoke")
    out_path = smoke_dir / "smoke_recon_trajectories.png"

    with open(smoke_dir / "seed_000.json") as f:
        d = json.load(f)

    oracle_rmse = -float(d["oracle_acc"])
    raw_rmse = [-float(x) for x in d["acc_raw_per_window"]]

    windows = d["mode_fabrication_scale"]  # list of per-window dicts
    n_w = len(windows)
    xs = list(range(n_w))
    rmse_true = [-float(w["acc_true"]) for w in windows]    # frozen / committed only
    rmse_cal = [-float(w["acc_cal"]) for w in windows]      # committed + win-cal
    floor_fired = [bool(w.get("floor_fired", False)) for w in windows]

    psnr_true = [_rmse_to_psnr(r) for r in rmse_true]
    psnr_cal = [_rmse_to_psnr(r) for r in rmse_cal]
    psnr_raw = [_rmse_to_psnr(r) for r in raw_rmse]
    psnr_oracle = _rmse_to_psnr(oracle_rmse)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # --- Panel A: RMSE trajectory ---
    ax = axes[0]
    ax.plot(xs, raw_rmse, ":", color="grey", lw=1.2, label="raw drift (no control)")
    ax.plot(xs, rmse_true, "o-", color="#d65f5f", lw=1.5, ms=4,
            label="frozen (committed only)")
    ax.plot(xs, rmse_cal, "s-", color="#3b7dd8", lw=1.6, ms=4,
            label="cal (committed + win-cal)")
    ax.axhline(oracle_rmse, ls="--", color="black", lw=1.0, label=f"oracle ({oracle_rmse:.3f})")
    # Mark floor-fired windows
    for i, fired in enumerate(floor_fired):
        if fired:
            ax.scatter([i], [rmse_cal[i]], s=80, facecolor="none",
                       edgecolor="black", lw=1.5, zorder=5)
    ax.set_xlabel("window")
    ax.set_ylabel("RMSE (pixel, [0,1])")
    ax.set_title("Fashion-MNIST recon — MRR signed-hybrid (1 seed, PHY+IEKF+offset=0.15)")
    ax.set_ylim(0, max(raw_rmse + [0.1]) * 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    # --- Panel B: PSNR trajectory (informative units for paper) ---
    ax = axes[1]
    ax.plot(xs, psnr_raw, ":", color="grey", lw=1.2, label="raw drift")
    ax.plot(xs, psnr_true, "o-", color="#d65f5f", lw=1.5, ms=4, label="frozen")
    ax.plot(xs, psnr_cal, "s-", color="#3b7dd8", lw=1.6, ms=4, label="cal")
    ax.axhline(psnr_oracle, ls="--", color="black", lw=1.0,
               label=f"oracle ({psnr_oracle:.1f} dB)")
    ax.set_xlabel("window")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("PSNR — higher is better")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    sigma = float(d.get("theta_step_std_rad", float("nan")))
    fig.suptitle(
        f"§2.3 regression smoke — n_w={n_w}, σ_drift={sigma:.3f}, "
        f"Δ_mean(cal-frozen)={sum(rmse_true)/n_w - sum(rmse_cal)/n_w:+.3f}",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    print(f"wrote {out_path}")
    print(f"oracle:   RMSE={oracle_rmse:.3f}  PSNR={psnr_oracle:.2f} dB")
    print(
        f"frozen:   mean RMSE={sum(rmse_true)/n_w:.3f}  "
        f"mean PSNR={sum(psnr_true)/n_w:.2f} dB"
    )
    print(
        f"cal:      mean RMSE={sum(rmse_cal)/n_w:.3f}  "
        f"mean PSNR={sum(psnr_cal)/n_w:.2f} dB"
    )
    print(
        f"raw:      mean RMSE={sum(raw_rmse)/n_w:.3f}  "
        f"mean PSNR={sum(psnr_raw)/n_w:.2f} dB"
    )
    delta = sum(rmse_true)/n_w - sum(rmse_cal)/n_w
    gap = sum(rmse_true)/n_w - oracle_rmse
    print(f"recovery: Δ={delta:+.3f}   recovery_ratio={delta/gap:.1%} of (frozen-oracle) gap")


if __name__ == "__main__":
    main()

"""Visualize the Nandi §2.3 RECON PriorMode ablation (15 tasks = 3 modes × 5 seeds × 50 windows).

Mirrors `viz_nandi_fashion_prior_abl.py` (classification) for the recon
task — replace accuracy with RMSE/PSNR/SSIM, keep the 3-mode comparison
structure. Pass `--art` to point at a specific artifact dir; defaults to
the most recent `nandi_*_recon_*` directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150,
                     "font.size": 9, "axes.titlesize": 10,
                     "axes.labelsize": 9, "legend.fontsize": 8})

ROOT = Path(__file__).resolve().parents[2]
ART_PARENT = ROOT / "experiments" / "pin_pilot" / "artifacts"
MODES = [("fab", "#2e7d32"), ("weak", "#1565c0"), ("no_prior", "#c62828")]
SEEDS = range(5)


def latest_art_dir(pattern: str) -> Path:
    cands = sorted(ART_PARENT.glob(pattern))
    if not cands:
        raise SystemExit(f"No {pattern} dirs under {ART_PARENT}")
    return cands[-1]


def load(art: Path, mode: str, seed: int) -> dict:
    p = art / mode / f"seed_{seed:03d}" / "smoke_10w_recon.json"
    with open(p) as f:
        d = json.load(f)
    w = d["seeds"][0]["windows"]
    return {
        "rmse_uncal":   np.array([x["rmse_uncal"] for x in w]),
        "rmse_cal":     np.array([x["rmse_cal"]   for x in w]),
        "psnr_uncal":   np.array([x["psnr_uncal"] for x in w]),
        "psnr_cal":     np.array([x["psnr_cal"]   for x in w]),
        "ssim_uncal":   np.array([x["ssim_uncal"] for x in w]),
        "ssim_cal":     np.array([x["ssim_cal"]   for x in w]),
        "delta_rmse":   np.array([x["delta_rmse_uncal_minus_cal"] for x in w]),
        "delta_psnr":   np.array([x["delta_psnr_cal_minus_uncal"] for x in w]),
        "shrink_mzi":   np.array([x["shrink_w_mzi_mean"] for x in w]),
        "shrink_mrr":   np.array([x["shrink_w_mrr_mean"] for x in w]),
        "vi_steps":     np.array([x["vi_steps"] for x in w]),
        "drift_l2":     np.array([x["drift_l2"] for x in w]),
        "rmse_oracle":  d["rmse_oracle"],
        "psnr_oracle":  d["psnr_oracle"],
        "ssim_oracle":  d["ssim_oracle"],
        "dataset":      d.get("dataset", "?"),
        "image_size":   d.get("image_size", -1),
        "keep_map":     d.get("keep_map", {}),
        "vi_max_steps": d.get("vi_max_steps", 2000),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--art", type=Path, default=None,
                        help="Artifact dir; default = latest nandi_*_recon_* dir.")
    parser.add_argument("--pattern", type=str, default="nandi_*_recon_*",
                        help="Glob for finding the artifact dir.")
    args = parser.parse_args()

    art = args.art if args.art is not None else latest_art_dir(args.pattern)
    print(f"Loading from {art}")

    data = {m: [load(art, m, s) for s in SEEDS] for m, _ in MODES}
    rmse_oracle = data["fab"][0]["rmse_oracle"]
    psnr_oracle = data["fab"][0]["psnr_oracle"]
    ssim_oracle = data["fab"][0]["ssim_oracle"]
    dataset = data["fab"][0]["dataset"]
    image_size = data["fab"][0]["image_size"]
    keep_map = data["fab"][0]["keep_map"]
    vi_max = data["fab"][0]["vi_max_steps"]
    W = data["fab"][0]["rmse_cal"].size
    ww = np.arange(W)
    cls_str = ",".join(str(k) for k in keep_map.keys()) if keep_map else "?"

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(
        f"PIN-{dataset} §2.3 RECON PriorMode ablation — 3 modes × 5 seeds × {W} windows  "
        f"(image_size={image_size}, classes={{{cls_str}}}, "
        f"oracle: rmse={rmse_oracle:.4f} / psnr={psnr_oracle:.2f}dB / ssim={ssim_oracle:.4f})",
        fontsize=11, fontweight="bold")

    # a. RMSE: cal mean ± std by mode + uncal mean.
    ax = axes[0, 0]
    for mode, c in MODES:
        cs = np.stack([d["rmse_cal"] for d in data[mode]])
        mu, sd = cs.mean(0), cs.std(0)
        ax.plot(ww, mu, color=c, lw=1.8, label=f"cal {mode} (μ={mu.mean():.3f})")
        ax.fill_between(ww, mu - sd, mu + sd, color=c, alpha=0.15)
    us = np.stack([d["rmse_uncal"] for d in data["fab"]])
    ax.plot(ww, us.mean(0), "k--", lw=1.2, alpha=0.7, label=f"uncal μ={us.mean():.3f}")
    ax.fill_between(ww, us.mean(0) - us.std(0), us.mean(0) + us.std(0),
                    color="k", alpha=0.08)
    ax.axhline(rmse_oracle, color="k", ls=":", lw=0.8,
               label=f"oracle={rmse_oracle:.4f}")
    ax.set_xlabel("window"); ax.set_ylabel("RMSE  (lower=better)")
    ax.set_title("a. cal(mode) vs uncal vs oracle — mean ± 1σ over 5 seeds")
    ax.legend(loc="upper left", fontsize=7); ax.grid(alpha=0.25)

    # b. Δ RMSE (uncal − cal) per mode (positive = improvement).
    ax = axes[0, 1]
    for mode, c in MODES:
        ds = np.stack([d["delta_rmse"] for d in data[mode]])
        mu, sd = ds.mean(0), ds.std(0)
        ax.plot(ww, mu, color=c, lw=1.8,
                label=f"{mode} μ={mu.mean():+.3f}")
        ax.fill_between(ww, mu - sd, mu + sd, color=c, alpha=0.15)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("window"); ax.set_ylabel("Δ RMSE  =  uncal − cal")
    ax.set_title("b. Calibration gain in RMSE (positive = recovery)")
    ax.legend(fontsize=7); ax.grid(alpha=0.25)

    # c. PSNR trajectory.
    ax = axes[0, 2]
    for mode, c in MODES:
        cs = np.stack([d["psnr_cal"] for d in data[mode]])
        mu, sd = cs.mean(0), cs.std(0)
        ax.plot(ww, mu, color=c, lw=1.8, label=f"cal {mode}")
        ax.fill_between(ww, mu - sd, mu + sd, color=c, alpha=0.15)
    us = np.stack([d["psnr_uncal"] for d in data["fab"]])
    ax.plot(ww, us.mean(0), "k--", lw=1.2, alpha=0.7, label="uncal")
    ax.axhline(psnr_oracle, color="k", ls=":", lw=0.8,
               label=f"oracle={psnr_oracle:.2f}dB")
    ax.set_xlabel("window"); ax.set_ylabel("PSNR (dB)  (higher=better)")
    ax.set_title("c. PSNR trajectory")
    ax.legend(loc="lower left", fontsize=7); ax.grid(alpha=0.25)

    # d. SSIM trajectory.
    ax = axes[1, 0]
    for mode, c in MODES:
        cs = np.stack([d["ssim_cal"] for d in data[mode]])
        mu, sd = cs.mean(0), cs.std(0)
        ax.plot(ww, mu, color=c, lw=1.8, label=f"cal {mode}")
        ax.fill_between(ww, mu - sd, mu + sd, color=c, alpha=0.15)
    us = np.stack([d["ssim_uncal"] for d in data["fab"]])
    ax.plot(ww, us.mean(0), "k--", lw=1.2, alpha=0.7, label="uncal")
    ax.axhline(ssim_oracle, color="k", ls=":", lw=0.8,
               label=f"oracle={ssim_oracle:.4f}")
    ax.set_xlabel("window"); ax.set_ylabel("SSIM  (higher=better)")
    ax.set_title("d. SSIM trajectory — perceptual similarity")
    ax.legend(loc="lower left", fontsize=7); ax.grid(alpha=0.25)

    # e. shrinkage trajectory.
    ax = axes[1, 1]
    for mode, c in MODES:
        ws = np.stack([d["shrink_mzi"] for d in data[mode]])
        mu, sd = ws.mean(0), ws.std(0)
        ax.plot(ww, mu, color=c, lw=1.8, label=f"{mode}")
        ax.fill_between(ww, mu - sd, mu + sd, color=c, alpha=0.15)
    ax.axhline(0.7, color="green", ls=":", lw=0.8, alpha=0.7)
    ax.set_xlabel("window"); ax.set_ylabel("w̄_mzi")
    ax.set_title("e. MZI shrinkage weight (mean ± 1σ)")
    ax.legend(fontsize=7); ax.grid(alpha=0.25)
    ax.set_ylim(0, 1)

    # f. VI steps histogram.
    ax = axes[1, 2]
    bins = np.linspace(0, max(vi_max, 2000), 21)
    for mode, c in MODES:
        vs = np.concatenate([d["vi_steps"] for d in data[mode]])
        ax.hist(vs, bins=bins, color=c, alpha=0.45,
                label=f"{mode} μ={vs.mean():.0f}")
    ax.axvline(vi_max, color="red", ls=":", lw=0.8, alpha=0.6,
               label=f"max={vi_max}")
    ax.set_xlabel("VI steps"); ax.set_ylabel(f"count ({len(SEEDS)*W} windows/mode)")
    ax.set_title("f. VI convergence")
    ax.legend(fontsize=7); ax.grid(alpha=0.25, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = art / "viz_nandi_recon_abl.png"
    plt.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")

    # Machine-readable summary.
    summary = {"oracle": {"rmse": rmse_oracle, "psnr": psnr_oracle, "ssim": ssim_oracle},
               "dataset": dataset, "image_size": image_size, "keep_map": keep_map,
               "modes": {}}
    print()
    print("=== mode-level summary ===")
    for mode, _ in MODES:
        rc = np.stack([d["rmse_cal"] for d in data[mode]])
        ru = np.stack([d["rmse_uncal"] for d in data[mode]])
        pc = np.stack([d["psnr_cal"] for d in data[mode]])
        sc = np.stack([d["ssim_cal"] for d in data[mode]])
        dr = np.stack([d["delta_rmse"] for d in data[mode]])
        rec = (ru - rc) / np.maximum(ru - rmse_oracle, 1e-9)
        summary["modes"][mode] = {
            "cal_rmse_mean": float(rc.mean()), "cal_rmse_std": float(rc.std()),
            "uncal_rmse_mean": float(ru.mean()), "uncal_rmse_std": float(ru.std()),
            "cal_psnr_mean": float(pc.mean()), "cal_ssim_mean": float(sc.mean()),
            "delta_rmse_mean": float(dr.mean()), "delta_rmse_median": float(np.median(dr)),
            "recovery_mean": float(rec.mean()), "recovery_median": float(np.median(rec)),
        }
        m = summary["modes"][mode]
        print(f"  {mode:9s}  cal RMSE μ={m['cal_rmse_mean']:.4f}±{m['cal_rmse_std']:.4f}  "
              f"PSNR μ={m['cal_psnr_mean']:5.2f}dB  SSIM μ={m['cal_ssim_mean']:.3f}  "
              f"Δrmse μ={m['delta_rmse_mean']:+.4f}  rec μ={m['recovery_mean']*100:5.1f}%")
    sp = art / "summary.json"
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {sp}")


if __name__ == "__main__":
    main()

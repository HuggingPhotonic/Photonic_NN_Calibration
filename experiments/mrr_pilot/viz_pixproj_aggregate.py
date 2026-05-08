"""5-seed × 3-mode aggregated trajectory + recovery plot for §2.3 MRR pixproj run.

Reads outputs/mrr_recon_abl_pixproj_remote/M*/seed_*.json and produces:
  outputs/mrr_recon_abl_pixproj_remote/viz_aggregate.png

3 panels (one per mode), each shows:
  - per-window mean ± std for raw / frozen / cal / oracle (4 curves)
  - bottom: per-window mean recovery % across seeds
"""
from __future__ import annotations

import json
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("outputs/mrr_recon_abl_pixproj_remote")
OUT = ROOT / "viz_aggregate.png"
MODES = [("M1_fab_scale", "fabrication_scale"),
         ("M2_weak_gaussian", "weak_gaussian"),
         ("M3_no_prior", "no_prior")]


def load_mode(mode_dir: Path, mode_key: str):
    """Return arrays (n_seeds, n_w) of raw, frozen, cal, plus scalar oracle."""
    raws, frs, cls = [], [], []
    floor_count = []
    oracle_vals = []
    for j in sorted(mode_dir.glob("seed_*.json")):
        d = json.load(open(j))
        m_key = f"mode_{mode_key}"
        m = d[m_key]
        raws.append([-x for x in d["acc_raw_per_window"]])
        frs.append([-e["acc_true"] for e in m])
        cls.append([-e["acc_cal"] for e in m])
        floor_count.append(sum(e["floor_fired"] for e in m))
        oracle_vals.append(-d["oracle_acc"])
    return (
        np.array(raws), np.array(frs), np.array(cls),
        float(np.mean(oracle_vals)),
        np.array(floor_count),
    )


def main() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex="col",
                             gridspec_kw={"height_ratios": [2, 1]})
    n_seeds_total = 0
    for col, (mode_dir_name, mode_key) in enumerate(MODES):
        mode_dir = ROOT / mode_dir_name
        raws, frs, cls, oracle, floors = load_mode(mode_dir, mode_key)
        n_seeds = raws.shape[0]
        n_seeds_total = max(n_seeds_total, n_seeds)
        n_w = raws.shape[1]
        ws = np.arange(n_w)

        ax = axes[0, col]
        # Mean ± std bands
        for arr, color, label, ls in [
            (raws,  "#888",   "raw",     "-"),
            (frs,   "#d62728", "frozen", "-"),
            (cls,   "#1f77b4", "cal",    "-"),
        ]:
            mean = arr.mean(axis=0)
            std = arr.std(axis=0) if n_seeds > 1 else np.zeros(n_w)
            ax.plot(ws, mean, ls, color=color, lw=1.5, label=label, marker="o", ms=4)
            ax.fill_between(ws, mean - std, mean + std, color=color, alpha=0.18)
        ax.axhline(oracle, color="k", ls="--", lw=1.0,
                   label=f"oracle = {oracle:.3f}")
        ax.set_title(f"{mode_dir_name} (n={n_seeds})", fontsize=10)
        if col == 0:
            ax.set_ylabel("RMSE (lower = better)")
        ax.set_ylim(0.10, 0.55)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

        # Recovery bar (per-window mean across seeds)
        ax2 = axes[1, col]
        rec_per_seed = np.where(
            (raws - oracle) > 1e-12,
            (raws - cls) / np.maximum(raws - oracle, 1e-12) * 100.0,
            0.0,
        )
        rec_mean = rec_per_seed.mean(axis=0)
        rec_std = rec_per_seed.std(axis=0) if n_seeds > 1 else np.zeros(n_w)
        ax2.bar(ws, rec_mean, yerr=rec_std, color="#1f77b4",
                edgecolor="k", lw=0.5, alpha=0.85, capsize=2)
        ax2.axhline(0, color="k", lw=0.5)
        ax2.axhline(100, color="k", ls=":", lw=0.7, alpha=0.5)
        if col == 0:
            ax2.set_ylabel("recovery %\n(raw→oracle)")
        ax2.set_xlabel("window")
        ax2.set_ylim(-25, 110)
        ax2.set_xticks(ws)
        ax2.grid(True, axis="y", alpha=0.3)

        # Annotate aggregate metrics
        delta_mean = (frs.mean(axis=0) - cls.mean(axis=0)).mean()
        rec_last = rec_per_seed[:, -1].mean()
        rec_last_std = rec_per_seed[:, -1].std()
        rec_mean_overall = rec_per_seed.mean()
        ax2.text(
            0.02, 0.97,
            f"meanΔ=+{delta_mean:.3f}\n"
            f"rec(last)={rec_last:.1f}±{rec_last_std:.1f}%\n"
            f"rec(mean)={rec_mean_overall:.1f}%\n"
            f"floor={floors.mean():.1f}/10",
            transform=ax2.transAxes, fontsize=8, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    fig.suptitle(
        "§2.3 MRR recon — pixel composite + SVD null-space projection (e=0.99) · "
        f"5 seeds × 3 modes × 10 windows  (Nandi 29656/29657)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT, dpi=140)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

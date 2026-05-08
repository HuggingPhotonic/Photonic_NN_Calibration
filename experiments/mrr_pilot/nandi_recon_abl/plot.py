"""Plot Nandi MRR signed-hybrid RECON ablation: 3 prior modes × 5 seeds × 10 windows.

Reads outputs/mrr_recon_abl/{M1,M2,M3}/seed_*.json (acc_* fields are -RMSE
per the run_recon.py monkey-patch), produces a 2-row figure:
  Row A — RMSE trajectory (mean ± SE across seeds), oracle baseline
  Row B — PSNR trajectory (mean ± SE), oracle baseline
Each row has 3 subplots, one per prior mode.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODES = [
    ("M1_fab_scale", "fabrication_scale (physics-informed)"),
    ("M2_weak_gaussian", "weak_gaussian (10× inflated)"),
    ("M3_no_prior", "no_prior (likelihood-only)"),
]
COLORS = {"raw": "grey", "frozen": "#d65f5f", "cal": "#3b7dd8"}


def _rmse_to_psnr(r: float) -> float:
    if r <= 0: return float("inf")
    return 20.0 * math.log10(1.0 / r)


def _load_mode(mode_dir: Path) -> dict:
    seed_files = sorted(mode_dir.glob("seed_*.json"))
    rows_raw, rows_fr, rows_ca, oracles, floors = [], [], [], [], []
    for sf in seed_files:
        d = json.loads(sf.read_text())
        oracles.append(-float(d["oracle_acc"]))
        rows_raw.append([-float(x) for x in d["acc_raw_per_window"]])
        ws = next(d[k] for k in d if k.startswith("mode_"))
        rows_fr.append([-float(w["acc_true"]) for w in ws])
        rows_ca.append([-float(w["acc_cal"]) for w in ws])
        floors.append([bool(w.get("floor_fired", False)) for w in ws])
    return {
        "raw": np.array(rows_raw),
        "frozen": np.array(rows_fr),
        "cal": np.array(rows_ca),
        "oracle": float(np.mean(oracles)),
        "floor_rate": np.array(floors).mean(axis=0),
        "n_seeds": len(seed_files),
    }


def _plot_band(ax, mat: np.ndarray, *, color, label, marker="o", linestyle="-"):
    n_seeds, n_w = mat.shape
    xs = np.arange(n_w)
    mean = mat.mean(axis=0)
    se = mat.std(axis=0, ddof=1) / np.sqrt(n_seeds) if n_seeds > 1 else np.zeros_like(mean)
    ax.plot(xs, mean, marker=marker, linestyle=linestyle, color=color, lw=1.5, ms=4, label=label)
    ax.fill_between(xs, mean - se, mean + se, color=color, alpha=0.18)


def main() -> None:
    base = Path("outputs/mrr_recon_abl")
    out_path = base / "abl_3mode_trajectories.png"

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.6), sharex=True)

    summary_rows = []
    for j, (mkey, mlabel) in enumerate(MODES):
        d = _load_mode(base / mkey)
        psnr_oracle = _rmse_to_psnr(d["oracle"])

        # --- Row A: RMSE ---
        ax = axes[0, j]
        _plot_band(ax, d["raw"], color=COLORS["raw"], label="raw drift", marker="", linestyle=":")
        _plot_band(ax, d["frozen"], color=COLORS["frozen"], label="frozen", marker="o")
        _plot_band(ax, d["cal"], color=COLORS["cal"], label="cal", marker="s")
        ax.axhline(d["oracle"], ls="--", color="black", lw=1.0,
                   label=f"oracle ({d['oracle']:.3f})")
        for w, rate in enumerate(d["floor_rate"]):
            if rate >= 0.5:
                ax.scatter([w], [d["cal"].mean(axis=0)[w]], s=70,
                           facecolor="none", edgecolor="black", lw=1.2, zorder=5)
        ax.set_title(f"{mlabel}\n(n={d['n_seeds']} seeds)", fontsize=9)
        ax.set_ylabel("RMSE [0,1]" if j == 0 else "")
        ax.set_ylim(0, 0.7)
        ax.grid(alpha=0.3)
        if j == 2:
            ax.legend(loc="upper right", fontsize=7)

        # --- Row B: PSNR ---
        axp = axes[1, j]
        psnr_raw = 20.0 * np.log10(1.0 / np.maximum(d["raw"], 1e-6))
        psnr_fr = 20.0 * np.log10(1.0 / np.maximum(d["frozen"], 1e-6))
        psnr_ca = 20.0 * np.log10(1.0 / np.maximum(d["cal"], 1e-6))
        _plot_band(axp, psnr_raw, color=COLORS["raw"], label="raw", marker="", linestyle=":")
        _plot_band(axp, psnr_fr, color=COLORS["frozen"], label="frozen", marker="o")
        _plot_band(axp, psnr_ca, color=COLORS["cal"], label="cal", marker="s")
        axp.axhline(psnr_oracle, ls="--", color="black", lw=1.0,
                    label=f"oracle ({psnr_oracle:.1f} dB)")
        axp.set_xlabel("window")
        axp.set_ylabel("PSNR (dB)" if j == 0 else "")
        axp.set_ylim(0, 20)
        axp.grid(alpha=0.3)
        if j == 2:
            axp.legend(loc="lower right", fontsize=7)

        # Summary
        fr_m = d["frozen"].mean()
        ca_m = d["cal"].mean()
        delta = fr_m - ca_m
        gap = fr_m - d["oracle"]
        rec = delta / gap if gap > 0 else 0.0
        summary_rows.append((mkey, d["oracle"], fr_m, ca_m, delta, rec, d["floor_rate"].mean()))

    fig.suptitle(
        "MRR signed-hybrid RECON (Fashion-MNIST, σ_drift=0.01, IEKF + θ_offset=0.15) — Nandi 5×3×10w ablation",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=140)
    print(f"wrote {out_path}")
    print()
    print(f"{'mode':<22} {'oracle':>8} {'frozen':>8} {'cal':>8} {'Δ':>8} {'recov':>7} {'floor':>6}")
    print("-" * 72)
    for r in summary_rows:
        m, o, f, c, d, rec, fl = r
        print(f"{m:<22} {o:>8.4f} {f:>8.4f} {c:>8.4f} {d:>+8.4f} {rec:>6.1%} {fl:>5.1%}")


if __name__ == "__main__":
    main()

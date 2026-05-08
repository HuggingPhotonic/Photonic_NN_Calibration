"""Compare pixel-only vs dual-head MRR-recon calibration trajectories.

Three (or four with ablation) configurations side by side:
  1. unproj  — pixel-only ckpt + pixel composite + no projection (Nandi 5x3 baseline winner)
  2. proj    — pixel-only ckpt + pixel composite + SVD null-space proj (e=0.99)
  3. dual    — DUAL-head ckpt + label + pixel + proj   ← new
  4. dual_pix_only — DUAL-head ckpt + pixel + proj (label OFF, ablation)  if available

Per memory feedback_recon_viz_focus_calibration: focus on calibration recovery,
not architecture ceiling. Each panel shows raw / frozen / cal / oracle in
absolute RMSE; recovery panel bottom shows (raw - cal) / (raw - oracle) %
which is the architecture-normalised metric.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CONFIGS = [
    ("unproj\n(pixel-only ckpt)", "outputs/mrr_recon_smoke_pix_10w/seed_000.json"),
    ("proj e=0.99\n(pixel-only ckpt)", "outputs/mrr_recon_pixproj99_v2/seed_000.json"),
    ("dual+label\n(NEW)", "outputs/mrr_recon_smoke_pixprojdual/seed_000.json"),
    ("dual pix-only\n(ablation)", "outputs/mrr_recon_smoke_dual_pixonly/seed_000.json"),
]
OUT = Path("outputs/mrr_recon_smoke_pixprojdual/viz_compare.png")


def load(path: str):
    if not Path(path).exists():
        return None
    d = json.load(open(path))
    oracle = -d["oracle_acc"]
    raw = np.array([-x for x in d["acc_raw_per_window"]])
    modes = [k for k in d if k.startswith("mode_")]
    m = d[modes[0]]
    fr = np.array([-e["acc_true"] for e in m])
    cl = np.array([-e["acc_cal"] for e in m])
    floor = np.array([bool(e["floor_fired"]) for e in m])
    return raw, fr, cl, oracle, floor


def main() -> None:
    panels = [(label, load(path)) for label, path in CONFIGS]
    panels = [(l, p) for l, p in panels if p is not None]
    n = len(panels)

    fig, axes = plt.subplots(
        2, n, figsize=(3.6 * n, 6.2), sharex="col",
        gridspec_kw={"height_ratios": [2, 1]},
    )
    if n == 1:
        axes = axes.reshape(2, 1)

    for col, (label, (raw, fr, cl, oracle, floor)) in enumerate(panels):
        ws = np.arange(len(raw))
        ax1 = axes[0, col]
        ax1.axhline(oracle, color="k", ls="--", lw=1.0,
                    label=f"oracle = {oracle:.3f}")
        ax1.plot(ws, raw, "-o", color="#888", lw=1.2, ms=4, label="raw")
        ax1.plot(ws, fr, "-s", color="#d62728", lw=1.4, ms=4, label="frozen")
        ax1.plot(ws, cl, "-D", color="#1f77b4", lw=1.7, ms=4.5, label="cal")
        for w, fl in enumerate(floor):
            if fl:
                ax1.axvspan(w - 0.4, w + 0.4, color="orange", alpha=0.10, zorder=0)
        ax1.set_title(label, fontsize=10)
        ax1.set_ylim(0.10, 0.55)
        if col == 0:
            ax1.set_ylabel("RMSE (lower=better)")
        ax1.legend(loc="upper left", fontsize=8)
        ax1.grid(True, alpha=0.3)

        # Recovery
        ax2 = axes[1, col]
        rec = np.where(
            (raw - oracle) > 1e-12,
            (raw - cl) / (raw - oracle) * 100.0,
            0.0,
        )
        ax2.bar(ws, rec, color="#1f77b4", edgecolor="k", lw=0.5, alpha=0.85)
        ax2.axhline(0, color="k", lw=0.5)
        ax2.axhline(100, color="k", ls=":", lw=0.7, alpha=0.5)
        if col == 0:
            ax2.set_ylabel("recovery %\n(raw→oracle)")
        ax2.set_xlabel("window")
        ax2.set_ylim(-25, 110)
        ax2.set_xticks(ws)
        ax2.grid(True, axis="y", alpha=0.3)

        # Annotations
        gap_last = cl[-1] - oracle
        rec_last = rec[-1]
        rec_mean = rec.mean()
        floor_count = int(floor.sum())
        ax2.text(
            0.02, 0.97,
            f"oracle={oracle:.3f}\n"
            f"cal_last={cl[-1]:.3f}\n"
            f"gap={gap_last:+.3f}\n"
            f"rec_last={rec_last:.0f}%\n"
            f"rec_mean={rec_mean:.0f}%\n"
            f"floor={floor_count}/{len(ws)}",
            transform=ax2.transAxes, fontsize=8, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
        )

    fig.suptitle(
        "§2.3 MRR recon — pixel-only baseline vs dual-head label+pixel composite "
        "(1 seed × 10w · M1 fab_scale)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140)
    print(f"wrote {OUT}")
    print()
    print("Headline:")
    for label, (raw, fr, cl, oracle, floor) in panels:
        gap = cl[-1] - oracle
        rec_last = (raw[-1] - cl[-1]) / max(raw[-1] - oracle, 1e-12) * 100
        print(f"  {label.split(chr(10))[0]:<28s} oracle={oracle:.3f}  "
              f"cal_last={cl[-1]:.3f}  gap={gap:+.3f}  rec_last={rec_last:.1f}%")


if __name__ == "__main__":
    main()

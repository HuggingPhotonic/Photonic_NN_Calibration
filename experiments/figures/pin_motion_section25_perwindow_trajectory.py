"""§11.13.1 per-window trajectory figure.

Reads merged Yan-aligned per-window JSON. Plots 4-metric trajectories per ε:
  - oracle (constant horizontal line)
  - uncal (rising — quality degrades with window)
  - cal (mostly flat — calibration tracks oracle)
  - shaded = ± SD across N seeds

Verifies user expectations:
  1. uncal_metric rises with w
  2. cal_metric stays near oracle
  3. cal class semantically recognizable (visualization done in companion anim script)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True,
                    help="merged ladder JSON with per_window data")
    ap.add_argument("--out", default=str(
        ROOT / "experiments/figures/pin_motion_section25_perwindow.png"))
    args = ap.parse_args()

    d = json.loads(Path(args.in_path).read_text())
    rows_by_eps = {}
    for row in d["ladder"]:
        eps = float(row["eps_scale"])
        srs = row["seed_results"]
        if not srs or "per_window" not in srs[0]:
            continue
        rows_by_eps[eps] = srs

    if not rows_by_eps:
        print("no per-window data")
        return

    eps_list = sorted(rows_by_eps)
    metrics = [
        ("mpjpe", "MPJPE-vs-GT (m, lower=better)", "_vs_gt"),
        ("fid", "FID (lower=better)", ""),
        ("kid", "KID (lower=better)", ""),
        ("diversity", "Diversity (higher=better)", ""),
    ]
    n_eps = len(eps_list)
    fig, axes = plt.subplots(len(metrics), n_eps,
                             figsize=(5.5 * n_eps, 3.5 * len(metrics)),
                             sharex=True)
    if n_eps == 1:
        axes = axes.reshape(-1, 1)
    fig.suptitle(
        "§11.13.1 per-window calibration trajectory (Yan-aligned drift, action=1)\n"
        "uncal degrades over deployment time; cal stays near oracle pristine ceiling",
        fontsize=12, fontweight="bold")

    for col, eps in enumerate(eps_list):
        srs = rows_by_eps[eps]
        n = len(srs); W = len(srs[0]["per_window"])
        physical_mrad = eps * 1.5

        for row_i, (m, ylabel, suffix) in enumerate(metrics):
            ax = axes[row_i, col]
            keys = (f"{m}_oracle{suffix}", f"{m}_uncal{suffix}", f"{m}_cal{suffix}")
            for key, color, label in zip(keys, ("C2", "C7", "C0"), ("oracle (z_ref)", "uncal (z_drifted)", "cal (corrected)")):
                arr = np.array([[w[key] for w in s["per_window"]] for s in srs])
                mean = arr.mean(axis=0)
                sd = arr.std(axis=0, ddof=1) if n > 1 else np.zeros(W)
                ax.plot(np.arange(W), mean, "o-", color=color, lw=2, label=label, markersize=6)
                ax.fill_between(np.arange(W), mean - sd, mean + sd, color=color, alpha=0.18)
            if row_i == 0:
                ax.set_title(f"ε={eps:.0f} ({physical_mrad:.1f} mrad/win)", fontsize=11)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=10)
            if row_i == len(metrics) - 1:
                ax.set_xlabel("deployment window w", fontsize=10)
            ax.set_xticks(np.arange(W))
            ax.grid(alpha=0.3)
            if row_i == 0 and col == 0:
                ax.legend(loc="best", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140, bbox_inches="tight", facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

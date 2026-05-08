"""§2.5 multi-metric per-window cross-seed figure.

4 metrics × 3 actions = 12 panels. Each shows oracle/uncal/cal trajectories
(cross-seed mean ± SD bands) over deployment windows w=0..9.

Metrics:
  MPJPE (m)        — per-joint position error vs GT (lower better)
  FID              — Fréchet motion distance vs GT distribution (lower better)
  KID              — kernel motion distance (lower better)
  Diversity        — pairwise distance within generated batch (HIGHER ≈ oracle)
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "outputs/pin_motion_v2_iekf_idW"
OUT = ROOT / "experiments/figures/pin_motion_section25_iekf_idW_metrics.png"
NAME_RE = re.compile(r"seed_(\d+)_act_(\d+)_eps_(\d+)_W_(\d+)\.json$")
ACTIONS = [1, 5, 15]


METRICS = [
    ("mpjpe_oracle_vs_gt", "mpjpe_uncal_vs_gt", "mpjpe_cal_vs_gt", "MPJPE vs GT (m)", "lower better"),
    ("fid_oracle", "fid_uncal", "fid_cal", "FID", "lower better"),
    ("kid_oracle", "kid_uncal", "kid_cal", "KID", "lower better"),
    ("diversity_oracle", "diversity_uncal", "diversity_cal", "Diversity", "higher matches GT spread"),
]


def load() -> dict:
    by_act = defaultdict(list)
    for fp in sorted(IN_DIR.glob("seed_*_act_*.json")):
        m = NAME_RE.search(fp.name)
        if not m:
            continue
        d = json.loads(fp.read_text())
        if not d.get("ladder"):
            continue
        sr = d["ladder"][0]["seed_results"][0]
        sr["_seed"] = int(m.group(1))
        by_act[int(m.group(2))].append(sr)
    return by_act


def main():
    by_act = load()
    if not any(by_act.values()):
        raise FileNotFoundError(f"no data in {IN_DIR}")

    n_metrics = len(METRICS)
    fig, axes = plt.subplots(n_metrics, 3, figsize=(13, 3.0 * n_metrics + 1),
                              sharex=True)

    for col, act in enumerate(ACTIONS):
        srs = by_act.get(act, [])
        n = len(srs)
        ws = np.array([w["w"] for w in srs[0]["per_window"]])

        for row, (k_orc, k_unc, k_cal, ylabel, hint) in enumerate(METRICS):
            ax = axes[row, col]
            arrs = {
                "oracle": np.array([[w[k_orc] for w in s["per_window"]] for s in srs]),
                "uncal":  np.array([[w[k_unc] for w in s["per_window"]] for s in srs]),
                "cal":    np.array([[w[k_cal] for w in s["per_window"]] for s in srs]),
            }
            colors = {"oracle": "tab:green", "uncal": "tab:gray", "cal": "tab:blue"}
            labels = {"oracle": "oracle (z_ref)", "uncal": "uncal (z_drifted)",
                       "cal": "cal (IEKF + identity_W)"}
            for key in ["oracle", "uncal", "cal"]:
                arr = arrs[key]
                mu = arr.mean(axis=0)
                sd = arr.std(axis=0, ddof=1) if n > 1 else np.zeros_like(mu)
                ax.plot(ws, mu, color=colors[key], lw=2.0,
                        label=labels[key] if (row == 0 and col == 0) else None)
                ax.fill_between(ws, mu - sd, mu + sd, color=colors[key], alpha=0.18)
            if col == 0:
                ax.set_ylabel(f"{ylabel}\n({hint})", fontsize=9)
            if row == 0:
                ax.set_title(f"action {act}  (N={n} seeds)", fontsize=10)
            if row == n_metrics - 1:
                ax.set_xlabel("deployment window w")
            ax.grid(alpha=0.3)

            # Annotate cal-vs-uncal late-mean ratio
            late_orc = arrs["oracle"][:, 2:].mean()
            late_unc = arrs["uncal"][:, 2:].mean()
            late_cal = arrs["cal"][:, 2:].mean()
            denom = abs(late_unc - late_orc) if abs(late_unc - late_orc) > 1e-9 else 1.0
            recovery = (late_unc - late_cal) / denom
            ax.text(
                0.02, 0.95,
                f"late w=2..{ws[-1]} | unc:{late_unc:.3g} cal:{late_cal:.3g} oracle:{late_orc:.3g}\nrecovery={recovery:+.2f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=7,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
            )

    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.985),
                ncol=3, fontsize=10, frameon=False)
    fig.suptitle(
        "§2.5 IEKF (K=10) + identity_W shrinkage  —  multi-action × N=5 seeds, "
        "per-window 4-metric trajectory  (canonical ε=20 σ_d=0.01 W=10)",
        fontsize=11, y=1.00,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    print(f"wrote: {OUT}")


if __name__ == "__main__":
    main()

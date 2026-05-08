"""Pooled 50w × 5-seed comparison: MNIST vs Fashion-MNIST classification.

Same iekf-sign / σ_step=0.03 / Δλ=1.0 nm pipeline. Reads
``outputs/pcnn_pilot_hybrid_remote_50w/{mnist,fashion_mnist}/seed_*/`` and
plots:

  (a) MNIST per-window cal & uncal (pooled mean + min-max band).
  (b) Fashion per-window cal & uncal (pooled mean + min-max band).
  (c) cal/oracle ratio for both datasets (band = std across 5 seeds).
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load(pattern: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (cal[S,W], unc[S,W], oracle)."""
    runs = sorted(glob.glob(pattern))
    cals, uncs = [], []
    oracle = 0.0
    for p in runs:
        d = json.load(open(p))
        ws = d["seeds"][0]["windows"]
        cals.append([w["accuracy_cal"] for w in ws])
        uncs.append([w["accuracy_uncal"] for w in ws])
        oracle = float(d["accuracy_oracle"])
    return np.array(cals), np.array(uncs), oracle


def main() -> None:
    cM, uM, oM = _load("outputs/pcnn_pilot_hybrid_remote_50w/mnist/seed_*/smoke_50w_iekf-sign.json")
    cF, uF, oF = _load("outputs/pcnn_pilot_hybrid_remote_50w/fashion_mnist/seed_*/smoke_50w_iekf-sign.json")
    n = min(cM.shape[1], cF.shape[1])
    cM, uM = cM[:, :n], uM[:, :n]
    cF, uF = cF[:, :n], uF[:, :n]
    x = np.arange(n)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # ---------- (a) MNIST ----------
    ax = axes[0]
    cm_mean = cM.mean(0); cm_min = cM.min(0); cm_max = cM.max(0)
    um_mean = uM.mean(0); um_min = uM.min(0); um_max = uM.max(0)
    ax.fill_between(x, cm_min, cm_max, color="tab:blue", alpha=0.15)
    ax.fill_between(x, um_min, um_max, color="tab:blue", alpha=0.08)
    ax.plot(x, cm_mean, color="tab:blue", linewidth=2, label="cal (mean)")
    ax.plot(x, um_mean, color="tab:blue", linestyle="--", linewidth=1.4, alpha=0.7, label="uncal (mean)")
    ax.axhline(oM, color="k", linestyle=":", linewidth=1.2, label=f"oracle={oM:.3f}")
    ax.set_xlabel("window")
    ax.set_ylabel("accuracy")
    ax.set_title(f"(a) MNIST — 5 seeds × 50w  (Nandi job 29495)")
    ax.set_ylim(0.05, 0.95)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    # ---------- (b) Fashion ----------
    ax = axes[1]
    cf_mean = cF.mean(0); cf_min = cF.min(0); cf_max = cF.max(0)
    uf_mean = uF.mean(0); uf_min = uF.min(0); uf_max = uF.max(0)
    ax.fill_between(x, cf_min, cf_max, color="tab:orange", alpha=0.15)
    ax.fill_between(x, uf_min, uf_max, color="tab:orange", alpha=0.08)
    ax.plot(x, cf_mean, color="tab:orange", linewidth=2, label="cal (mean)")
    ax.plot(x, uf_mean, color="tab:orange", linestyle="--", linewidth=1.4, alpha=0.7, label="uncal (mean)")
    ax.axhline(oF, color="k", linestyle=":", linewidth=1.2, label=f"oracle={oF:.3f}")
    ax.set_xlabel("window")
    ax.set_ylabel("accuracy")
    ax.set_title(f"(b) Fashion-MNIST — 5 seeds × 50w")
    ax.set_ylim(0.05, 0.85)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    # ---------- (c) cal / oracle, both ----------
    ax = axes[2]
    qM = cM / oM
    qF = cF / oF
    ax.fill_between(x, qM.mean(0) - qM.std(0), qM.mean(0) + qM.std(0),
                    color="tab:blue", alpha=0.15)
    ax.fill_between(x, qF.mean(0) - qF.std(0), qF.mean(0) + qF.std(0),
                    color="tab:orange", alpha=0.15)
    ax.plot(x, qM.mean(0), color="tab:blue", linewidth=2, label="MNIST cal/oracle")
    ax.plot(x, qF.mean(0), color="tab:orange", linewidth=2, label="Fashion cal/oracle")
    ax.axhline(1.0, color="k", linestyle=":", linewidth=1, label="oracle ceiling")
    ax.set_xlabel("window")
    ax.set_ylabel("cal / oracle")
    ax.set_title("(c) normalised — band = ±1σ across 5 seeds")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = Path("outputs/pcnn_pilot_hybrid_remote_50w/pool_50w.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

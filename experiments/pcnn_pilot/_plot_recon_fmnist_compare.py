"""4-quadrant comparison: PCNN classify vs recon × MNIST vs Fashion-MNIST.

Same calibration recipe (iekf-sign, σ_step=0.03, Δλ=1.0 nm), 30w × 1 seed.

Layout:
  (a) recon MNIST per-window cal/uncal/oracle (RMSE).
  (b) recon Fashion per-window cal/uncal/oracle (RMSE).
  (c) classify MNIST / classify Fashion / recon MNIST / recon Fashion
      normalised to oracle ceiling (1.0 = oracle); shows where each
      dataset/task plateaus.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load_classify(p: Path) -> tuple[np.ndarray, np.ndarray, float]:
    d = json.load(open(p))
    ws = d["seeds"][0]["windows"]
    cal = np.array([w["accuracy_cal"] for w in ws])
    unc = np.array([w["accuracy_uncal"] for w in ws])
    return cal, unc, float(d["accuracy_oracle"])


def _load_recon(p: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """smoke_50w_recon shim stores -RMSE in accuracy_*; flip back."""
    d = json.load(open(p))
    ws = d["seeds"][0]["windows"]
    cal = -np.array([w["accuracy_cal"] for w in ws])
    unc = -np.array([w["accuracy_uncal"] for w in ws])
    return cal, unc, -float(d["accuracy_oracle"])


def main() -> None:
    cM_cl, uM_cl, oM_cl = _load_classify(Path("outputs/pcnn_pilot_hybrid/opt_smoke/dl_1.0/smoke_50w_iekf-sign.json"))
    cF_cl, uF_cl, oF_cl = _load_classify(Path("outputs/pcnn_pilot_hybrid_fmnist/opt_smoke/dl_1.0/smoke_50w_iekf-sign.json"))
    cM_re, uM_re, oM_re = _load_recon(Path("outputs/pcnn_pilot_hybrid_recon/opt_smoke/dl_1.0/smoke_50w_iekf-sign.json"))
    cF_re, uF_re, oF_re = _load_recon(Path("outputs/pcnn_pilot_hybrid_recon_fmnist/opt_smoke/dl_1.0/smoke_50w_iekf-sign.json"))
    n = min(len(cM_cl), len(cF_cl), len(cM_re), len(cF_re))
    cM_cl, uM_cl = cM_cl[:n], uM_cl[:n]
    cF_cl, uF_cl = cF_cl[:n], uF_cl[:n]
    cM_re, uM_re = cM_re[:n], uM_re[:n]
    cF_re, uF_re = cF_re[:n], uF_re[:n]
    x = np.arange(n)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # ---------- (a) recon MNIST RMSE ----------
    ax = axes[0]
    ax.plot(x, cM_re, color="tab:blue", linewidth=2, marker="o", markersize=3, label="cal")
    ax.plot(x, uM_re, color="tab:blue", linestyle="--", linewidth=1.4, alpha=0.6, label="uncal")
    ax.axhline(oM_re, color="k", linestyle=":", linewidth=1.2, label=f"oracle={oM_re:.3f}")
    ax.set_xlabel("window")
    ax.set_ylabel("RMSE  (lower = better)")
    ax.set_title("(a) recon — MNIST")
    ax.set_ylim(0.15, 0.95)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    # ---------- (b) recon Fashion RMSE ----------
    ax = axes[1]
    ax.plot(x, cF_re, color="tab:red", linewidth=2, marker="s", markersize=3, label="cal")
    ax.plot(x, uF_re, color="tab:red", linestyle="--", linewidth=1.4, alpha=0.6, label="uncal")
    ax.axhline(oF_re, color="k", linestyle=":", linewidth=1.2, label=f"oracle={oF_re:.3f}")
    ax.set_xlabel("window")
    ax.set_ylabel("RMSE  (lower = better)")
    ax.set_title("(b) recon — Fashion-MNIST")
    ax.set_ylim(0.15, 1.65)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    # ---------- (c) all four normalised to oracle ----------
    ax = axes[2]
    qM_cl = cM_cl / oM_cl
    qF_cl = cF_cl / oF_cl
    qM_re = oM_re / cM_re
    qF_re = oF_re / cF_re
    ax.plot(x, qM_cl, color="tab:blue",   linewidth=2, marker="o", markersize=3,
            label=f"classify MNIST   (oracle={oM_cl:.3f})")
    ax.plot(x, qF_cl, color="tab:cyan",   linewidth=2, marker="o", markersize=3,
            label=f"classify Fashion (oracle={oF_cl:.3f})")
    ax.plot(x, qM_re, color="tab:red",    linewidth=2, marker="s", markersize=3,
            label=f"recon    MNIST   (oracle RMSE={oM_re:.3f})")
    ax.plot(x, qF_re, color="tab:orange", linewidth=2, marker="s", markersize=3,
            label=f"recon    Fashion (oracle RMSE={oF_re:.3f})")
    ax.axhline(1.0, color="k", linestyle=":", linewidth=1, label="oracle ceiling")
    ax.set_xlabel("window")
    ax.set_ylabel("quality / oracle  (1.0 = oracle)")
    ax.set_title("(c) all four normalised — same axis")
    ax.set_ylim(0.05, 1.05)
    ax.legend(loc="lower left", fontsize=7)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = Path("outputs/pcnn_pilot_hybrid_recon_fmnist/opt_smoke/recon_4quad.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

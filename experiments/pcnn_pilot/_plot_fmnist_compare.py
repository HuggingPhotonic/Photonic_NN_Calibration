"""Side-by-side: same calibration pipeline (iekf-sign, σ_step=0.03, Δλ=1.0 nm)
on MNIST vs Fashion-MNIST, 30w × 1 seed.

Panels:
  (a) per-window cal & uncal vs oracle line, both datasets.
  (b) cal / oracle ratio per window — normalises away dataset difficulty.
  (c) segment bars: cal-mean for early/mid/late.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load(p: Path) -> tuple[np.ndarray, np.ndarray, float]:
    with open(p) as f:
        d = json.load(f)
    ws = d["seeds"][0]["windows"]
    cal = np.array([w["accuracy_cal"] for w in ws])
    unc = np.array([w["accuracy_uncal"] for w in ws])
    return cal, unc, float(d.get("accuracy_oracle", 0.0))


def main() -> None:
    cM, uM, oM = _load(Path("outputs/pcnn_pilot_hybrid/opt_smoke/dl_1.0/smoke_50w_iekf-sign.json"))
    cF, uF, oF = _load(Path("outputs/pcnn_pilot_hybrid_fmnist/opt_smoke/dl_1.0/smoke_50w_iekf-sign.json"))
    n = min(len(cM), len(cF))
    cM, uM, cF, uF = cM[:n], uM[:n], cF[:n], uF[:n]
    x = np.arange(n)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    # ---------- (a) per-window cal/uncal absolute ----------
    ax = axes[0]
    ax.plot(x, cM, color="tab:blue", linewidth=2, marker="o", markersize=3,
            label=f"MNIST cal  (oracle={oM:.3f})")
    ax.plot(x, uM, color="tab:blue", linestyle="--", linewidth=1.4, alpha=0.6,
            label="MNIST uncal")
    ax.plot(x, cF, color="tab:orange", linewidth=2, marker="s", markersize=3,
            label=f"Fashion cal  (oracle={oF:.3f})")
    ax.plot(x, uF, color="tab:orange", linestyle="--", linewidth=1.4, alpha=0.6,
            label="Fashion uncal")
    ax.axhline(oM, color="tab:blue",   linestyle=":", linewidth=1.0)
    ax.axhline(oF, color="tab:orange", linestyle=":", linewidth=1.0)
    ax.set_xlabel("window")
    ax.set_ylabel("accuracy (absolute)")
    ax.set_title("(a) cal & uncal — same pipeline, two datasets")
    ax.set_ylim(0.10, 0.95)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    # ---------- (b) cal / oracle ratio ----------
    ax = axes[1]
    ax.plot(x, cM / oM, color="tab:blue",   linewidth=2, marker="o", markersize=3,
            label="MNIST cal/oracle")
    ax.plot(x, cF / oF, color="tab:orange", linewidth=2, marker="s", markersize=3,
            label="Fashion cal/oracle")
    ax.axhline(1.0, color="k", linestyle=":", linewidth=1, label="oracle ceiling")
    ax.set_xlabel("window")
    ax.set_ylabel("cal / oracle")
    ax.set_title("(b) normalised — collapse onto same curve?")
    ax.set_ylim(0.40, 1.05)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    # ---------- (c) segment bars ----------
    ax = axes[2]
    segs = [("early\n(0-9)", slice(0, 10)),
            ("mid\n(10-19)", slice(10, 20)),
            ("late\n(20-29)", slice(20, 30))]
    x0 = np.arange(len(segs))
    bw = 0.36
    mM = [cM[s].mean() / oM for _, s in segs]
    mF = [cF[s].mean() / oF for _, s in segs]
    ax.bar(x0 - bw/2, mM, bw, color="tab:blue",   alpha=0.85, label="MNIST cal/oracle")
    ax.bar(x0 + bw/2, mF, bw, color="tab:orange", alpha=0.85, label="Fashion cal/oracle")
    for xi, m in zip(x0 - bw/2, mM):
        ax.text(xi, m + 0.01, f"{m:.3f}", ha="center", fontsize=8)
    for xi, m in zip(x0 + bw/2, mF):
        ax.text(xi, m + 0.01, f"{m:.3f}", ha="center", fontsize=8)
    ax.axhline(1.0, color="k", linestyle=":", linewidth=1)
    ax.set_xticks(x0)
    ax.set_xticklabels([s[0] for s in segs])
    ax.set_ylabel("segment mean cal / oracle")
    ax.set_title("(c) early / mid / late, normalised")
    ax.set_ylim(0.40, 1.05)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    out = Path("outputs/pcnn_pilot_hybrid_fmnist/opt_smoke/fmnist_vs_mnist.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

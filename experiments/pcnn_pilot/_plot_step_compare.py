"""Side-by-side visualization: σ_step=0.01 vs σ_step=0.03 (both Δλ=1.0 nm, 30w, 1 seed).

Panels:
  (a) per-window cal & uncal curves with oracle line.
  (b) segment-mean bars (early / mid / late).
  (c) cumulative ‖drift‖₂ vs window.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("outputs/pcnn_pilot_hybrid/opt_smoke")


def _load(p: Path) -> dict:
    with open(p) as f:
        return json.load(f)


def _cols(d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    ws = d["seeds"][0]["windows"]
    cal = np.array([w["accuracy_cal"] for w in ws])
    unc = np.array([w["accuracy_uncal"] for w in ws])
    drift = np.array([w["drift_l2"] for w in ws])
    return cal, unc, drift, float(d.get("accuracy_oracle", 0.8845))


def main() -> None:
    d01 = _load(ROOT / "step0.01/smoke_50w_iekf-sign.json")
    d03 = _load(ROOT / "dl_1.0/smoke_50w_iekf-sign.json")
    cal01, unc01, drift01, ora = _cols(d01)
    cal03, unc03, drift03, _ = _cols(d03)
    n = min(len(cal01), len(cal03))
    cal01, unc01, drift01 = cal01[:n], unc01[:n], drift01[:n]
    cal03, unc03, drift03 = cal03[:n], unc03[:n], drift03[:n]
    x = np.arange(n)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    # ---------- (a) per-window cal + uncal ----------
    ax = axes[0]
    ax.plot(x, cal01, color="tab:blue",   linestyle="-",  linewidth=2,
            marker="o", markersize=3, label="σ_step=0.01  cal")
    ax.plot(x, unc01, color="tab:blue",   linestyle="--", linewidth=1.4,
            alpha=0.7, label="σ_step=0.01  uncal")
    ax.plot(x, cal03, color="tab:red",    linestyle="-",  linewidth=2,
            marker="s", markersize=3, label="σ_step=0.03  cal")
    ax.plot(x, unc03, color="tab:red",    linestyle="--", linewidth=1.4,
            alpha=0.7, label="σ_step=0.03  uncal")
    ax.axhline(ora, color="k", linestyle=":", linewidth=1.2, label=f"oracle={ora:.3f}")
    ax.set_xlabel("window")
    ax.set_ylabel("accuracy")
    ax.set_title("(a) per-window cal / uncal  (1 seed, Δλ=1.0 nm)")
    ax.set_ylim(0.10, 0.95)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    # ---------- (b) segment bars ----------
    ax = axes[1]
    segs = [("early\n(0-9)", slice(0, 10)),
            ("mid\n(10-19)", slice(10, 20)),
            ("late\n(20-29)", slice(20, 30))]
    x0 = np.arange(len(segs))
    bw = 0.36
    means01 = [cal01[s].mean() for _, s in segs]
    means03 = [cal03[s].mean() for _, s in segs]
    ax.bar(x0 - bw/2, means01, bw, color="tab:blue", alpha=0.85, label="σ_step=0.01")
    ax.bar(x0 + bw/2, means03, bw, color="tab:red",  alpha=0.85, label="σ_step=0.03")
    for xi, m in zip(x0 - bw/2, means01):
        ax.text(xi, m + 0.01, f"{m:.3f}", ha="center", fontsize=8)
    for xi, m in zip(x0 + bw/2, means03):
        ax.text(xi, m + 0.01, f"{m:.3f}", ha="center", fontsize=8)
    ax.axhline(ora, color="k", linestyle=":", linewidth=1.2, label=f"oracle={ora:.3f}")
    ax.set_xticks(x0)
    ax.set_xticklabels([s[0] for s in segs])
    ax.set_ylabel("segment mean accuracy_cal")
    ax.set_title("(b) early / mid / late means")
    ax.set_ylim(0.30, 0.95)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    # ---------- (c) cumulative drift ----------
    ax = axes[2]
    sigma_fab = 0.183
    n_params = 3136
    fab_l2 = sigma_fab * np.sqrt(n_params)  # expected ‖drift‖₂ if reaches σ_fab/ring
    ax.plot(x, drift01, color="tab:blue", linewidth=2, marker="o", markersize=3,
            label="σ_step=0.01")
    ax.plot(x, drift03, color="tab:red",  linewidth=2, marker="s", markersize=3,
            label="σ_step=0.03")
    ax.axhline(fab_l2, color="k", linestyle=":", linewidth=1.2,
               label=f"σ_fab·√n_p={fab_l2:.2f}")
    ax.set_xlabel("window")
    ax.set_ylabel("‖z_true(w) − z_ref‖₂  (rad)")
    ax.set_title("(c) cumulative drift magnitude")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = ROOT / "step_compare.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

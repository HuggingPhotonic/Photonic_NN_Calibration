"""Side-by-side: same calibration pipeline (iekf-sign, σ_step=0.03, Δλ=1.0 nm)
on PCNN classification vs PCNN reconstruction, 30w × 1 seed.

Panels:
  (a) classification per-window cal/uncal vs oracle (accuracy).
  (b) reconstruction per-window cal/uncal vs oracle (RMSE).
  (c) normalised — (cal/oracle) for classify, (oracle/cal) for reconstruct.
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
    cC, uC, oC = _load_classify(Path("outputs/pcnn_pilot_hybrid/opt_smoke/dl_1.0/smoke_50w_iekf-sign.json"))
    cR, uR, oR = _load_recon(Path("outputs/pcnn_pilot_hybrid_recon/opt_smoke/dl_1.0/smoke_50w_iekf-sign.json"))
    n = min(len(cC), len(cR))
    cC, uC, cR, uR = cC[:n], uC[:n], cR[:n], uR[:n]
    x = np.arange(n)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    # ---------- (a) classification (accuracy) ----------
    ax = axes[0]
    ax.plot(x, cC, color="tab:blue",  linewidth=2, marker="o", markersize=3, label="cal")
    ax.plot(x, uC, color="tab:blue",  linestyle="--", linewidth=1.4, alpha=0.6, label="uncal")
    ax.axhline(oC, color="k", linestyle=":", linewidth=1.2, label=f"oracle={oC:.3f}")
    ax.set_xlabel("window")
    ax.set_ylabel("accuracy")
    ax.set_title("(a) classification — MNIST")
    ax.set_ylim(0.10, 0.95)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    # ---------- (b) reconstruction (RMSE; lower=better) ----------
    ax = axes[1]
    ax.plot(x, cR, color="tab:red",  linewidth=2, marker="s", markersize=3, label="cal")
    ax.plot(x, uR, color="tab:red",  linestyle="--", linewidth=1.4, alpha=0.6, label="uncal")
    ax.axhline(oR, color="k", linestyle=":", linewidth=1.2, label=f"oracle={oR:.3f}")
    ax.set_xlabel("window")
    ax.set_ylabel("RMSE  (lower = better)")
    ax.set_title("(b) reconstruction — MNIST")
    ax.set_ylim(0.18, 0.85)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    # ---------- (c) normalised quality (both: 1.0 = oracle) ----------
    ax = axes[2]
    qC = cC / oC                 # cal/oracle for accuracy: 1.0 = oracle
    qR = oR / cR                 # oracle/cal for RMSE: 1.0 = oracle
    ax.plot(x, qC, color="tab:blue", linewidth=2, marker="o", markersize=3,
            label="classify  cal/oracle")
    ax.plot(x, qR, color="tab:red",  linewidth=2, marker="s", markersize=3,
            label="reconstruct  oracle/cal")
    ax.axhline(1.0, color="k", linestyle=":", linewidth=1, label="oracle ceiling")
    ax.set_xlabel("window")
    ax.set_ylabel("quality / oracle  (1.0 = oracle)")
    ax.set_title("(c) normalised — same axis")
    ax.set_ylim(0.30, 1.05)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = Path("outputs/pcnn_pilot_hybrid_recon/opt_smoke/recon_vs_classify.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

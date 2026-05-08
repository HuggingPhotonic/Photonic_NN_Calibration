"""Pooled 50w × 5-seed comparison across the full 4-task matrix:
classify × {MNIST, Fashion} ∪ recon × {MNIST, Fashion}.

Reads from:
  outputs/pcnn_pilot_hybrid_remote_50w/{mnist,fashion_mnist}/seed_*/  (classify, job 29495)
  outputs/pcnn_pilot_hybrid_remote_50w_recon/{mnist,fashion_mnist}/seed_*/ (recon, job 29585)
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load(pattern: str, recon: bool) -> tuple[np.ndarray, np.ndarray, float]:
    cals, uncs = [], []
    oracle = 0.0
    for p in sorted(glob.glob(pattern)):
        d = json.load(open(p))
        ws = d["seeds"][0]["windows"]
        if recon:
            # shim stores -RMSE in accuracy_*; flip back
            cals.append([-w["accuracy_cal"] for w in ws])
            uncs.append([-w["accuracy_uncal"] for w in ws])
            oracle = -float(d["accuracy_oracle"])
        else:
            cals.append([w["accuracy_cal"] for w in ws])
            uncs.append([w["accuracy_uncal"] for w in ws])
            oracle = float(d["accuracy_oracle"])
    return np.array(cals), np.array(uncs), oracle


def _plot_panel(ax, x, c, u, oracle, title, ylabel, ylim, color, recon):
    cm_mean, cm_min, cm_max = c.mean(0), c.min(0), c.max(0)
    um_mean, um_min, um_max = u.mean(0), u.min(0), u.max(0)
    ax.fill_between(x, cm_min, cm_max, color=color, alpha=0.15)
    ax.fill_between(x, um_min, um_max, color=color, alpha=0.07)
    ax.plot(x, cm_mean, color=color, linewidth=2, label="cal (mean)")
    ax.plot(x, um_mean, color=color, linestyle="--", linewidth=1.4, alpha=0.7, label="uncal (mean)")
    ax.axhline(oracle, color="k", linestyle=":", linewidth=1.2, label=f"oracle={oracle:.3f}")
    ax.set_title(title)
    ax.set_xlabel("window")
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.legend(loc="upper right" if recon else "upper right", fontsize=8)
    ax.grid(alpha=0.3)


def main() -> None:
    cMc, uMc, oMc = _load("outputs/pcnn_pilot_hybrid_remote_50w/mnist/seed_*/smoke_50w_iekf-sign.json", recon=False)
    cFc, uFc, oFc = _load("outputs/pcnn_pilot_hybrid_remote_50w/fashion_mnist/seed_*/smoke_50w_iekf-sign.json", recon=False)
    cMr, uMr, oMr = _load("outputs/pcnn_pilot_hybrid_remote_50w_recon/mnist/seed_*/smoke_50w_iekf-sign.json", recon=True)
    cFr, uFr, oFr = _load("outputs/pcnn_pilot_hybrid_remote_50w_recon/fashion_mnist/seed_*/smoke_50w_iekf-sign.json", recon=True)
    n = min(cMc.shape[1], cFc.shape[1], cMr.shape[1], cFr.shape[1])
    cMc, uMc = cMc[:,:n], uMc[:,:n]
    cFc, uFc = cFc[:,:n], uFc[:,:n]
    cMr, uMr = cMr[:,:n], uMr[:,:n]
    cFr, uFr = cFr[:,:n], uFr[:,:n]
    x = np.arange(n)

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])

    ax = fig.add_subplot(gs[0, 0])
    _plot_panel(ax, x, cMc, uMc, oMc, "(a) classify  MNIST  —  5 seeds × 50w", "accuracy", (0.05, 0.95), "tab:blue", recon=False)
    ax = fig.add_subplot(gs[0, 1])
    _plot_panel(ax, x, cFc, uFc, oFc, "(b) classify  Fashion-MNIST", "accuracy", (0.05, 0.85), "tab:cyan", recon=False)
    ax = fig.add_subplot(gs[1, 0])
    _plot_panel(ax, x, cMr, uMr, oMr, "(c) recon  MNIST", "RMSE  (lower = better)", (0.15, 1.10), "tab:red", recon=True)
    ax = fig.add_subplot(gs[1, 1])
    _plot_panel(ax, x, cFr, uFr, oFr, "(d) recon  Fashion-MNIST", "RMSE  (lower = better)", (0.15, 1.85), "tab:orange", recon=True)

    # Shared normalised panel — all 4 tasks
    ax = fig.add_subplot(gs[:, 2])
    qMc = cMc / oMc
    qFc = cFc / oFc
    qMr = oMr / cMr
    qFr = oFr / cFr
    for q, color, label in [
        (qMc, "tab:blue",   "classify  MNIST"),
        (qFc, "tab:cyan",   "classify  Fashion"),
        (qMr, "tab:red",    "recon     MNIST"),
        (qFr, "tab:orange", "recon     Fashion"),
    ]:
        ax.fill_between(x, q.mean(0)-q.std(0), q.mean(0)+q.std(0), color=color, alpha=0.12)
        ax.plot(x, q.mean(0), color=color, linewidth=2, label=label)
    ax.axhline(1.0, color="k", linestyle=":", linewidth=1, label="oracle ceiling")
    ax.set_xlabel("window")
    ax.set_ylabel("quality / oracle  (1.0 = oracle)")
    ax.set_title("(e) all four tasks normalised")
    ax.set_ylim(0.05, 1.05)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = Path("outputs/pcnn_pilot_hybrid_remote_50w_recon/pool_50w_4task.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

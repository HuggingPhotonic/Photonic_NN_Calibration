#!/usr/bin/env python3
"""§2.3 reviewer revision Combo-2 — probe-count regime sweep analysis.

Reads the 180-task `clem_probe_sweep_fashion_remote/` outputs (5 probe
counts × 3 priors × 12 seeds, all on Clements 16-mode Fashion-MNIST
classification) and produces:

  experiments/figures/section23_probe_sweep_curve.png

Two key panels:
  (a) terminal-window cal accuracy vs probe count P, per prior
  (b) FAB-Weak Δ vs probe count P (the regime axis)
       — the prediction: gap shrinks monotonically with P as the
         likelihood becomes information-rich.

Also outputs `/tmp/probe_sweep_post.log` with paired t-test p-values
per probe count for FAB-vs-Weak.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

PROBE_COUNTS = [50, 100, 250, 500, 1000]
PRIORS = ["fab", "weak", "noprior"]
PRIOR_DISPLAY = {"fab": "FAB", "weak": "Weak", "noprior": "No prior"}
PRIOR_COLORS = {"fab": "#2a6fba", "weak": "#d97706", "noprior": "#c74a4a"}

BASE = Path("outputs/clem_probe_sweep_fashion_remote")


def load_terminal_acc(prior: str, P: int) -> np.ndarray:
    d = BASE / prior / "gaingrid_1p0/vifamily_blockdiag" / f"adapt_probes_P{P}_sel-greedy" / "w50"
    out = []
    for f in sorted(d.glob("seed_*.json")):
        try:
            data = json.loads(f.read_text())
            if isinstance(data, list) and len(data) >= 49 and "acc_cal" in data[-1]:
                out.append(float(data[-1]["acc_cal"]))
        except Exception:
            pass
    return np.array(out)


def main():
    rows = {}  # (prior, P) -> array of cal at w_end
    for prior in PRIORS:
        for P in PROBE_COUNTS:
            rows[(prior, P)] = load_terminal_acc(prior, P)
            print(f"  {prior:>8} P={P}  n={len(rows[(prior, P)])}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel a: cal accuracy vs P, per prior
    ax = axes[0]
    for prior in PRIORS:
        means, ci = [], []
        for P in PROBE_COUNTS:
            v = rows[(prior, P)]
            if v.size > 0:
                means.append(v.mean())
                ci.append(1.96 * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.0)
            else:
                means.append(np.nan); ci.append(0.0)
        means = np.array(means); ci = np.array(ci)
        ax.errorbar(PROBE_COUNTS, means, yerr=ci, marker="o", capsize=3,
                    color=PRIOR_COLORS[prior], label=PRIOR_DISPLAY[prior], lw=2.0)
    ax.set_xscale("log")
    ax.set_xlabel("probe-pool size  $P$")
    ax.set_ylabel(r"calibrated accuracy at $w_\mathrm{end}$")
    ax.set_title("(a) terminal-window cal vs probe density\n"
                 "Clem 16-mode, Fashion-MNIST class", fontsize=10)
    ax.set_xticks(PROBE_COUNTS)
    ax.set_xticklabels([str(p) for p in PROBE_COUNTS])
    ax.grid(True, alpha=0.25, which="both")
    ax.legend(fontsize=9)

    # Panel b: FAB-Weak gap vs P (the regime test)
    ax = axes[1]
    deltas, ci_d = [], []
    p_vals = []
    n_per_P = []
    for P in PROBE_COUNTS:
        a = rows[("fab", P)]
        b = rows[("weak", P)]
        n = min(len(a), len(b))
        if n >= 2:
            d = a[:n] - b[:n]
            deltas.append(d.mean())
            ci_d.append(1.96 * d.std(ddof=1) / math.sqrt(n))
            t, p = stats.ttest_rel(a[:n], b[:n])
            p_vals.append(float(p))
            n_per_P.append(n)
        else:
            deltas.append(np.nan); ci_d.append(0); p_vals.append(np.nan); n_per_P.append(n)

    deltas = np.array(deltas); ci_d = np.array(ci_d)
    ax.errorbar(PROBE_COUNTS, deltas, yerr=ci_d, marker="s", capsize=4,
                color="#2a6fba", lw=2.2, mfc="white", mec="#2a6fba")
    ax.axhline(0, color="k", lw=0.7, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("probe-pool size  $P$")
    ax.set_ylabel(r"FAB - Weak  cal accuracy  Δ at $w_\mathrm{end}$")
    ax.set_title("(b) regime test: FAB - Weak gap vs probe-information\n"
                 "Prediction: monotone decrease with $P$ (saturating likelihood)", fontsize=10)
    ax.set_xticks(PROBE_COUNTS)
    ax.set_xticklabels([str(p) for p in PROBE_COUNTS])
    ax.grid(True, alpha=0.25, which="both")

    # Annotate p-values per point
    for P, dlt, p, n in zip(PROBE_COUNTS, deltas, p_vals, n_per_P):
        if not math.isnan(p):
            ax.annotate(f"p={p:.2g}\nn={n}", xy=(P, dlt),
                        xytext=(2, 6), textcoords="offset points",
                        fontsize=7.5, ha="left", color="0.3")

    plt.suptitle(
        "§2.3 controlled regime test — Clements 16-mode, Fashion-MNIST classification",
        fontsize=12, y=1.00,
    )
    plt.tight_layout()
    out = Path("experiments/figures/section23_probe_sweep_curve.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")
    plt.close(fig)

    # Print numerical summary.
    print("\n=== FAB-Weak regime sweep (terminal-window cal accuracy) ===")
    print(f"{'P':>5}  {'FAB μ':>7}  {'Weak μ':>7}  {'NPR μ':>7}  {'FAB-Weak Δ':>11}  {'CI95':>6}  {'p (paired t)':>12}  n")
    for i, P in enumerate(PROBE_COUNTS):
        fab_v = rows[("fab", P)]; weak_v = rows[("weak", P)]; npr_v = rows[("noprior", P)]
        n = min(len(fab_v), len(weak_v))
        line = f"{P:>5}  "
        line += f"{fab_v.mean():>7.3f}  " if fab_v.size else f"{'—':>7}  "
        line += f"{weak_v.mean():>7.3f}  " if weak_v.size else f"{'—':>7}  "
        line += f"{npr_v.mean():>7.3f}  " if npr_v.size else f"{'—':>7}  "
        if not math.isnan(deltas[i]):
            line += f"{deltas[i]:>+11.3f}  {ci_d[i]:>6.3f}  {p_vals[i]:>12.3g}  {n_per_P[i]}"
        print(line)


if __name__ == "__main__":
    main()

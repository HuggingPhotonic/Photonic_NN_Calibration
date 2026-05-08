#!/usr/bin/env python3
"""§2.3 controlled σ_step sweep — does drift severity move FAB-Weak gap?

Companion to the probe-pool sweep. The probe sweep tests the
likelihood-information axis (Λ_lik) on a single architecture; this
σ_step sweep tests the drift-severity axis on the same architecture
(Clem 16-mode Fashion-MNIST class). Both at fixed P=500 probes.

Hypotheses to test:
- σ_step ↑  → larger drift, larger oracle-drifted gap, prior must lift
  more → FAB advantage widens (mechanism predicts: more null-space
  drift to disambiguate)
- σ_step ↓  → tiny drift, prior contribution becomes irrelevant
  (likelihood and prior both matter little)

Output:
  experiments/figures/section23_sigma_sweep_curve.png
  /tmp/sigma_sweep_post.log  (paired t-test per σ)
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

SIGMAS = [
    (0.005, "sig005"),
    (0.010, "sig010"),
    (0.020, "sig020"),
    (0.040, "sig040"),
    (0.080, "sig080"),
]
PRIORS = ["fab", "weak", "noprior"]
COLORS = {"fab": "#2a6fba", "weak": "#d97706", "noprior": "#c74a4a"}
LBL    = {"fab": "FAB", "weak": "Weak", "noprior": "No prior"}

BASE = Path("outputs/clem_sigma_sweep_remote")


def load_terminal(prior: str, tag: str) -> np.ndarray:
    d = BASE / tag / prior / "gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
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
    rows = {}
    for sig, tag in SIGMAS:
        for prior in PRIORS:
            rows[(prior, tag)] = load_terminal(prior, tag)
            print(f"  {prior:>8} σ_θ={sig:.3f}  n={len(rows[(prior, tag)])}")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))

    # Panel a: cal accuracy vs σ_θ_step per prior
    ax = axes[0]
    sig_vals = [s for s, _ in SIGMAS]
    for prior in PRIORS:
        means, ci = [], []
        for sig, tag in SIGMAS:
            v = rows[(prior, tag)]
            if v.size > 0:
                means.append(v.mean())
                ci.append(1.96 * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.0)
            else:
                means.append(np.nan); ci.append(0.0)
        means = np.array(means); ci = np.array(ci)
        ax.errorbar(sig_vals, means, yerr=ci, marker="o", capsize=3,
                    color=COLORS[prior], label=LBL[prior], lw=2.0)
    ax.set_xscale("log")
    ax.set_xlabel(r"drift step $\sigma_\theta$ (rad/window;  $\sigma_\varphi=5\sigma_\theta$)")
    ax.set_ylabel(r"calibrated accuracy at $w_\mathrm{end}$")
    ax.set_title("(a) terminal-window cal vs drift severity\n"
                 "Clem 16-mode, Fashion-MNIST class", fontsize=10)
    ax.set_xticks(sig_vals)
    ax.set_xticklabels([f"{s:.3f}" for s in sig_vals], rotation=0)
    ax.grid(True, alpha=0.25, which="both")
    ax.legend(fontsize=9)

    # Panel b: FAB-Weak gap vs σ_θ
    ax = axes[1]
    deltas, ci_d, p_vals, n_per = [], [], [], []
    for sig, tag in SIGMAS:
        a = rows[("fab", tag)]
        b = rows[("weak", tag)]
        n = min(len(a), len(b))
        if n >= 2:
            d = a[:n] - b[:n]
            deltas.append(d.mean())
            ci_d.append(1.96 * d.std(ddof=1) / math.sqrt(n))
            t, p = stats.ttest_rel(a[:n], b[:n])
            p_vals.append(float(p))
            n_per.append(n)
        else:
            deltas.append(np.nan); ci_d.append(0); p_vals.append(np.nan); n_per.append(n)

    deltas = np.array(deltas); ci_d = np.array(ci_d)
    ax.errorbar(sig_vals, deltas, yerr=ci_d, marker="s", capsize=4,
                color="#2a6fba", lw=2.2, mfc="white", mec="#2a6fba")
    ax.axhline(0, color="k", lw=0.7, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"drift step $\sigma_\theta$ (rad/window)")
    ax.set_ylabel(r"FAB - Weak  cal accuracy  Δ at $w_\mathrm{end}$")
    ax.set_title("(b) FAB-Weak gap vs drift severity\n"
                 "Tests whether more drift opens prior leverage", fontsize=10)
    ax.set_xticks(sig_vals)
    ax.set_xticklabels([f"{s:.3f}" for s in sig_vals], rotation=0)
    ax.grid(True, alpha=0.25, which="both")

    for s, dlt, p, n in zip(sig_vals, deltas, p_vals, n_per):
        if not math.isnan(p):
            ax.annotate(f"p={p:.2g}\nn={n}", xy=(s, dlt),
                        xytext=(2, 6), textcoords="offset points",
                        fontsize=7.5, ha="left", color="0.3")

    plt.suptitle(
        "§2.3 σ_step regime sweep — Clements 16-mode, Fashion-MNIST classification "
        "(P=500 fixed)",
        fontsize=12, y=1.00,
    )
    plt.tight_layout()
    out = Path("experiments/figures/section23_sigma_sweep_curve.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nsaved {out}")
    plt.close(fig)

    # Numerical summary
    print("\n=== σ_step sweep summary (terminal cal acc, FAB-Weak Δ) ===")
    print(f"{'σ_θ':>7}  {'FAB μ':>7}  {'Weak μ':>7}  {'NPR μ':>7}  {'FAB-Weak Δ':>11}  {'CI95':>6}  {'p paired':>10}  {'n':>3}")
    for i, (sig, tag) in enumerate(SIGMAS):
        fab_v = rows[("fab", tag)]; weak_v = rows[("weak", tag)]; npr_v = rows[("noprior", tag)]
        line = f"{sig:>7.3f}  "
        line += f"{fab_v.mean():>7.3f}  " if fab_v.size else f"{'—':>7}  "
        line += f"{weak_v.mean():>7.3f}  " if weak_v.size else f"{'—':>7}  "
        line += f"{npr_v.mean():>7.3f}  " if npr_v.size else f"{'—':>7}  "
        if not math.isnan(deltas[i]):
            line += f"{deltas[i]:>+11.3f}  {ci_d[i]:>6.3f}  {p_vals[i]:>10.3g}  {n_per[i]:>3}"
        print(line)


if __name__ == "__main__":
    main()

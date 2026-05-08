"""Visualize numerical-hardening smoke results vs baseline."""
import json, os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150,
                     "font.size": 9, "axes.titlesize": 10,
                     "axes.labelsize": 9, "legend.fontsize": 8})

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "experiments" / "pin_pilot" / "artifacts"

SERIES = {
    "baseline (val256, steps300, nmc2, σ0.1)": ART / "smoke_10w_transient_fixed" / "smoke_10w_cal.json",
    "NUMHARD (val1024, steps2000, nmc4, σ0.03)": ART / "smoke_10w_numhard" / "smoke_10w_cal.json",
}

def load(p):
    with open(p) as f:
        d = json.load(f)
    return d["seeds"][0]["windows"], d["accuracy_oracle"]

fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
fig.suptitle(
    "PIN-MNIST composite VI — numerical hardening vs baseline (transient, seed=0, 10 windows)",
    fontsize=11, fontweight="bold")

COLORS = {
    "baseline (val256, steps300, nmc2, σ0.1)": "#a14b4b",
    "NUMHARD (val1024, steps2000, nmc4, σ0.03)": "#2e7d32",
}

for name, path in SERIES.items():
    wins, oracle = load(path)
    w = [x["window"] for x in wins]
    uncal = [x["accuracy_uncal"] for x in wins]
    cal = [x["accuracy_cal"] for x in wins]
    delta = [x["delta_cal_vs_uncal"] for x in wins]
    sp = [x["post_std_mzi_mean"] for x in wins]
    spr = [x["prior_std_mzi_mean"] for x in wins]
    wbar = [x["shrink_w_mzi_mean"] for x in wins]
    wbar_mrr = [x["shrink_w_mrr_mean"] for x in wins]
    vi_steps = [x["vi_steps"] for x in wins]
    d_mzi = [x["drift_mzi_l2"] for x in wins]

    c = COLORS[name]

    # uncal line is the same for both runs (deterministic drift); draw once
    if "baseline" in name:
        axes[0, 0].plot(w, uncal, "k--", lw=1.3, alpha=0.7, label="uncal")
        axes[0, 0].axhline(oracle, color="#555", ls=":", lw=1.0, label=f"oracle={oracle:.3f}")

    axes[0, 0].plot(w, cal, color=c, lw=1.8, marker="o", ms=4, label=f"cal — {name.split(' ')[0]}")
    axes[0, 1].plot(w, delta, color=c, lw=1.8, marker="o", ms=4, label=name.split(" ")[0])
    axes[0, 2].plot(w, sp, color=c, lw=1.8, marker="o", ms=4, label=f"σ_post — {name.split(' ')[0]}")
    if "NUMHARD" in name:
        axes[0, 2].plot(w, spr, color=c, ls="--", lw=1.0, alpha=0.7, label="σ_pri — NUMHARD")
    else:
        axes[0, 2].plot(w, spr, color=c, ls="--", lw=1.0, alpha=0.7, label="σ_pri — baseline")
    axes[1, 0].plot(w, wbar, color=c, lw=1.8, marker="o", ms=4, label=f"MZI — {name.split(' ')[0]}")
    axes[1, 0].plot(w, wbar_mrr, color=c, ls=":", lw=1.2, marker="s", ms=3, label=f"MRR — {name.split(' ')[0]}")
    axes[1, 1].plot(w, vi_steps, color=c, lw=1.8, marker="o", ms=4, label=name.split(" ")[0])
    if "baseline" in name:
        axes[1, 2].plot(w, d_mzi, "k-", lw=1.5, marker="o", ms=4, label="drift MZI (L2)")

axes[0, 0].axhline(0.9006, color="#555", ls=":", lw=0.8)  # redundant but explicit
axes[0, 0].set_ylabel("accuracy"); axes[0, 0].set_xlabel("window")
axes[0, 0].set_title("a. uncal / cal / oracle")
axes[0, 0].legend(loc="lower left", framealpha=0.95)
axes[0, 0].grid(alpha=0.25)
axes[0, 0].set_ylim(0.65, 0.92)

axes[0, 1].axhline(0, color="k", lw=0.8)
axes[0, 1].axhspan(0.02, 0.2, alpha=0.08, color="green")
axes[0, 1].axhspan(-0.1, -0.02, alpha=0.08, color="red")
axes[0, 1].set_ylabel("Δ(cal − uncal)"); axes[0, 1].set_xlabel("window")
axes[0, 1].set_title("b. calibration gain Δ(cal−uncal)")
axes[0, 1].legend(); axes[0, 1].grid(alpha=0.25)

axes[0, 2].axhline(0.02, color="green", ls=":", lw=0.8, alpha=0.7, label="target σ_post≤0.02")
axes[0, 2].set_ylabel("std (rad)"); axes[0, 2].set_xlabel("window")
axes[0, 2].set_title("c. posterior vs prior std (MZI)")
axes[0, 2].legend(fontsize=7); axes[0, 2].grid(alpha=0.25)
axes[0, 2].set_yscale("log")

axes[1, 0].axhline(0.7, color="green", ls=":", lw=0.8, alpha=0.7)
axes[1, 0].axhline(0.3, color="red", ls=":", lw=0.8, alpha=0.7)
axes[1, 0].set_ylabel("w̄ = σ_pri² / (σ_pri²+σ_post²)"); axes[1, 0].set_xlabel("window")
axes[1, 0].set_title("d. shrinkage weight w̄ (green dotted=0.7 target)")
axes[1, 0].legend(fontsize=7); axes[1, 0].grid(alpha=0.25)
axes[1, 0].set_ylim(0, 1)

axes[1, 1].set_ylabel("VI steps used"); axes[1, 1].set_xlabel("window")
axes[1, 1].set_title("e. VI convergence (gradient steps)")
axes[1, 1].legend(); axes[1, 1].grid(alpha=0.25)
axes[1, 1].axhline(300, color="red", ls=":", lw=0.8, alpha=0.5, label="baseline max=300")

axes[1, 2].set_ylabel("drift L2 (rad)"); axes[1, 2].set_xlabel("window")
axes[1, 2].set_title("f. true MZI drift magnitude (deterministic)")
axes[1, 2].legend(); axes[1, 2].grid(alpha=0.25)

plt.tight_layout(rect=[0, 0, 1, 0.96])
out = ART / "viz_numhard_vs_baseline.png"
plt.savefig(out, bbox_inches="tight")
print(f"wrote {out}")

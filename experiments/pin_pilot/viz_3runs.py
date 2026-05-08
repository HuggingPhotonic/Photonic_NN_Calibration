"""Visualize the three local NUMHARD verification runs side-by-side."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150,
                     "font.size": 9, "axes.titlesize": 10,
                     "axes.labelsize": 9, "legend.fontsize": 8})

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "experiments" / "pin_pilot" / "artifacts"

RUNS = [
    ("s0 transient (numhard)",  ART / "smoke_10w_numhard"         / "smoke_10w_cal.json", "#2e7d32"),
    ("s1 transient (numhard)",  ART / "smoke_10w_numhard_s1"      / "smoke_10w_cal.json", "#1565c0"),
    ("s0 steady (numhard)",     ART / "smoke_10w_numhard_steady"  / "smoke_10w_cal.json", "#888888"),
    ("s0 transient baseline",   ART / "smoke_10w_transient_fixed" / "smoke_10w_cal.json", "#a14b4b"),
]

def load(p):
    with open(p) as f:
        d = json.load(f)
    return d["seeds"][0]["windows"], d["accuracy_oracle"], d["regime"]

fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
fig.suptitle(
    "PIN-MNIST composite VI — numerical-hardening verifications (10 windows, seed=0/1 × transient/steady)",
    fontsize=11, fontweight="bold")

for label, path, c in RUNS:
    wins, oracle, regime = load(path)
    w = np.array([x["window"] for x in wins])
    uncal = np.array([x["accuracy_uncal"] for x in wins])
    cal = np.array([x["accuracy_cal"] for x in wins])
    delta = np.array([x["delta_cal_vs_uncal"] for x in wins])
    sp = np.array([x["post_std_mzi_mean"] for x in wins])
    wbar = np.array([x["shrink_w_mzi_mean"] for x in wins])
    vi_steps = np.array([x["vi_steps"] for x in wins])

    ls = "-" if "numhard" in label else "--"
    mk = "o" if "s0" in label else ("s" if "s1" in label else "^")

    axes[0, 0].plot(w, cal, ls=ls, color=c, marker=mk, ms=4, lw=1.6, label=f"cal {label}")
    if "numhard" in label and "s0" in label and "transient" in label:
        axes[0, 0].plot(w, uncal, "k--", alpha=0.5, lw=1.0, label="uncal (transient)")
    if "steady" in label:
        axes[0, 0].plot(w, uncal, ls=":", color="#999", lw=1.0, alpha=0.7)

    axes[0, 1].plot(w, delta, ls=ls, color=c, marker=mk, ms=4, lw=1.6, label=label)
    axes[0, 2].plot(w, sp, ls=ls, color=c, marker=mk, ms=4, lw=1.6, label=label)
    axes[1, 0].plot(w, wbar, ls=ls, color=c, marker=mk, ms=4, lw=1.6, label=label)
    axes[1, 1].plot(w, vi_steps, ls=ls, color=c, marker=mk, ms=4, lw=1.6, label=label)

oracle = 0.9006
axes[0, 0].axhline(oracle, color="k", ls=":", lw=0.8, label=f"oracle={oracle:.3f}")
axes[0, 0].set_ylabel("accuracy"); axes[0, 0].set_xlabel("window")
axes[0, 0].set_title("a. cal accuracy vs oracle (all regimes)")
axes[0, 0].legend(loc="lower left", fontsize=7, framealpha=0.93)
axes[0, 0].grid(alpha=0.25)
axes[0, 0].set_ylim(0.65, 0.92)

axes[0, 1].axhline(0, color="k", lw=0.8)
axes[0, 1].axhspan(0.02, 0.22, alpha=0.08, color="green")
axes[0, 1].axhspan(-0.1, -0.02, alpha=0.08, color="red")
axes[0, 1].set_ylabel("Δ(cal − uncal)"); axes[0, 1].set_xlabel("window")
axes[0, 1].set_title("b. calibration gain")
axes[0, 1].legend(fontsize=7); axes[0, 1].grid(alpha=0.25)

axes[0, 2].axhline(0.02, color="green", ls=":", lw=0.8, alpha=0.7)
axes[0, 2].set_ylabel("σ_post_mzi"); axes[0, 2].set_xlabel("window")
axes[0, 2].set_title("c. MZI posterior std (log)")
axes[0, 2].legend(fontsize=7); axes[0, 2].grid(alpha=0.25)
axes[0, 2].set_yscale("log")

axes[1, 0].axhline(0.7, color="green", ls=":", lw=0.8, alpha=0.7)
axes[1, 0].set_ylabel("w̄_mzi"); axes[1, 0].set_xlabel("window")
axes[1, 0].set_title("d. shrinkage weight")
axes[1, 0].legend(fontsize=7); axes[1, 0].grid(alpha=0.25)
axes[1, 0].set_ylim(0, 1)

axes[1, 1].set_ylabel("VI steps"); axes[1, 1].set_xlabel("window")
axes[1, 1].set_title("e. VI convergence")
axes[1, 1].legend(fontsize=7); axes[1, 1].grid(alpha=0.25)

# Bar chart: per-window Δ(cal-uncal), seed=0 vs seed=1 transient
axes[1, 2].set_title("f. per-window Δ(cal−uncal) transient, seed=0 vs seed=1")
s0_wins, _, _ = load(ART / "smoke_10w_numhard" / "smoke_10w_cal.json")
s1_wins, _, _ = load(ART / "smoke_10w_numhard_s1" / "smoke_10w_cal.json")
wx = np.arange(10)
axes[1, 2].bar(wx - 0.2, [x["delta_cal_vs_uncal"] for x in s0_wins], 0.4, color="#2e7d32", label="seed=0")
axes[1, 2].bar(wx + 0.2, [x["delta_cal_vs_uncal"] for x in s1_wins], 0.4, color="#1565c0", label="seed=1")
axes[1, 2].axhline(0, color="k", lw=0.8)
axes[1, 2].axhline(0.02, color="green", ls=":", lw=0.8)
axes[1, 2].set_xlabel("window"); axes[1, 2].set_ylabel("Δ(cal−uncal)")
axes[1, 2].legend(fontsize=8); axes[1, 2].grid(alpha=0.25)
axes[1, 2].set_xticks(wx)

plt.tight_layout(rect=[0, 0, 1, 0.96])
out = ART / "viz_numhard_3runs.png"
plt.savefig(out, bbox_inches="tight")
print(f"wrote {out}")

#!/usr/bin/env python3
"""Controller gain robustness — Supplementary figure for §2.3.

Claim: the FAB-prior lift is not fragile to the controller gain.
Evidence: across g ∈ {0.5, 1.0, 1.5} on the same 3 seeds (FAB, blockdiag
composite), the final-window acc_cal is within ±tol of the g=1.0 baseline.

Data:
  outputs/task_recovery_s23sidecar_remote/fab/gaingrid_{0p5,1p0,1p5}/
    vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50/seed_{000,001,002}.json

Panels:
  A. per-seed acc_cal vs gain (3 × 3 grid of points, lines connect same seed)
  B. FAB − UNCAL lift vs gain (paired, same seed)
  C. mean ± CI acc_cal at w=50 for each gain (3 bars)
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("outputs/task_recovery_s23sidecar_remote/fab")
GAINS = [(0.5, "0p5"), (1.0, "1p0"), (1.5, "1p5")]
SEEDS = [0, 1, 2]
SUB = "vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"

def load(gain_tag: str) -> dict[int, list]:
    d = ROOT / f"gaingrid_{gain_tag}" / SUB
    out = {}
    for s in SEEDS:
        p = d / f"seed_{s:03d}.json"
        if p.exists():
            dat = json.loads(p.read_text())
            if isinstance(dat, list) and dat:
                out[s] = dat
    return out

# Load -----------------------------------------------------------------
data = {}
for g, tag in GAINS:
    data[g] = load(tag)
    print(f"gain={g}  loaded_seeds={sorted(data[g])}")

missing = [(g, s) for g, _ in GAINS for s in SEEDS if s not in data[g]]
if missing:
    print(f"WARNING: missing cells: {missing}", file=sys.stderr)

# Arrays ---------------------------------------------------------------
def final(d, key): return np.array([d[s][-1][key] for s in sorted(d)])
def final_seed(d, s, key): return d[s][-1][key] if s in d else np.nan

acc_cal = {g: final(data[g], "acc_cal") for g, _ in GAINS}
acc_uncal = {g: final(data[g], "acc_uncal") for g, _ in GAINS}
lift = {g: acc_cal[g] - acc_uncal[g] for g, _ in GAINS}

# Plot -----------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
fig.suptitle("§2.3 supplementary — controller gain robustness (FAB × blockdiag composite, 3 seeds)",
             fontsize=12, y=0.99)

# Panel A: acc_cal vs gain, seed-connected
ax = axes[0]
g_vals = [g for g, _ in GAINS]
for s in SEEDS:
    y = [final_seed(data[g], s, "acc_cal") for g, _ in GAINS]
    ax.plot(g_vals, y, "o-", label=f"seed {s}", lw=1.8, markersize=9)
ax.set_xlabel("controller gain g")
ax.set_ylabel("acc_cal at w=50")
ax.set_xticks(g_vals)
ax.set_title("A. per-seed trajectories")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9, loc="lower right")
ax.set_ylim(0, 1.0)

# Panel B: lift vs gain
ax = axes[1]
for s in SEEDS:
    y = [final_seed(data[g], s, "acc_cal") - final_seed(data[g], s, "acc_uncal")
         for g, _ in GAINS]
    ax.plot(g_vals, y, "s-", label=f"seed {s}", lw=1.8, markersize=9)
ax.axhline(0, color="k", lw=1)
ax.set_xlabel("controller gain g")
ax.set_ylabel("acc_cal − acc_uncal (paired)")
ax.set_xticks(g_vals)
ax.set_title("B. FAB−UNCAL lift vs gain")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9, loc="best")

# Panel C: mean ± 95% CI bars
ax = axes[2]
means, cis = [], []
for g, _ in GAINS:
    a = acc_cal[g]
    if len(a) >= 2:
        means.append(a.mean())
        cis.append(1.96 * a.std(ddof=1) / np.sqrt(len(a)))
    else:
        means.append(a.mean() if len(a) else np.nan); cis.append(0)
bars = ax.bar(g_vals, means, 0.3, yerr=cis, capsize=6,
              color=["#c74a4a", "#2a6fba", "#5d7a66"],
              edgecolor="k", linewidth=0.6, alpha=0.88)
for x, m, c in zip(g_vals, means, cis):
    if not np.isnan(m):
        ax.text(x, m + c + 0.02, f"{m:.2f}", ha="center", fontsize=9)
ax.set_xlabel("controller gain g")
ax.set_ylabel("mean acc_cal at w=50 (±95% CI)")
ax.set_xticks(g_vals)
ax.set_title("C. pooled mean per gain")
ax.set_ylim(0, 1.0)
ax.grid(True, alpha=0.3, axis="y")

# Robustness annotation (max deviation from g=1.0)
if all(not np.isnan(m) for m in means):
    base = means[1]  # g=1.0
    dev = max(abs(means[0] - base), abs(means[2] - base))
    ax.text(1.0, 0.05, f"|Δ mean| ≤ {dev:.3f}\nacross g ∈ [0.5, 1.5]",
            ha="center", fontsize=9, color="#222",
            bbox=dict(facecolor="#eee", edgecolor="#aaa", pad=4))

plt.tight_layout(rect=[0, 0, 1, 0.93])

out = Path("experiments/figures/gain_robustness.png")
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=140, bbox_inches="tight")
print(f"saved {out}")

# Stdout table ---------------------------------------------------------
print("\n=== gain robustness summary ===")
print(f"{'gain':>6s} {'n':>3s} {'acc_cal mean':>13s} {'±CI':>6s} {'lift mean':>11s} {'±CI':>6s}")
for g, _ in GAINS:
    a = acc_cal[g]; l = lift[g]
    ac = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) >= 2 else 0
    lc = 1.96 * l.std(ddof=1) / np.sqrt(len(l)) if len(l) >= 2 else 0
    print(f"{g:>6.2f} {len(a):>3d} {a.mean():>13.3f} {ac:>6.3f} {l.mean():>11.3f} {lc:>6.3f}")

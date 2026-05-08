"""§2.5 operational-equivalence summary (multi-action × N=5 ε=20 σ=0.01).

Three-panel side-by-side at the action level:
  - param-space recovery (η_mzi, cos_mzi) — should be ≈ 0
  - probe-predictive recovery (pred_recovered_frac) — should be > 0 stably
  - motion-output recovery (mpjpe_recovered_frac, late w=2..9) — high variance

This is the headline figure for the §2.5 paper text: "parameters non-identifiable;
output-space (probe predictive) recovery is the operational claim".
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "outputs/pin_motion_v2_ma_pw_e20"
OUT = ROOT / "experiments/figures/pin_motion_section25_opeq_summary.png"
NAME_RE = re.compile(r"seed_(\d+)_act_(\d+)_eps_([0-9.]+)_W_(\d+)\.json$")
ACTIONS = [1, 5, 15]


def load() -> dict:
    by_act = defaultdict(list)
    for fp in sorted(IN_DIR.glob("seed_*_act_*.json")):
        m = NAME_RE.search(fp.name)
        if not m:
            continue
        d = json.loads(fp.read_text())
        sr = d["ladder"][0]["seed_results"][0]
        sr["_seed"] = int(m.group(1))
        by_act[int(m.group(2))].append(sr)
    return by_act


def main() -> None:
    by_act = load()

    # collect per-action arrays
    eta = {a: np.array([s["recovery"]["eta_mzi"] for s in by_act[a]]) for a in ACTIONS}
    cosm = {a: np.array([s["recovery"]["cos_mzi"] for s in by_act[a]]) for a in ACTIONS}
    pred = {a: np.array([s["final"]["pred_recovered_frac"] for s in by_act[a]]) for a in ACTIONS}
    late_mpjpe = {
        a: np.array([
            np.nanmean([w["mpjpe_recovered_frac"] for w in s["per_window"] if 2 <= w["w"] <= 9])
            for s in by_act[a]
        ])
        for a in ACTIONS
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))

    # Panel A: parameter-space recovery (η_mzi, cos_mzi)
    ax = axes[0]
    width = 0.35
    x = np.arange(len(ACTIONS))
    eta_means = [eta[a].mean() for a in ACTIONS]
    eta_sds = [eta[a].std(ddof=1) for a in ACTIONS]
    cos_means = [cosm[a].mean() for a in ACTIONS]
    cos_sds = [cosm[a].std(ddof=1) for a in ACTIONS]
    ax.bar(x - width / 2, eta_means, width, yerr=eta_sds, color="tab:red",
           label="η_mzi  (||cal−true|| / ||uncal−true|| − 1, want > 0)", capsize=4)
    ax.bar(x + width / 2, cos_means, width, yerr=cos_sds, color="tab:orange",
           label="cos(Δμ, Δz_true)  (want → 1)", capsize=4)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"act {a}" for a in ACTIONS])
    ax.set_title("(A) Parameter-space recovery — FAIL\n(NN identifiability)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3, axis="y")

    # Panel B: probe-predictive recovery (operational equivalence)
    ax = axes[1]
    means = [pred[a].mean() for a in ACTIONS]
    sds = [pred[a].std(ddof=1) for a in ACTIONS]
    bars = ax.bar(x, means, yerr=sds, color="tab:green", capsize=4)
    for i, a in enumerate(ACTIONS):
        for v in pred[a]:
            ax.scatter(x[i], v, s=20, color="black", zorder=3, alpha=0.7)
    ax.axhline(0.30, color="red", lw=1.0, ls="--", label="threshold (0.30)")
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"act {a}" for a in ACTIONS])
    ax.set_ylabel("pred_recovered_frac")
    ax.set_title("(B) Probe-predictive recovery — PASS\n(operational equivalence)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3, axis="y")
    ax.set_ylim(-0.1, 0.8)

    # Panel C: motion-output rec_frac (late, w=2..9)
    ax = axes[2]
    means = [late_mpjpe[a].mean() for a in ACTIONS]
    sds = [late_mpjpe[a].std(ddof=1) for a in ACTIONS]
    ax.bar(x, means, yerr=sds, color="tab:blue", capsize=4)
    for i, a in enumerate(ACTIONS):
        for v in late_mpjpe[a]:
            ax.scatter(x[i], v, s=20, color="black", zorder=3, alpha=0.7)
    ax.axhline(0.30, color="red", lw=1.0, ls="--", label="PASS_T1 (≥ 0.30)")
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"act {a}" for a in ACTIONS])
    ax.set_ylabel("late-window (w=2..9) mean rec_frac")
    ax.set_title("(C) Motion-output recovery — UNSTABLE\n(iterative refinement amplifies)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3, axis="y")
    ax.set_ylim(-1.5, 1.0)

    fig.suptitle(
        "§2.5 operational-equivalence summary  (canonical ε=20 σ=0.01 W=10, N=5 × 3 actions)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"wrote: {OUT}")
    plt.close(fig)


if __name__ == "__main__":
    main()

"""§11.11 multi-action × ε × W recovery figure.

Reads outputs/pin_motion_v2_multiaction/seed_*.json (Yan-aligned schema),
groups by (action, ε, W=5) and (action, ε, W=1), plots:
  Panel A: mpjpe_recovered_frac per action × ε at W=5
  Panel B: W=1 vs W=5 lift per action × ε
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAME_RE = re.compile(r"seed_(\d+)_act_(\d+)_eps_([0-9]+(?:\.[0-9]+)?)_W_(\d+)\.json$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="outputs/pin_motion_v2_multiaction")
    ap.add_argument("--out", default=str(
        ROOT / "experiments/figures/pin_motion_section25_multiaction_yan.png"))
    args = ap.parse_args()

    by_key: dict[tuple[int, float, int], list[float]] = {}
    in_dir = ROOT / args.in_dir if not Path(args.in_dir).is_absolute() else Path(args.in_dir)
    for fp in sorted(in_dir.glob("seed_*_act_*.json")):
        m = NAME_RE.search(fp.name)
        if not m:
            continue
        act = int(m.group(2)); eps = float(m.group(3)); W = int(m.group(4))
        d = json.loads(fp.read_text())
        if not d.get("ladder"):
            continue
        sr = d["ladder"][0]["seed_results"][0]
        mrec = sr["final"].get("mpjpe_recovered_frac")
        if mrec is None or np.isnan(mrec):
            continue
        by_key.setdefault((act, eps, W), []).append(mrec)

    if not by_key:
        print("no data")
        return

    actions = sorted(set(k[0] for k in by_key))
    eps_list = sorted(set(k[1] for k in by_key))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(
        "§11.11 multi-action recovery (Yan-aligned, σ=1.5 mrad/win baseline)",
        fontsize=12, fontweight="bold")

    # Panel A: mpjpe_rec at W=5 per action × ε
    ax = axes[0]
    width = 0.8 / len(eps_list)
    x = np.arange(len(actions))
    for i, eps in enumerate(eps_list):
        means = []
        sds = []
        for act in actions:
            vals = by_key.get((act, eps, 5), [])
            if not vals:
                means.append(np.nan); sds.append(0); continue
            means.append(np.mean(vals)); sds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0)
        offset = (i - (len(eps_list) - 1) / 2) * width
        ax.bar(x + offset, means, width, yerr=sds, capsize=3,
               label=f"ε={eps:.0f} ({eps*1.5:.1f}mrad)")
    ax.axhline(0.30, color="green", ls="--", lw=1, alpha=0.7); ax.text(len(actions)-0.5, 0.32, "PASS_T1", color="green", fontsize=8, ha="right")
    ax.axhline(0.20, color="orange", ls="--", lw=1, alpha=0.7); ax.text(len(actions)-0.5, 0.22, "PASS_T2", color="orange", fontsize=8, ha="right")
    ax.axhline(0, color="black", ls=":", lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels([f"action {a}" for a in actions])
    ax.set_ylabel("mpjpe_recovered_frac (W=5)")
    ax.set_title("(A) Per-action recovery at W=5", fontsize=10)
    ax.legend(loc="best", fontsize=9); ax.grid(axis="y", alpha=0.3)

    # Panel B: W=5 lift over W=1 per action × ε
    ax = axes[1]
    for i, eps in enumerate(eps_list):
        lifts = []
        for act in actions:
            v1 = by_key.get((act, eps, 1), [])
            v5 = by_key.get((act, eps, 5), [])
            if not v1 or not v5:
                lifts.append(np.nan); continue
            lifts.append(np.mean(v5) - np.mean(v1))
        offset = (i - (len(eps_list) - 1) / 2) * width
        ax.bar(x + offset, lifts, width, label=f"ε={eps:.0f}")
    ax.axhline(0, color="black", ls=":", lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels([f"action {a}" for a in actions])
    ax.set_ylabel("Δ mpjpe_recovered_frac (W=5 − W=1)")
    ax.set_title("(B) Multi-window pooling lift", fontsize=10)
    ax.legend(loc="best", fontsize=9); ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140, bbox_inches="tight", facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

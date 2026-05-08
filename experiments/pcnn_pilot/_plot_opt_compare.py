"""3-panel visualization of the PCNN IEKF-sign optimization sweep.

Panels:
  (a) per-window accuracy_cal curves (pooled mean + per-seed band) for the
      4 main configs — baseline / opt_v3 / dl=1.0 / dl=1.0+opt_v3.
  (b) segment-means bar chart (early 0-9, mid 10-19, late 20-29).
  (c) 1-seed Δλ sweep (0.5/1.0/1.5/2.0 nm) — per-window cal.

Reads from outputs/pcnn_pilot_hybrid/opt_smoke/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("outputs/pcnn_pilot_hybrid/opt_smoke")


def _cal_matrix(path: Path) -> np.ndarray:
    """Returns [n_seeds, n_windows] of accuracy_cal."""
    with open(path) as f:
        d = json.load(f)
    cals = [[w["accuracy_cal"] for w in s["windows"]] for s in d["seeds"]]
    n = min(len(c) for c in cals)
    return np.array([c[:n] for c in cals])


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

    # ---------- (a) per-window cal curves for 4 main configs ----------
    configs = [
        ("baseline (Δλ=0.5)",       ROOT / "validate_baseline/smoke_50w_iekf-sign.json", "tab:gray",   "-"),
        ("opt_v3 (Δλ=0.5+stab.)",   ROOT / "validate_v3/smoke_50w_iekf-sign.json",        "tab:orange", "--"),
        ("Δλ=1.0 (vanilla)",        ROOT / "dl_1.0_3seed/smoke_50w_iekf-sign.json",       "tab:blue",   "-"),
        ("Δλ=1.0 + opt_v3",         ROOT / "dl_1.0_v3_3seed/smoke_50w_iekf-sign.json",    "tab:red",    "--"),
    ]

    ax = axes[0]
    for label, path, color, ls in configs:
        M = _cal_matrix(path)  # (S, W)
        x = np.arange(M.shape[1])
        m = M.mean(0)
        lo = M.min(0)
        hi = M.max(0)
        ax.fill_between(x, lo, hi, color=color, alpha=0.12)
        ax.plot(x, m, color=color, linestyle=ls, label=label, linewidth=2)

    # oracle from baseline JSON
    with open(configs[0][1]) as f:
        oracle = float(json.load(f)["accuracy_oracle"])
    ax.axhline(oracle, color="k", linestyle=":", linewidth=1, label=f"oracle={oracle:.3f}")

    ax.set_xlabel("window")
    ax.set_ylabel("accuracy_cal (pooled)")
    ax.set_title("(a) per-window cal (3 seeds, shaded = min–max)")
    ax.set_ylim(0.2, 1.0)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    # ---------- (b) segment bars ----------
    ax = axes[1]
    segs = [("early\n(0-9)", slice(0, 10)),
            ("mid\n(10-19)", slice(10, 20)),
            ("late\n(20-29)", slice(20, 30))]
    n_cfg = len(configs)
    bar_w = 0.8 / n_cfg
    x0 = np.arange(len(segs))
    for i, (label, path, color, _) in enumerate(configs):
        M = _cal_matrix(path)
        means = [M[:, s].mean() for _, s in segs]
        stds  = [M[:, s].mean(1).std() for _, s in segs]  # across-seed std of per-seed segment mean
        ax.bar(
            x0 + (i - (n_cfg - 1) / 2) * bar_w,
            means,
            bar_w * 0.95,
            yerr=stds,
            color=color,
            alpha=0.85,
            label=label,
            capsize=3,
        )

    ax.set_xticks(x0)
    ax.set_xticklabels([s[0] for s in segs])
    ax.set_ylabel("segment mean accuracy_cal")
    ax.set_title("(b) early / mid / late means (err = 3-seed std)")
    ax.set_ylim(0.2, 1.0)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    # ---------- (c) Δλ sweep (1-seed) ----------
    ax = axes[2]
    sweeps = [
        ("Δλ=0.5", ROOT / "validate_baseline/smoke_50w_iekf-sign.json",  "tab:gray"),
        ("Δλ=1.0", ROOT / "dl_1.0/smoke_50w_iekf-sign.json",             "tab:blue"),
        ("Δλ=1.5", ROOT / "dl_1.5/smoke_50w_iekf-sign.json",             "tab:green"),
        ("Δλ=2.0", ROOT / "dl_2.0/smoke_50w_iekf-sign.json",             "tab:purple"),
    ]
    for label, path, color in sweeps:
        M = _cal_matrix(path)
        cals = M[0]  # seed 0 only — 1-seed sweep
        ax.plot(np.arange(len(cals)), cals, color=color, marker=".", label=label, linewidth=1.6, markersize=4)

    ax.axhline(oracle, color="k", linestyle=":", linewidth=1)
    ax.set_xlabel("window")
    ax.set_ylabel("accuracy_cal (seed 0)")
    ax.set_title("(c) Δλ sweep, 1 seed")
    ax.set_ylim(0.2, 1.0)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = ROOT / "opt_compare.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

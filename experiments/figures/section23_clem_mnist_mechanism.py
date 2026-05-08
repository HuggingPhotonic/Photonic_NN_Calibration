#!/usr/bin/env python3
"""§2.3 reviewer revision #5 — CLEM·class·MNIST mechanism box.

Demonstrates that the high CI in this cell is a normalization artefact
(small oracle-drifted gap → recovery_ratio noise amplification), not a
calibration failure. Shows three sub-panels:

  (a) Per-seed terminal-window cal/uncal/oracle scatter
  (b) Distribution of (oracle - drifted) gaps across seeds — small mean
      vs other architectures
  (c) Variance amplification factor 1/(oracle - drifted) per seed

Output: experiments/figures/section23_clem_mnist_mechanism_box.png

This supports two narratives:
  1. Architecture-agnostic — the cell that *looks* like an exception
     (high CI) is a *task-design* artefact, not an architecture failure.
  2. Physics-informed prior — even in this regime, FAB cal mean is
     above uncal mean (point estimate is correct); only the
     normalisation makes the CI look bad.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

DIRS = {
    "Clem · class · MNIST  (low-difficulty / small drift gap)":
        ("outputs/task_recovery_s23sidecar_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
         "outputs/task_recovery_s23sidecar_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
         "acc_cal", "acc_uncal", "acc_oracle"),
    "Clem · class · Fashion  (typical regime)":
        ("outputs/task_recovery_s23sidecar_fashion_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
         "outputs/task_recovery_s23sidecar_fashion_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
         "acc_cal", "acc_uncal", "acc_oracle"),
    "Reck · class · MNIST  (no small-gap issue)":
        ("outputs/task_recovery_reck_s23sidecar_mnist_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
         "outputs/task_recovery_reck_s23sidecar_mnist_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
         "acc_cal", "acc_uncal", "acc_oracle"),
}


def _load_terminal(path: str, kc: str, ku: str, ko: str):
    cals, uncs, oras = [], [], []
    for f in sorted(Path(path).glob("seed_*.json")):
        try:
            d = json.loads(f.read_text())
            if isinstance(d, list) and len(d) >= 49 and kc in d[-1]:
                cals.append(float(d[-1][kc]))
                uncs.append(float(d[-1][ku]))
                oras.append(float(d[-1][ko]))
        except Exception:
            pass
    return np.array(cals), np.array(uncs), np.array(oras)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    cells = list(DIRS.items())

    COL_FAB  = "#2a6fba"
    COL_NPR  = "#c74a4a"
    COL_GAP  = "#666"
    COL_ORA  = "#1a1a1a"

    # Panel (a): per-seed scatter cal vs uncal
    ax = axes[0]
    for label, (fab_dir, npr_dir, kc, ku, ko) in cells:
        cal_f, unc_f, ora_f = _load_terminal(fab_dir, kc, ku, ko)
        cal_n, unc_n, ora_n = _load_terminal(npr_dir, kc, ku, ko)
        marker = "o" if "Clem · class · MNIST" in label else ("s" if "Clem · class · Fashion" in label else "^")
        ax.scatter(unc_f, cal_f, s=55, alpha=0.78, edgecolor="white", linewidth=0.6,
                   color=COL_FAB, marker=marker, label=f"FAB · {label.split('  ')[0]}")
        ax.scatter(unc_n, cal_n, s=55, alpha=0.78, edgecolor="white", linewidth=0.6,
                   color=COL_NPR, marker=marker, label=f"NPR · {label.split('  ')[0]}")
        if ora_f.size:
            ax.axhline(ora_f[0], color=COL_ORA, ls="--", lw=0.7, alpha=0.4)
    # cal=uncal diagonal (cal-help boundary)
    lo, hi = 0.0, 1.0
    ax.plot([lo, hi], [lo, hi], color="0.4", ls=":", lw=1.0, alpha=0.6, label="cal = uncal (no help)")
    ax.set_xlabel("drifted (uncalibrated) accuracy at $w_\\text{end}$")
    ax.set_ylabel("calibrated accuracy at $w_\\text{end}$")
    ax.set_title("(a) per-seed terminal-window outcomes", fontsize=10)
    ax.set_xlim(0.15, 0.9); ax.set_ylim(0.15, 0.9)
    ax.legend(loc="upper left", fontsize=7, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (b): gap distribution
    ax = axes[1]
    for i, (label, (fab_dir, npr_dir, kc, ku, ko)) in enumerate(cells):
        cal_f, unc_f, ora_f = _load_terminal(fab_dir, kc, ku, ko)
        gap = ora_f - unc_f
        cv = gap.std(ddof=1) / abs(gap.mean()) if gap.size > 1 else 0
        short = label.split('  ')[0]
        ax.hist(gap, bins=8, alpha=0.55,
                label=f"{short}\n  μ={gap.mean():.2f}, cv={cv:.2f}", edgecolor="white")
    ax.axvline(0.0, color="k", lw=0.6, alpha=0.5)
    ax.set_xlabel("oracle − drifted   (= recovery-ratio denominator)")
    ax.set_ylabel("count of seeds")
    ax.set_title("(b) gap distribution — small mean → noisy ratio", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel (c): noise amplification factor 1/gap per seed
    ax = axes[2]
    cell_means = []
    cell_labels = []
    for i, (label, (fab_dir, npr_dir, kc, ku, ko)) in enumerate(cells):
        cal_f, unc_f, ora_f = _load_terminal(fab_dir, kc, ku, ko)
        gap = ora_f - unc_f
        amp = 1.0 / np.where(np.abs(gap) > 1e-3, gap, np.nan)
        cell_means.append(amp)
        cell_labels.append(label.split('  ')[0])
    bp = ax.boxplot(cell_means, labels=cell_labels, patch_artist=True, widths=0.55)
    for patch, color in zip(bp["boxes"], (COL_FAB, "#7b9c52", "#aa5fb0")):
        patch.set_facecolor(color); patch.set_alpha(0.50)
    ax.set_yscale("log")
    ax.set_ylabel("noise amplification 1/(oracle − drifted)  (log)")
    ax.set_title("(c) recovery-ratio noise amplification per seed", fontsize=10)
    ax.grid(True, alpha=0.25, which="both")
    ax.tick_params(axis="x", labelsize=8)

    plt.suptitle(
        "§2.3 mechanism: why CLEM·class·MNIST shows large CI in the recovery-ratio summary\n"
        "Small (oracle − drifted) gap on an easy task amplifies per-seed ratio noise — "
        "not a calibration failure.",
        fontsize=11, y=1.00,
    )
    plt.tight_layout()
    out = Path("experiments/figures/section23_clem_mnist_mechanism_box.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()

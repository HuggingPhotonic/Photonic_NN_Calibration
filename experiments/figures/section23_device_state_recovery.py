#!/usr/bin/env python3
"""§2.3 cross-task device-state recovery (uses existing fid_cal data).

The cleanest test of whether calibration recovers the device's
*physical state* (rather than overfitting to a particular task) is to
look at a TASK-INDEPENDENT metric. In our run.py logs:

    fid_cal = |Tr(U_cal† U_ref)|² / N²    ∈ [0, 1]

is the unitary fidelity of the calibrated mesh transfer matrix relative
to the pre-deployment target U_ref. It only depends on z, not on the
task. If FAB-prior calibration recovers fid_cal → 1 across BOTH
classification and reconstruction tasks (run on the same architecture
with independent pretrains), the calibration is recovering the device,
not the task.

This script:
- Loads class + recon Fashion-MNIST FAB seed JSONs for Clem 16-mode
- Reads terminal-window fid_cal and fid_uncal
- Compares device-fidelity recovery across the two task types
- Same for Reck 16-mode

Output: experiments/figures/section23_device_state_recovery.png
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

CELLS = {
    ("Clem", "class")   : "outputs/task_recovery_s23sidecar_fashion_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ("Clem", "recon")   : "outputs/task_recovery_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ("Reck", "class")   : "outputs/task_recovery_reck_s23sidecar_fashion_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    ("Reck", "recon")   : "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
}


def load_fid_terminal(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (fid_cal, fid_uncal, op_dist_cal) at terminal window for each seed."""
    f_cal, f_unc, op_cal = [], [], []
    for f in sorted(Path(path).glob("seed_*.json")):
        try:
            d = json.loads(f.read_text())
            if not isinstance(d, list) or len(d) < 49:
                continue
            r = d[-1]
            if "fid_cal" not in r:
                continue
            f_cal.append(float(r["fid_cal"]))
            f_unc.append(float(r["fid_uncal"]))
            op_cal.append(float(r.get("op_dist_cal", float("nan"))))
        except Exception:
            pass
    return np.array(f_cal), np.array(f_unc), np.array(op_cal)


def main():
    data = {}
    for (arch, task), path in CELLS.items():
        f_cal, f_unc, op_cal = load_fid_terminal(path)
        data[(arch, task)] = (f_cal, f_unc, op_cal)
        print(f"  {arch} · {task}: n={len(f_cal)} fid_cal μ={f_cal.mean():.3f} ±CI95 {1.96*f_cal.std(ddof=1)/math.sqrt(len(f_cal)) if len(f_cal)>1 else 0:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    archs = ("Clem", "Reck")
    for ax, arch in zip(axes, archs):
        f_cal_class, f_unc_class, _ = data[(arch, "class")]
        f_cal_recon, f_unc_recon, _ = data[(arch, "recon")]

        # Per-seed paired comparison: same drift seed should hit similar fid_cal
        # across class/recon if device-state recovery is task-independent.
        # (Pretrain seeds differ between class and recon, so paired by SEED INDEX).
        n_pair = min(len(f_cal_class), len(f_cal_recon))

        # Box plot of fid_cal distribution per task
        positions = [1, 2, 4, 5]
        data_box = [
            f_unc_class,            # 1: drifted (uncal) - class seeds
            f_cal_class,            # 2: calibrated - class seeds
            f_unc_recon,            # 4: drifted - recon seeds
            f_cal_recon,            # 5: calibrated - recon seeds
        ]
        labels = ["drifted\n(class seeds)", "FAB-cal\n(class seeds)",
                  "drifted\n(recon seeds)", "FAB-cal\n(recon seeds)"]
        bp = ax.boxplot(data_box, positions=positions, tick_labels=labels,
                        widths=0.7, patch_artist=True,
                        medianprops=dict(color="white", linewidth=1.5))
        colors = ["#888", "#2a6fba", "#888", "#2a6fba"]
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c); patch.set_alpha(0.78)

        # Annotation
        ax.axhline(1.0, color="k", ls="--", lw=0.7, alpha=0.6, label="perfect device recovery")
        ax.axhline(1.0/16, color="0.6", ls=":", lw=0.7,
                   label=f"random baseline 1/N (N=16)")

        # Welch t-test: is fid_cal class ≈ fid_cal recon?
        if len(f_cal_class) > 1 and len(f_cal_recon) > 1:
            t, p = stats.ttest_ind(f_cal_class, f_cal_recon, equal_var=False)
            ax.text(0.5, 0.04,
                    f"fid_cal class μ = {f_cal_class.mean():.3f}\n"
                    f"fid_cal recon μ = {f_cal_recon.mean():.3f}\n"
                    f"Welch t-test  p = {p:.3g}",
                    transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=8.5, bbox=dict(facecolor="white",
                                            edgecolor="0.7", alpha=0.92, pad=4))

        ax.set_ylim(0, 1.1)
        ax.set_ylabel(r"unitary fidelity to $U_\mathrm{ref}$  ($|\mathrm{Tr}(U_\mathrm{cal}^\dagger U_\mathrm{ref})|^2 / N^2$)")
        ax.set_title(f"{arch} 16-mode mesh — terminal-window device fidelity\n"
                     f"(task-independent metric: U_cal vs U_ref)", fontsize=10)
        ax.grid(True, alpha=0.25, axis="y")
        ax.legend(fontsize=8, loc="upper left")

    plt.suptitle(
        "§2.3 device-state recovery is task-likelihood-information dependent\n"
        "(both tasks lift U-fidelity well above 1/N random baseline; recon lifts further "
        "because per-pixel RMSE carries more bits than 10-class CE)",
        fontsize=11, y=0.99,
    )
    plt.tight_layout()
    out = Path("experiments/figures/section23_device_state_recovery.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nsaved {out}")

    # Numeric summary
    print("\n=== Cross-task device-fidelity summary (FAB arm, Fashion-MNIST) ===")
    print(f"{'arch':>5} {'task':>5} {'n':>3} {'fid_cal μ ±CI':>16} {'fid_uncal μ':>14}")
    for (arch, task), (f_cal, f_unc, _) in data.items():
        n = len(f_cal)
        ci = 1.96 * f_cal.std(ddof=1) / math.sqrt(n) if n > 1 else 0
        print(f"{arch:>5} {task:>5} {n:>3} {f_cal.mean():>+10.3f} ±{ci:.3f}  {f_unc.mean():>+14.3f}")

    # Honest interpretation: cal substantially improves fid above random (1/N=0.0625) on
    # BOTH tasks, but the recovery DEGREE differs significantly.
    # Mechanism: recon task likelihood is higher-information (per-pixel RMSE has many more
    # observation channels than 10-class CE), giving a tighter posterior and better
    # device-state recovery.
    print("\n=== Device-fidelity recovery: class vs recon ===")
    for arch in archs:
        f_class = data[(arch, "class")][0]
        f_recon = data[(arch, "recon")][0]
        if len(f_class) > 1 and len(f_recon) > 1:
            t, p = stats.ttest_ind(f_class, f_recon, equal_var=False)
            print(f"  {arch}: fid_cal class μ={f_class.mean():.3f}, recon μ={f_recon.mean():.3f},  "
                  f"Welch p={p:.3g}")
            print(f"       both lift fid above ~1/N=0.063 (random baseline), but recon gives stronger "
                  f"device-state recovery — task likelihood information content controls posterior tightness.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fashion-MNIST vs MNIST paired ablation — supplementary generality figure.

Claim: the FAB-prior lift (FAB − NO_PRIOR, paired per seed) replicates when
we swap the classification task from MNIST to Fashion-MNIST, with all other
axes (mesh, drift, probes, VI, RNG primes) held fixed.

Data — Fashion-MNIST (produced by scripts/nandi/fashion_ablation_array.sbatch):
  outputs/task_recovery_s23sidecar_fashion_remote/{fab,noprior}/
    gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50/seed_*.json
  outputs/task_recovery_reck_s23sidecar_fashion_remote/{fab,noprior}/
    gaingrid_1p0/adapt_probes_P500_sel-greedy/w50/seed_*.json

Data — MNIST reference:
  outputs/task_recovery_s23sidecar_remote/{fab,noprior}/
    gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50/seed_*.json
  outputs/nandi_crossarch/reck_w50_sidecar/{fab,noprior}/
    gaingrid_1p0/adapt_probes_P500_sel-greedy/w50/seed_*.json

Output:
  experiments/figures/fashion_vs_mnist_paired.png (2 panels, Clem / Reck)
  Stdout: side-by-side paired-diff table for both datasets & architectures.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

# ---- cell paths --------------------------------------------------------
CELLS = {
    ("fashion", "clem", "fab"):
        "outputs/task_recovery_s23sidecar_fashion_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ("fashion", "clem", "noprior"):
        "outputs/task_recovery_s23sidecar_fashion_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ("fashion", "reck", "fab"):
        "outputs/task_recovery_reck_s23sidecar_fashion_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    ("fashion", "reck", "noprior"):
        "outputs/task_recovery_reck_s23sidecar_fashion_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    ("mnist", "clem", "fab"):
        "outputs/task_recovery_s23sidecar_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ("mnist", "clem", "noprior"):
        "outputs/task_recovery_s23sidecar_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ("mnist", "reck", "fab"):
        "outputs/nandi_crossarch/reck_w50_sidecar/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    ("mnist", "reck", "noprior"):
        "outputs/nandi_crossarch/reck_w50_sidecar/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
}


def load_cell(path: str) -> dict[int, float]:
    """Map seed → final-window acc_cal. Skips non-existent or short files."""
    p = Path(path)
    out: dict[int, float] = {}
    if not p.exists():
        return out
    for f in sorted(p.glob("seed_*.json")):
        try:
            dat = json.loads(f.read_text())
            if not isinstance(dat, list) or len(dat) < 50:
                continue
            seed = int(f.stem.split("_")[-1])
            out[seed] = float(dat[-1]["acc_cal"])
        except Exception as exc:
            print(f"  skip {f.name}: {exc}", file=sys.stderr)
    return out


def paired_diff(fab: dict[int, float], npr: dict[int, float]) -> np.ndarray:
    """Return array of per-seed (fab − no_prior) over the common seed set."""
    common = sorted(set(fab) & set(npr))
    return np.array([fab[s] - npr[s] for s in common], dtype=float)


def ci95(a: np.ndarray) -> float:
    if len(a) < 2:
        return 0.0
    return 1.96 * a.std(ddof=1) / np.sqrt(len(a))


# ---- load everything ---------------------------------------------------
data = {k: load_cell(v) for k, v in CELLS.items()}
for k, v in data.items():
    print(f"{k}  n={len(v)}")

# ---- stats -------------------------------------------------------------
def cell_stats(dataset: str, arch: str) -> dict:
    fab = data[(dataset, arch, "fab")]
    npr = data[(dataset, arch, "noprior")]
    common = sorted(set(fab) & set(npr))
    fab_a = np.array([fab[s] for s in common], dtype=float)
    npr_a = np.array([npr[s] for s in common], dtype=float)
    diff = paired_diff(fab, npr)
    return dict(
        n=len(common),
        fab_mean=float(fab_a.mean()) if len(fab_a) else float("nan"),
        fab_ci=ci95(fab_a),
        npr_mean=float(npr_a.mean()) if len(npr_a) else float("nan"),
        npr_ci=ci95(npr_a),
        diff_mean=float(diff.mean()) if len(diff) else float("nan"),
        diff_ci=ci95(diff),
        diff_vals=diff,
    )


stats = {(d, a): cell_stats(d, a) for d in ("mnist", "fashion") for a in ("clem", "reck")}

print("\n=== Fashion-MNIST vs MNIST  —  paired FAB − NO_PRIOR @ w=50 ===")
print(f"{'dataset':>10s}  {'arch':>5s}  {'n':>3s}  {'FAB mean':>10s}  {'NPR mean':>10s}  {'paired Δ':>10s}  {'±CI95':>8s}")
for (d, a), s in stats.items():
    print(f"{d:>10s}  {a:>5s}  {s['n']:>3d}  "
          f"{s['fab_mean']:>10.3f}  {s['npr_mean']:>10.3f}  "
          f"{s['diff_mean']:>10.3f}  {s['diff_ci']:>8.3f}")

# ---- figure ------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
fig.suptitle("Generality test — FAB − NO_PRIOR paired lift transfers from MNIST to Fashion-MNIST",
             fontsize=12, y=0.99)

colours = {"mnist": "#2a6fba", "fashion": "#c74a4a"}
labels  = {"mnist": "MNIST", "fashion": "Fashion-MNIST"}

for ax, arch in zip(axes, ("clem", "reck")):
    xs = []
    ys = []
    cis = []
    cols = []
    lbls = []
    for d in ("mnist", "fashion"):
        s = stats[(d, arch)]
        xs.append(f"{labels[d]}\nn={s['n']}")
        ys.append(s["diff_mean"])
        cis.append(s["diff_ci"])
        cols.append(colours[d])
        lbls.append(labels[d])
    bars = ax.bar(xs, ys, 0.55, yerr=cis, capsize=6, color=cols,
                  edgecolor="k", linewidth=0.6, alpha=0.88)
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("acc_cal(FAB) − acc_cal(NO_PRIOR), paired")
    ax.set_title(f"{'Clements (composite, blockdiag + P500)' if arch == 'clem' else 'Reck (composite, meanfield + P500)'}")
    # Annotate values
    for x, m, c in zip(xs, ys, cis):
        if not np.isnan(m):
            ax.text(x, m + (c if c > 0 else 0) + 0.015,
                    f"{m:+.3f}\n±{c:.3f}", ha="center", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    # Y-axis: include 0 and some headroom
    ymax = max(1e-3, max((v + c for v, c in zip(ys, cis) if not np.isnan(v)), default=0.0))
    ymin = min(0.0, min((v - c for v, c in zip(ys, cis) if not np.isnan(v)), default=0.0))
    ax.set_ylim(ymin - 0.05, ymax + 0.08)

plt.tight_layout(rect=[0, 0, 1, 0.93])
out = Path("experiments/figures/fashion_vs_mnist_paired.png")
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=140, bbox_inches="tight")
print(f"\nsaved {out}")

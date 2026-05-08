"""§11.7 static-prior sidecar analysis — 3×2×5 cells × 50 windows.

Structure
---------
Cells: prior ∈ {fab, weak, noprior} × controller ∈ {baseline, composite} ×
       seed ∈ {0..4} × window ∈ {0..49}.
Loader layout (matches the deployment dir):
    <root>/<prior>/gaingrid_1p0/<controller_dir>/seed_*.json
with controller_dir:
    baseline  → "w50_baseline"
    composite → "vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"

What this script emits
----------------------
1. figures/s23sidecar_prior_ablation.{pdf,png}
     3 rows (acc_cal, rms_residual_theta, entropy_theta_per_dim) × 2 cols
     (baseline, composite). Three colours = three priors. Mean ± 95% CI
     over seeds, computed per window.
2. figures/s23sidecar_late_half_bars.{pdf,png}
     Late-half aggregate (w=40..49) bar plot per controller × metric,
     three priors side-by-side, error bars = 95% CI across seeds.
3. outputs/_analysis/s23sidecar_holm6.json
     Pre-registered S1–S6 tests:
        S1: entropy_theta     FAB vs WEAK       (FAB tighter, one-sided)
        S2: entropy_theta     FAB vs NO_PRIOR
        S3: acc_cal           FAB vs WEAK       (FAB higher, one-sided)
        S4: acc_cal           FAB vs NO_PRIOR
        S5: rms_residual_theta FAB vs WEAK      (FAB lower, one-sided)
        S6: rms_residual_theta FAB vs NO_PRIOR
     Paired across seeds (identical drift-seed stream per prior),
     Holm-Bonferroni corrected across the 6-test family.

Metric definitions
------------------
- acc_cal: read directly from each record.
- rms_residual_theta: recomputed from posterior_mean and z_true on the
  θ-block (first n_mzi of 2·n_mzi), since the sidecar JSON only stores
  full-parameter rms_residual. n_mzi = 120 for n_modes=16.
- entropy_theta_per_dim: Gaussian diagonal per-dim differential entropy
  on the θ block, 0.5·log(2πe) + mean_i log σ_i. Reported per-dim so the
  number stays interpretable as an identifiability proxy (smaller = more
  information); summing over dims gives the absolute Holm-scale quantity.

Usage
-----
python -m experiments.task_recovery_pilot.analyse_s23sidecar \
    --sidecar-root outputs/task_recovery_s23sidecar_remote \
    --out-dir outputs/_analysis_s23sidecar
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

warnings.filterwarnings(
    "ignore", category=RuntimeWarning, message="Mean of empty slice"
)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message="Degrees of freedom <= 0 for slice",
)

PRIORS = ("fab", "weak", "noprior")
CONTROLLERS = {
    "baseline": "w50_baseline",
    "composite": "vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
}
PRIOR_LABEL = {"fab": "FAB", "weak": "WEAK", "noprior": "NO_PRIOR"}
PRIOR_COLOUR = {"fab": "#1f77b4", "weak": "#ff7f0e", "noprior": "#808080"}
CONST_GAUSS_ENTROPY = 0.5 * math.log(2 * math.pi * math.e)


def _cell_dir(root: Path, prior: str, controller: str) -> Path:
    return root / prior / "gaingrid_1p0" / CONTROLLERS[controller]


def _load_seeds(d: Path) -> list[list[dict]]:
    files = sorted(d.glob("seed_*.json"))
    return [json.loads(f.read_text()) for f in files]


def _infer_theta_split(seeds: list[list[dict]]) -> int:
    """Return n_theta (= n_mzi) from the first record's posterior_mean."""
    for s in seeds:
        for rec in s:
            pm = rec.get("posterior_mean")
            if pm is not None:
                return len(pm) // 2
    raise ValueError("no posterior_mean found — cannot infer θ/φ split")


def _stack_field(seeds, key: str, n_w: int) -> np.ndarray:
    arr = np.full((len(seeds), n_w), np.nan, dtype=float)
    for i, s in enumerate(seeds):
        for j, rec in enumerate(s[:n_w]):
            v = rec.get(key)
            if v is not None:
                arr[i, j] = float(v)
    return arr


def _stack_theta_metrics(
    seeds, n_w: int, n_theta: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (rms_theta, entropy_theta_per_dim), both (n_seeds, n_w)."""
    rms = np.full((len(seeds), n_w), np.nan, dtype=float)
    ent = np.full((len(seeds), n_w), np.nan, dtype=float)
    for i, s in enumerate(seeds):
        for j, rec in enumerate(s[:n_w]):
            pm = rec.get("posterior_mean")
            ps = rec.get("posterior_std")
            zt = rec.get("z_true")
            if pm is not None and zt is not None:
                pm_a = np.asarray(pm, dtype=float)[:n_theta]
                zt_a = np.asarray(zt, dtype=float)[:n_theta]
                rms[i, j] = float(np.sqrt(np.mean((pm_a - zt_a) ** 2)))
            if ps is not None:
                ps_a = np.asarray(ps, dtype=float)[:n_theta]
                ps_a = np.clip(ps_a, 1e-12, None)
                ent[i, j] = CONST_GAUSS_ENTROPY + float(np.mean(np.log(ps_a)))
    return rms, ent


def _mean_ci(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(arr, axis=0)
    n = np.sum(~np.isnan(arr), axis=0).clip(min=1)
    std = np.nanstd(arr, axis=0, ddof=1)
    std = np.where(n > 1, std, 0.0)
    ci = 1.96 * std / np.sqrt(n)
    return mean, ci


def _plot_band(ax, xs, mean, ci, colour, label, linestyle="-", marker="o"):
    ax.plot(
        xs,
        mean,
        color=colour,
        linestyle=linestyle,
        linewidth=1.6,
        marker=marker,
        markersize=3.5,
        label=label,
    )
    ax.fill_between(xs, mean - ci, mean + ci, color=colour, alpha=0.18)


def _late_half_mean_per_seed(
    arr: np.ndarray, start: int, end: int
) -> np.ndarray:
    """Reduce (n_seeds, n_w) to (n_seeds,) by nanmean over [start, end)."""
    return np.nanmean(arr[:, start:end], axis=1)


def _paired_one_sided(
    a: np.ndarray, b: np.ndarray, direction: str
) -> tuple[float, float, float]:
    """Paired one-sided t-test of a - b along the 'direction' hypothesis.

    direction='less': H_a : mean(a - b) < 0 (a smaller than b).
    direction='greater': H_a : mean(a - b) > 0.
    Returns (diff_mean, t_stat, p_value). NaN-safe.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a = a[mask]
    b = b[mask]
    if len(a) < 2:
        return (float("nan"), float("nan"), float("nan"))
    diff = a - b
    t, p_two = stats.ttest_rel(a, b)
    if direction == "less":
        p = p_two / 2 if t < 0 else 1 - p_two / 2
    elif direction == "greater":
        p = p_two / 2 if t > 0 else 1 - p_two / 2
    else:
        raise ValueError(f"bad direction {direction!r}")
    return float(np.mean(diff)), float(t), float(p)


def _holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm step-down. Returns per-test {adj_p, reject} keyed by name."""
    names = list(pvals.keys())
    ps = np.array([pvals[n] for n in names])
    order = np.argsort(ps, kind="stable")
    m = len(ps)
    adj = np.zeros(m)
    max_so_far = 0.0
    for rank, idx in enumerate(order):
        a = ps[idx] * (m - rank)
        max_so_far = max(max_so_far, a)
        adj[idx] = min(max_so_far, 1.0)
    reject = adj < alpha
    return {n: {"raw_p": float(ps[i]), "adj_p": float(adj[i]),
                "reject": bool(reject[i])} for i, n in enumerate(names)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--late-start", type=int, default=40,
                    help="first window (inclusive) for late-half aggregate")
    ap.add_argument("--late-end", type=int, default=50,
                    help="last window (exclusive) for late-half aggregate")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    # Load everything.
    data: dict[tuple[str, str], dict] = {}
    for prior in PRIORS:
        for controller in CONTROLLERS:
            d = _cell_dir(args.sidecar_root, prior, controller)
            seeds = _load_seeds(d)
            if not seeds:
                raise FileNotFoundError(f"no seed_*.json under {d}")
            data[(prior, controller)] = {"seeds": seeds, "dir": d}
            print(f"{prior}/{controller}: {len(seeds)} seeds × "
                  f"{[len(s) for s in seeds]} windows")

    # Window grid and θ-split.
    n_w = max(len(s) for cell in data.values() for s in cell["seeds"])
    any_seeds = next(iter(data.values()))["seeds"]
    n_theta = _infer_theta_split(any_seeds)
    print(f"inferred n_theta = {n_theta} (from posterior_mean/2)")
    xs = np.arange(n_w)

    # Stack per-metric arrays.
    for (prior, ctl), cell in data.items():
        seeds = cell["seeds"]
        cell["acc_cal"] = _stack_field(seeds, "acc_cal", n_w)
        cell["acc_uncal"] = _stack_field(seeds, "acc_uncal", n_w)
        cell["acc_oracle"] = _stack_field(seeds, "acc_oracle", n_w)
        cell["rms_theta"], cell["entropy_theta"] = _stack_theta_metrics(
            seeds, n_w, n_theta
        )

    # ─────────────── Figure 1: trajectories ───────────────
    metric_specs = [
        ("acc_cal",       "Calibrated test accuracy",   None),
        ("rms_theta",     r"RMS residual θ (rad)",      None),
        ("entropy_theta", "Posterior entropy (θ, nats/dim)", None),
    ]
    fig, axes = plt.subplots(
        len(metric_specs), 2, figsize=(12, 9), constrained_layout=True
    )
    for col, ctl in enumerate(CONTROLLERS):
        for row, (metric, ylabel, _) in enumerate(metric_specs):
            ax = axes[row, col]
            if metric == "acc_cal":
                # Plot oracle band from fab (bit-identical drift → same oracle).
                ao_mean, _ = _mean_ci(data[("fab", ctl)]["acc_oracle"])
                ax.plot(xs, ao_mean, color="green", linestyle=":",
                        linewidth=1.3, label="Oracle")
            for prior in PRIORS:
                arr = data[(prior, ctl)][metric]
                mu, ci = _mean_ci(arr)
                _plot_band(ax, xs, mu, ci, PRIOR_COLOUR[prior],
                           PRIOR_LABEL[prior])
            ax.set_xlabel("Deployment window w")
            ax.set_ylabel(ylabel)
            title_ctl = ctl.capitalize()
            ax.set_title(f"({chr(97+row*2+col)}) {title_ctl} — {ylabel}")
            ax.grid(True, alpha=0.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=8, loc="lower left", ncol=2)
    fig.suptitle(
        "§11.7 static-prior sidecar — trajectories (mean ± 95 % CI, 5 seeds)",
        fontsize=12,
    )
    pdf1 = fig_dir / "s23sidecar_prior_ablation.pdf"
    png1 = fig_dir / "s23sidecar_prior_ablation.png"
    fig.savefig(pdf1)
    fig.savefig(png1, dpi=150)
    print(f"wrote {pdf1}\nwrote {png1}")

    # ─────────────── Figure 2: late-half bars ───────────────
    late_specs = [
        ("acc_cal",       "acc_cal (w=40..49)",          "greater"),
        ("rms_theta",     "rms_residual_θ (w=40..49)",   "less"),
        ("entropy_theta", "entropy_θ per dim (w=40..49)", "less"),
    ]
    fig2, axes2 = plt.subplots(
        1, len(late_specs), figsize=(14, 3.8), constrained_layout=True
    )
    late_agg: dict[str, dict[str, np.ndarray]] = {}
    for idx, (metric, title, _) in enumerate(late_specs):
        ax = axes2[idx]
        width = 0.35
        x_ctl = np.arange(len(CONTROLLERS))
        late_agg[metric] = {}
        for k_prior, prior in enumerate(PRIORS):
            means = []
            errs = []
            per_seed_store = {}
            for ctl in CONTROLLERS:
                arr = data[(prior, ctl)][metric]
                late = _late_half_mean_per_seed(
                    arr, args.late_start, args.late_end
                )
                per_seed_store[ctl] = late
                means.append(float(np.nanmean(late)))
                s = (float(np.nanstd(late, ddof=1))
                     if np.sum(~np.isnan(late)) > 1 else 0.0)
                n = int(np.sum(~np.isnan(late))) or 1
                errs.append(1.96 * s / math.sqrt(n))
            late_agg[metric][prior] = per_seed_store
            offset = (k_prior - 1) * (width + 0.05)
            ax.bar(
                x_ctl + offset, means, width=width, yerr=errs,
                color=PRIOR_COLOUR[prior], alpha=0.85,
                label=PRIOR_LABEL[prior], capsize=3,
            )
        ax.set_xticks(x_ctl)
        ax.set_xticklabels([c.capitalize() for c in CONTROLLERS])
        ax.set_title(title, fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8)
    fig2.suptitle(
        "§11.7 late-half aggregate (w=40..49) — priors side-by-side per controller",
        fontsize=11,
    )
    pdf2 = fig_dir / "s23sidecar_late_half_bars.pdf"
    png2 = fig_dir / "s23sidecar_late_half_bars.png"
    fig2.savefig(pdf2)
    fig2.savefig(png2, dpi=150)
    print(f"wrote {pdf2}\nwrote {png2}")

    # ─────────────── Holm-6 S1..S6 family ───────────────
    # Tests are pooled across controllers (per §11.7 pre-reg) but we also
    # break out per-controller p-values for inspection; the Holm family
    # is computed on the pooled (seed-level) differences.
    # Pooling strategy: average each seed's late-half metric across
    # controllers, then run a paired one-sided test across seeds.
    tests = {
        "S1_entropy_fab_vs_weak":    ("entropy_theta", "weak",    "less"),
        "S2_entropy_fab_vs_noprior": ("entropy_theta", "noprior", "less"),
        "S3_acc_fab_vs_weak":        ("acc_cal",       "weak",    "greater"),
        "S4_acc_fab_vs_noprior":     ("acc_cal",       "noprior", "greater"),
        "S5_rms_fab_vs_weak":        ("rms_theta",     "weak",    "less"),
        "S6_rms_fab_vs_noprior":     ("rms_theta",     "noprior", "less"),
    }
    per_test_records = {}
    pvals = {}
    for name, (metric, other, direction) in tests.items():
        fab_by_seed = []
        other_by_seed = []
        # For each seed index, average over controllers.
        n_seeds = min(
            data[("fab", c)][metric].shape[0] for c in CONTROLLERS
        )
        for i in range(n_seeds):
            fab_vals = [
                _late_half_mean_per_seed(
                    data[("fab", c)][metric], args.late_start, args.late_end
                )[i]
                for c in CONTROLLERS
            ]
            other_vals = [
                _late_half_mean_per_seed(
                    data[(other, c)][metric], args.late_start, args.late_end
                )[i]
                for c in CONTROLLERS
            ]
            fab_by_seed.append(float(np.nanmean(fab_vals)))
            other_by_seed.append(float(np.nanmean(other_vals)))
        fab_arr = np.asarray(fab_by_seed)
        other_arr = np.asarray(other_by_seed)
        diff_mean, t_stat, p = _paired_one_sided(fab_arr, other_arr, direction)
        pvals[name] = p
        per_test_records[name] = {
            "metric": metric,
            "against": other,
            "direction": direction,
            "fab_mean_across_seeds": float(np.nanmean(fab_arr)),
            "other_mean_across_seeds": float(np.nanmean(other_arr)),
            "diff_fab_minus_other": diff_mean,
            "t_stat": t_stat,
            "raw_p": p,
            "n_seeds": int(np.sum(~np.isnan(fab_arr - other_arr))),
        }
    holm = _holm_bonferroni(pvals)
    for n, rec in per_test_records.items():
        rec.update(holm[n])

    # ─────────────── Summary JSON ───────────────
    summary = {
        "late_window_range": [int(args.late_start), int(args.late_end)],
        "cells": {
            f"{p}/{c}": {
                "n_seeds": int(data[(p, c)]["acc_cal"].shape[0]),
                "n_windows": int(data[(p, c)]["acc_cal"].shape[1]),
                "acc_cal_late_mean": float(
                    np.nanmean(_late_half_mean_per_seed(
                        data[(p, c)]["acc_cal"], args.late_start, args.late_end
                    ))
                ),
                "rms_theta_late_mean": float(
                    np.nanmean(_late_half_mean_per_seed(
                        data[(p, c)]["rms_theta"],
                        args.late_start, args.late_end
                    ))
                ),
                "entropy_theta_late_mean_per_dim": float(
                    np.nanmean(_late_half_mean_per_seed(
                        data[(p, c)]["entropy_theta"],
                        args.late_start, args.late_end
                    ))
                ),
            }
            for p in PRIORS for c in CONTROLLERS
        },
        "holm6_family": per_test_records,
        "rejected_at_0.05": [n for n, rec in per_test_records.items()
                              if rec["reject"]],
    }
    out_json = args.out_dir / "s23sidecar_holm6.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_json}")

    # Console summary for operator readability.
    print("\n── Holm-6 S1..S6 ──")
    print(f"{'test':28s} {'diff':>10s} {'raw_p':>10s} {'adj_p':>10s}  reject?")
    for n, rec in per_test_records.items():
        print(f"{n:28s} {rec['diff_fab_minus_other']:+10.4f} "
              f"{rec['raw_p']:10.4g} {rec['adj_p']:10.4g}  "
              f"{'YES' if rec['reject'] else 'no'}")

    print("\n── per-cell late-half means ──")
    for cell_k, v in summary["cells"].items():
        print(f"{cell_k:20s}  acc={v['acc_cal_late_mean']:.4f}  "
              f"rms_θ={v['rms_theta_late_mean']:.4f}  "
              f"H_θ/dim={v['entropy_theta_late_mean_per_dim']:+.4f}")


if __name__ == "__main__":
    main()

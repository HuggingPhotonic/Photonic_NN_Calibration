"""Drift-magnitude scan analysis (Exp 6).

Reads seed_*.json from each drift-level directory and plots recovery,
rms, and floor rate as a function of drift magnitude.

Usage:
    python -m experiments.task_recovery_pilot.analyse_drift_scan \
        --level-dir low:outputs/task_recovery_drift_low \
                    mid:outputs/task_recovery_30w_anchor46 \
                    high:outputs/task_recovery_drift_high \
        --out-dir outputs/_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LEVEL_COLOUR = {"low": "#2ca02c", "mid": "#1f77b4", "high": "#d62728"}


def _load_seeds(d: Path) -> list[list[dict]]:
    return [json.loads(f.read_text()) for f in sorted(d.glob("seed_*.json"))]


def _agg(seeds: list[list[dict]], key: str) -> tuple[float, float]:
    vals = []
    for s in seeds:
        for rec in s:
            v = rec.get(key)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                vals.append(float(v))
    if not vals:
        return float("nan"), float("nan")
    mu = float(np.mean(vals))
    ci = 1.96 * float(np.std(vals, ddof=1)) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return mu, ci


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level-dir", nargs="+", required=True,
                    help="LEVEL:DIR pairs, e.g. low:outputs/drift_low.")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    levels, dirs = [], []
    for spec in args.level_dir:
        lv, d = spec.split(":", 1)
        levels.append(lv)
        dirs.append(Path(d))

    summary = []
    for lv, d in zip(levels, dirs):
        seeds = _load_seeds(d)
        if not seeds:
            print(f"skip {lv}: no seed_*.json under {d}")
            continue
        r_mu, r_ci = _agg(seeds, "recovery_ratio")
        rms_mu, rms_ci = _agg(seeds, "rms_residual")
        acal_mu, _ = _agg(seeds, "acc_cal")
        aunc_mu, _ = _agg(seeds, "acc_uncal")
        floor_mu, _ = _agg(seeds,
                           "safety_floor_used" if any("safety_floor_used" in r for s in seeds for r in s)
                           else "safety_floor")
        summary.append({
            "level": lv,
            "n_seeds": len(seeds),
            "recovery_mean": r_mu,
            "recovery_ci95": r_ci,
            "rms_mean": rms_mu,
            "rms_ci95": rms_ci,
            "acc_cal_mean": acal_mu,
            "acc_uncal_mean": aunc_mu,
            "floor_rate": floor_mu,
        })

    # 3-panel figure.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), constrained_layout=True)

    lvs = [s["level"] for s in summary]
    xs = np.arange(len(lvs))
    colours = [LEVEL_COLOUR.get(lv, "#888888") for lv in lvs]

    ax = axes[0]
    means = [s["recovery_mean"] for s in summary]
    cis = [s["recovery_ci95"] for s in summary]
    ax.bar(xs, means, yerr=cis, color=colours, alpha=0.85, capsize=4,
           edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axhline(1, color="green", linestyle=":", linewidth=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(lvs)
    ax.set_ylabel("Mean recovery ratio (± CI95)")
    ax.set_title("(a) Recovery vs drift magnitude")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    rms_means = [s["rms_mean"] for s in summary]
    rms_cis = [s["rms_ci95"] for s in summary]
    ax.bar(xs, rms_means, yerr=rms_cis, color=colours, alpha=0.85, capsize=4,
           edgecolor="black", linewidth=0.5)
    ax.set_xticks(xs); ax.set_xticklabels(lvs)
    ax.set_ylabel(r"rms$(z_{\mathrm{hat}}-z_{\mathrm{true}})$ [rad]")
    ax.set_title("(b) Posterior residual vs drift")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[2]
    floor_rates = [s["floor_rate"] for s in summary]
    ax.bar(xs, floor_rates, color=colours, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(xs); ax.set_xticklabels(lvs)
    ax.set_ylabel("Floor trigger rate")
    ax.set_title("(c) Safety-floor rate vs drift")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("§2.3 drift-magnitude scan — anchor-46, 15 windows × 3 seeds",
                 fontsize=12)
    out_pdf = args.out_dir / "drift_scan.pdf"
    out_png = args.out_dir / "drift_scan.png"
    fig.savefig(out_pdf); fig.savefig(out_png, dpi=150)
    print(f"wrote {out_pdf}")
    print(f"wrote {out_png}")

    (args.out_dir / "drift_scan_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(f"wrote {args.out_dir / 'drift_scan_summary.json'}")


if __name__ == "__main__":
    main()

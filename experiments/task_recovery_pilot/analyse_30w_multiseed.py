"""30-window × 5-seed main-figure analysis.

Aggregates seed_{0..4}.json across two banks (anchor-46 vs identity-16), then
produces a 2 × 2 figure:
  (a) Mean acc trajectory with oracle/uncal/cal bands, ±95 % CI across seeds.
  (b) Mean recovery ratio per window ± CI, both banks.
  (c) Mean rms residual trajectory ± CI.
  (d) Per-window floor-rate (fraction of seeds where safety_floor fired).

Usage:
    python -m experiments.task_recovery_pilot.analyse_30w_multiseed \
        --anchor-dir outputs/task_recovery_30w_anchor46 \
        --identity-dir outputs/task_recovery_30w_identity \
        --out-dir outputs/_analysis
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Late windows may have 0-1 non-NaN seeds (partial-cap); numpy emits
# "Mean of empty slice" / "Degrees of freedom <= 0". These are expected.
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message="Degrees of freedom <= 0 for slice")


def _load_seeds(d: Path) -> list[list[dict]]:
    files = sorted(d.glob("seed_*.json"))
    return [json.loads(f.read_text()) for f in files]


def _stack_field(seeds: list[list[dict]], key: str, n_w: int | None = None) -> np.ndarray:
    """Return (n_seeds, n_windows) float array, NaN where missing/capped."""
    if n_w is None:
        n_w = max(len(s) for s in seeds)
    arr = np.full((len(seeds), n_w), np.nan, dtype=float)
    for i, s in enumerate(seeds):
        for j, rec in enumerate(s[:n_w]):
            v = rec.get(key)
            if v is not None:
                arr[i, j] = float(v)
    return arr


def _stack_bool(seeds: list[list[dict]], key: str, n_w: int | None = None) -> np.ndarray:
    if n_w is None:
        n_w = max(len(s) for s in seeds)
    # NaN for capped windows so floor-rate is a true mean over seeds present.
    arr = np.full((len(seeds), n_w), np.nan, dtype=float)
    for i, s in enumerate(seeds):
        for j, rec in enumerate(s[:n_w]):
            arr[i, j] = 1.0 if rec.get(key, False) else 0.0
    return arr


def _mean_ci(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, half-width-95%CI) along axis 0, ignoring NaN."""
    mean = np.nanmean(arr, axis=0)
    n = np.sum(~np.isnan(arr), axis=0).clip(min=1)
    std = np.nanstd(arr, axis=0, ddof=1)
    std = np.where(n > 1, std, 0.0)
    ci = 1.96 * std / np.sqrt(n)
    return mean, ci


def _plot_band(ax, xs, mean, ci, colour, label, marker="o", linestyle="-"):
    ax.plot(xs, mean, marker=marker, linestyle=linestyle, linewidth=1.8,
            color=colour, label=label, markersize=4)
    ax.fill_between(xs, mean - ci, mean + ci, color=colour, alpha=0.18)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-dir", type=Path, required=True)
    ap.add_argument("--identity-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--anchor-label", type=str, default="Anchor-46")
    ap.add_argument("--identity-label", type=str, default="Identity-16")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    seeds_a = _load_seeds(args.anchor_dir)
    seeds_i = _load_seeds(args.identity_dir)
    if not seeds_a or not seeds_i:
        raise FileNotFoundError(
            f"no seed_*.json under {args.anchor_dir} or {args.identity_dir}")
    print(f"anchor seeds: {len(seeds_a)} | identity seeds: {len(seeds_i)}")

    # Cover the full trajectory: use the longest seed. _stack_field pads
    # capped seeds with NaN and _mean_ci aggregates across the non-NaN cells.
    # Computing the CI for a window requires >= 2 non-NaN seeds; where that
    # drops to 1, the band narrows to the single-seed point.
    n_w = max(max(len(s) for s in seeds_a), max(len(s) for s in seeds_i))
    xs = np.arange(n_w)
    a_n_per_w = np.array([sum(len(s) > w for s in seeds_a) for w in xs])
    i_n_per_w = np.array([sum(len(s) > w for s in seeds_i) for w in xs])
    print(f"anchor seeds-per-window: {a_n_per_w.tolist()}")
    print(f"identity seeds-per-window: {i_n_per_w.tolist()}")

    metrics = {}
    for tag, seeds in [("anchor", seeds_a), ("identity", seeds_i)]:
        for key in ["acc_oracle", "acc_uncal", "acc_cal",
                    "recovery_ratio", "rms_residual"]:
            arr = _stack_field(seeds, key, n_w=n_w)
            metrics[f"{tag}_{key}"] = _mean_ci(arr)
        metrics[f"{tag}_floor"] = np.nanmean(
            _stack_bool(seeds, "safety_floor_used", n_w=n_w), axis=0)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), constrained_layout=True)

    # (a) Accuracy bands
    ax = axes[0, 0]
    ao_mean, _ = metrics["anchor_acc_oracle"]
    ax.plot(xs, ao_mean, color="green", linestyle=":", linewidth=1.5,
            label="Ideal hardware")
    for tag, label, colour in [("anchor", args.anchor_label, "#1f77b4"),
                               ("identity", args.identity_label, "#d62728")]:
        mu, ci = metrics[f"{tag}_acc_uncal"]
        _plot_band(ax, xs, mu, ci, colour, f"Uncal ({label})",
                   marker="o", linestyle=":")
        mu, ci = metrics[f"{tag}_acc_cal"]
        _plot_band(ax, xs, mu, ci, colour, f"Cal ({label})",
                   marker="s", linestyle="-")
    ax.set_xlabel("Deployment window")
    ax.set_ylabel("Test accuracy")
    ax.set_title("(a) Accuracy trajectory — mean ± 95 % CI over seeds")
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    ax.grid(True, alpha=0.3)

    # (b) Recovery ratio bands
    ax = axes[0, 1]
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axhline(1, color="green", linestyle=":", linewidth=0.8,
               label="Oracle ceiling")
    for tag, label, colour in [("anchor", args.anchor_label, "#1f77b4"),
                               ("identity", args.identity_label, "#d62728")]:
        mu, ci = metrics[f"{tag}_recovery_ratio"]
        _plot_band(ax, xs, mu, ci, colour, label, marker="^")
    ax.set_xlabel("Deployment window")
    ax.set_ylabel("Recovery ratio  (± 95 % CI)")
    ax.set_title("(b) Per-window recovery ratio")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (c) rms residual bands
    ax = axes[1, 0]
    for tag, label, colour in [("anchor", args.anchor_label, "#1f77b4"),
                               ("identity", args.identity_label, "#d62728")]:
        mu, ci = metrics[f"{tag}_rms_residual"]
        _plot_band(ax, xs, mu, ci, colour, label, marker="o")
    ax.set_xlabel("Deployment window")
    ax.set_ylabel(r"rms$(z_{\mathrm{hat}}-z_{\mathrm{true}})$  [rad]")
    ax.set_title("(c) Posterior residual in parameter space")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (d) Floor rate per window
    ax = axes[1, 1]
    ax.bar(xs - 0.2, metrics["anchor_floor"], width=0.4, color="#1f77b4",
           alpha=0.85, label=args.anchor_label)
    ax.bar(xs + 0.2, metrics["identity_floor"], width=0.4, color="#d62728",
           alpha=0.85, label=args.identity_label)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Deployment window")
    ax.set_ylabel("Floor trigger rate across seeds")
    ax.set_title("(d) Safety-floor trigger frequency")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("§2.3 main result — anchor-46 vs identity, 30 windows × 5 seeds", fontsize=12)
    out_pdf = args.out_dir / "main_30w_5seed.pdf"
    out_png = args.out_dir / "main_30w_5seed.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=150)
    print(f"wrote {out_pdf}")
    print(f"wrote {out_png}")

    # Summary numbers as JSON
    summary = {}
    for tag in ["anchor", "identity"]:
        mu, ci = metrics[f"{tag}_recovery_ratio"]
        summary[f"{tag}_mean_recovery_all_windows"] = float(np.nanmean(mu))
        summary[f"{tag}_median_recovery_all_windows"] = float(np.nanmedian(mu))
        summary[f"{tag}_floor_rate_overall"] = float(np.nanmean(metrics[f"{tag}_floor"]))
        mu_cal, _ = metrics[f"{tag}_acc_cal"]
        mu_unc, _ = metrics[f"{tag}_acc_uncal"]
        summary[f"{tag}_cal_minus_uncal_mean_acc"] = float(np.nanmean(mu_cal - mu_unc))
    (args.out_dir / "main_30w_5seed_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(f"wrote {args.out_dir / 'main_30w_5seed_summary.json'}")
    for k, v in summary.items():
        print(f"  {k} = {v:.4f}")


if __name__ == "__main__":
    main()

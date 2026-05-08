"""Produce accuracy_vs_window.pdf from seed_*.json records.

Reproduces the legacy three-curve template:
    - Ideal hardware (green)   = acc_oracle
    - No correction (red)      = acc_uncal
    - Online calibration (blue) = acc_cal

Each curve is the mean over seeds with a ±1σ band across seeds. For the
single-seed smoke, the band collapses to a line; the plot still validates
the curve shape and ordering.

Usage:
    python -m experiments.task_recovery_pilot.plot \
        --output-dir outputs/task_recovery_pilot_smoke
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np


def load_seeds(output_dir: Path) -> list[list[dict]]:
    seed_files = sorted(output_dir.glob("seed_*.json"))
    if not seed_files:
        raise FileNotFoundError(f"no seed_*.json in {output_dir}")
    return [json.loads(p.read_text()) for p in seed_files]


def stack_accuracies(seeds: list[list[dict]], key: str) -> np.ndarray:
    """Return (n_seeds, n_windows) matrix of per-window `key` values."""
    mats = []
    for records in seeds:
        mats.append([r[key] for r in records])
    arr = np.asarray(mats, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"unexpected shape {arr.shape} for key={key}")
    return arr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--title",
        type=str,
        default="Clements × MNIST — §2.3 task-recovery smoke",
    )
    parser.add_argument(
        "--ylim",
        type=float,
        nargs=2,
        default=None,
        help="Optional y-axis limits (e.g. --ylim 0.0 1.0).",
    )
    args = parser.parse_args()

    seeds = load_seeds(args.output_dir)
    n_seeds = len(seeds)
    n_windows = len(seeds[0])
    w = np.arange(n_windows)

    acc_oracle = stack_accuracies(seeds, "acc_oracle")
    acc_uncal = stack_accuracies(seeds, "acc_uncal")
    acc_cal = stack_accuracies(seeds, "acc_cal")

    def stats(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return m.mean(axis=0), m.std(axis=0, ddof=0) if n_seeds > 1 else np.zeros(n_windows)

    m_oracle, s_oracle = stats(acc_oracle)
    m_uncal, s_uncal = stats(acc_uncal)
    m_cal, s_cal = stats(acc_cal)

    fig, ax = plt.subplots(figsize=(6.0, 3.8), constrained_layout=True)

    def plot_curve(ax, w, mean, std, color, label, linestyle="-"):
        ax.plot(w, mean, color=color, linestyle=linestyle, linewidth=2, label=label, marker="o")
        if n_seeds > 1:
            ax.fill_between(w, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)

    plot_curve(ax, w, m_uncal, s_uncal, "tab:red", "No correction (uncal)")
    plot_curve(ax, w, m_cal, s_cal, "tab:blue", "Online calibration (cal)")
    plot_curve(ax, w, m_oracle, s_oracle, "tab:green", "Ideal hardware (oracle)", linestyle="--")

    ax.set_xlabel("Deployment window")
    ax.set_ylabel("Test accuracy")
    ax.set_title(f"{args.title}  (n_seeds={n_seeds})")
    ax.grid(True, alpha=0.3)
    if args.ylim is not None:
        ax.set_ylim(args.ylim)
    ax.legend(loc="lower left", framealpha=0.85, fontsize=9)

    out_pdf = args.output_dir / "accuracy_vs_window.pdf"
    fig.savefig(out_pdf)
    out_png = args.output_dir / "accuracy_vs_window.png"
    fig.savefig(out_png, dpi=150)
    print(f"wrote {out_pdf}")
    print(f"wrote {out_png}")

    # Also print a concise numeric summary to stdout — useful when the plot
    # is hard to read over SSH. Recovery ratio is undefined when drift
    # hasn't actually degraded accuracy (oracle ≈ uncal); we guard the
    # denominator and print "n/a" instead of a spurious outlier.
    print(f"\nwindow  oracle   uncal    cal     recovery")
    for i in range(n_windows):
        gap = m_oracle[i] - m_uncal[i]
        if gap < 0.02:
            rec_str = "   n/a"
        else:
            rec = (m_cal[i] - m_uncal[i]) / gap
            rec_str = f"{rec:+.3f}"
        print(
            f"{i:6d}  {m_oracle[i]:.3f}   {m_uncal[i]:.3f}  {m_cal[i]:.3f}   {rec_str}"
        )


if __name__ == "__main__":
    main()

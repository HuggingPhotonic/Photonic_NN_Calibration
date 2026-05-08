#!/usr/bin/env python3
"""Fashion-MNIST §2.3 reconstruction ablation — per-window PSNR curves.

Reconstruction analogue of `fashion_window_curves.py`. Two panels (Clements
/ Reck). Each panel plots w=0..49 with:
  - FAB      psnr_cal : mean ± 95% CI (paired across 12 seeds)
  - NO_PRIOR psnr_cal : mean ± 95% CI
  - psnr_uncal        : mean ± 95% CI (prior-independent, drifts)
  - oracle            : constant horizontal line (ideal ceiling, ~14.2 dB
                         for DCT-16-bottlenecked Fashion decoder)

Inputs (produced by scripts/nandi/fashion_recon_ablation_post.sh):
  outputs/task_recovery_s23sidecar_fashion_recon_remote/{fab,noprior}/
    gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50/seed_*.json
  outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/{fab,noprior}/
    gaingrid_1p0/adapt_probes_P500_sel-greedy/w50/seed_*.json

Outputs:
  experiments/figures/fashion_recon_window_curves.png  (PSNR, primary)
  experiments/figures/fashion_recon_window_curves_rmse.png
  experiments/figures/fashion_recon_window_curves_ssim.png
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

CELLS = {
    ("clem", "fab"):
        "outputs/task_recovery_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ("clem", "noprior"):
        "outputs/task_recovery_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ("reck", "fab"):
        "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    ("reck", "noprior"):
        "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
}

N_WINDOWS = 50


def load_trajs(path: str, metric: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (cal[S,W], uncal[S,W], oracle) for metric ∈ {psnr, rmse, ssim}."""
    p = Path(path)
    cal = []
    unc = []
    oracle = float("nan")
    k_cal = f"{metric}_cal"
    k_unc = f"{metric}_uncal"
    k_ora = f"{metric}_oracle"
    for f in sorted(p.glob("seed_*.json")):
        try:
            d = json.loads(f.read_text())
            if not isinstance(d, list) or len(d) < N_WINDOWS:
                continue
            if k_cal not in d[0] or k_unc not in d[0]:
                continue
            cal.append([float(r[k_cal]) for r in d[:N_WINDOWS]])
            unc.append([float(r[k_unc]) for r in d[:N_WINDOWS]])
            oracle = float(d[0][k_ora])
        except Exception as e:
            print(f"skip {f.name}: {e}", file=sys.stderr)
    return np.asarray(cal), np.asarray(unc), oracle


def mean_ci(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if a.size == 0:
        return np.full(N_WINDOWS, np.nan), np.zeros(N_WINDOWS)
    m = a.mean(axis=0)
    s = a.std(axis=0, ddof=1) if a.shape[0] > 1 else np.zeros(a.shape[1])
    ci = 1.96 * s / np.sqrt(max(a.shape[0], 1))
    return m, ci


# Unit-label + direction helpers.
LABELS = {
    "psnr": ("PSNR (dB)", "higher better", "+"),
    "rmse": ("RMSE (pixel)", "lower better", "-"),
    "ssim": ("SSIM", "higher better", "+"),
}


def render_metric(metric: str, out_png: Path, title_suffix: str = "") -> None:
    data = {k: load_trajs(v, metric) for k, v in CELLS.items()}
    for k, (cal, unc, oracle) in data.items():
        print(f"[{metric}] {k}  n_seeds={cal.shape[0]}  oracle={oracle:.3f}")

    ylabel, direction, sign = LABELS[metric]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    fig.suptitle(
        f"Fashion-MNIST §2.3 reconstruction ablation — {ylabel}  ({direction}){title_suffix}",
        fontsize=12, y=0.99,
    )

    COL_FAB = "#2a6fba"
    COL_NPR = "#c74a4a"
    COL_UNC = "#888888"

    titles = {
        "clem": "Clements (composite: blockdiag VI + P500 greedy probes)",
        "reck": "Reck (composite: meanfield VI + P500 greedy probes)",
    }

    x = np.arange(N_WINDOWS)

    for ax, arch in zip(axes, ("clem", "reck")):
        cal_fab, unc_fab, oracle_fab = data[(arch, "fab")]
        cal_npr, unc_npr, oracle_npr = data[(arch, "noprior")]

        m_fab, ci_fab = mean_ci(cal_fab)
        m_npr, ci_npr = mean_ci(cal_npr)
        unc_all = (
            np.vstack([unc_fab, unc_npr])
            if unc_fab.size and unc_npr.size else unc_fab
        )
        m_unc, ci_unc = mean_ci(unc_all)

        if not np.isnan(oracle_fab):
            ax.axhline(oracle_fab, color="k", ls="--", lw=1,
                       label=f"oracle = {oracle_fab:.3f}")

        ax.plot(x, m_fab, color=COL_FAB, lw=2.0,
                label=f"FAB  (n={cal_fab.shape[0]})")
        ax.fill_between(x, m_fab - ci_fab, m_fab + ci_fab,
                        color=COL_FAB, alpha=0.18, linewidth=0)

        ax.plot(x, m_npr, color=COL_NPR, lw=2.0,
                label=f"NO_PRIOR  (n={cal_npr.shape[0]})")
        ax.fill_between(x, m_npr - ci_npr, m_npr + ci_npr,
                        color=COL_NPR, alpha=0.18, linewidth=0)

        ax.plot(x, m_unc, color=COL_UNC, lw=1.6, ls=":",
                label=f"uncal  (n={unc_all.shape[0]})")
        ax.fill_between(x, m_unc - ci_unc, m_unc + ci_unc,
                        color=COL_UNC, alpha=0.12, linewidth=0)

        ax.set_xlabel("window index  w")
        if arch == "clem":
            ax.set_ylabel(ylabel)
        ax.set_title(titles[arch], fontsize=10)
        ax.set_xlim(0, N_WINDOWS - 1)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=9, framealpha=0.9)

        # Final-window paired Δ block.
        final_fab = m_fab[-1]
        final_npr = m_npr[-1]
        final_unc = m_unc[-1]
        nmin = min(cal_fab.shape[0], cal_npr.shape[0]) if (
            cal_fab.size and cal_npr.size) else 0
        paired_delta = (
            (cal_fab[:nmin, -1] - cal_npr[:nmin, -1]).mean()
            if nmin > 0 else float("nan")
        )
        txt = (f"w=49:\n"
               f"  FAB      = {final_fab:.3f}\n"
               f"  NO_PRIOR = {final_npr:.3f}\n"
               f"  uncal    = {final_unc:.3f}\n"
               f"  Δ (FAB−NPR paired) = {paired_delta:+.3f}")
        ax.text(0.98, 0.45, txt, transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="0.7", alpha=0.92))

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"saved {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    base = Path("experiments/figures")
    # Primary figure = PSNR (dB), the paper's headline recon metric.
    render_metric("psnr", base / "fashion_recon_window_curves.png")
    render_metric("rmse", base / "fashion_recon_window_curves_rmse.png")
    render_metric("ssim", base / "fashion_recon_window_curves_ssim.png")

"""Per-window trajectory plots for deployment-calibration experiments.

Three figures, each a port of the legacy
`online_calibration/online_bayes_clements_classification_mnist_v10.py`
(lines 1196-1280):

    plot_accuracy_trajectory     — uncal / cal / oracle 3-line plot with
                                   binomial ±1σ bands; used everywhere
                                   accuracy is the scalar task score.
    plot_nll_trajectory          — same shape for NLL / cross-entropy,
                                   no shaded band (variance is
                                   architecture-dependent).
    plot_gap_and_recovery        — 2-panel: oracle-gap closure and
                                   per-window recovery ratio R(m).

Design choices (deliberately different from the legacy monolith):
  * Inputs are plain numpy / torch 1-D arrays, not the legacy dict
    structure. Callers assemble per-window metrics however they like.
  * Axes / figure objects are returned so experiment code can compose
    these panels into a larger grid before saving.
  * Saving is opt-in via `save_path` (the legacy code dumped 3 formats
    per call, which turned into disk noise).
  * Binomial-band computation is pulled from `src/tasks/utils/metrics.py`
    (`binomial_accuracy_band`) — no local copy. Recovery ratio is
    computed inline, matching the legacy formula to remain comparable
    with the PREREG §5 primary metric.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ..tasks.utils.metrics import binomial_accuracy_band, recovery_ratio


_PALETTE = {
    "uncal": "#3B4C63",
    "cal": "#1B9E77",
    "oracle": "#B03A2E",
    "fill_uncal": "#6E829A",
    "fill_cal": "#56B99A",
    "recovery": "#1B9E77",
    "grid": "#B7BDC6",
}


def _as_tensor(x: Sequence[float] | torch.Tensor | np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32).detach()


def _setup_axes(ax) -> None:
    ax.grid(alpha=0.16, color=_PALETTE["grid"], linewidth=0.75)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _legend_below(ax, ncol: int = 3) -> None:
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#D4D7DB",
        framealpha=0.96,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=ncol,
    )


def plot_accuracy_trajectory(
    windows: Sequence[int] | torch.Tensor,
    acc_uncal: Sequence[float] | torch.Tensor,
    acc_cal: Sequence[float] | torch.Tensor,
    acc_oracle: Sequence[float] | torch.Tensor,
    *,
    eval_count: Sequence[int] | torch.Tensor | int,
    title: str = "Accuracy During Deployment",
    save_path: str | Path | None = None,
):
    """Uncal / cal / oracle accuracy vs window, with binomial ±1σ bands.

    `eval_count` can be a per-window count or a single int broadcast to
    every window. The shaded band widths are the standard binomial-
    proportion std √(p(1−p)/n) clipped to [0, 1].
    """
    import matplotlib.pyplot as plt

    w = _as_tensor(windows).cpu().numpy()
    au = _as_tensor(acc_uncal)
    ac = _as_tensor(acc_cal)
    ao = _as_tensor(acc_oracle)

    if isinstance(eval_count, int):
        ec = torch.full_like(au, float(eval_count))
    else:
        ec = _as_tensor(eval_count)

    lo_u, hi_u = binomial_accuracy_band(au, ec)
    lo_c, hi_c = binomial_accuracy_band(ac, ec)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.fill_between(w, lo_u.cpu().numpy(), hi_u.cpu().numpy(),
                    color=_PALETTE["fill_uncal"], alpha=0.28,
                    label="No correction ±1σ")
    ax.fill_between(w, lo_c.cpu().numpy(), hi_c.cpu().numpy(),
                    color=_PALETTE["fill_cal"], alpha=0.28,
                    label="Online calibration ±1σ")
    ax.plot(w, au.cpu().numpy(), marker="o", markersize=4.2, markeredgewidth=0.0,
            linewidth=1.8, color=_PALETTE["uncal"], label="No correction")
    ax.plot(w, ac.cpu().numpy(), marker="s", markersize=4.1, markeredgewidth=0.0,
            linewidth=1.9, color=_PALETTE["cal"], label="Online calibration")
    ax.plot(w, ao.cpu().numpy(), marker="^", markersize=4.1, markeredgewidth=0.0,
            linewidth=1.6, linestyle="--", color=_PALETTE["oracle"],
            label="Ideal hardware")

    ax.set_xlabel("Deployment window")
    ax.set_ylabel("Accuracy")
    ax.set_title(title, pad=10)
    _setup_axes(ax)
    _legend_below(ax, ncol=3)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(str(save_path), dpi=300, bbox_inches="tight")
    return fig, ax


def plot_nll_trajectory(
    windows: Sequence[int] | torch.Tensor,
    nll_uncal: Sequence[float] | torch.Tensor,
    nll_cal: Sequence[float] | torch.Tensor,
    nll_oracle: Sequence[float] | torch.Tensor,
    *,
    title: str = "NLL During Deployment",
    save_path: str | Path | None = None,
):
    """Uncal / cal / oracle NLL (cross-entropy) vs window."""
    import matplotlib.pyplot as plt

    w = _as_tensor(windows).cpu().numpy()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(w, _as_tensor(nll_uncal).cpu().numpy(), marker="o", markersize=4.1,
            linewidth=1.8, color=_PALETTE["uncal"], label="No correction")
    ax.plot(w, _as_tensor(nll_cal).cpu().numpy(), marker="s", markersize=4.1,
            linewidth=1.7, color=_PALETTE["cal"], label="Online calibration")
    ax.plot(w, _as_tensor(nll_oracle).cpu().numpy(), marker="^", markersize=4.1,
            linewidth=1.6, linestyle="--", color=_PALETTE["oracle"],
            label="Ideal hardware")
    ax.set_xlabel("Deployment window")
    ax.set_ylabel("Cross-entropy / NLL")
    ax.set_title(title, pad=10)
    _setup_axes(ax)
    _legend_below(ax, ncol=3)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(str(save_path), dpi=300, bbox_inches="tight")
    return fig, ax


def plot_gap_and_recovery(
    windows: Sequence[int] | torch.Tensor,
    acc_uncal: Sequence[float] | torch.Tensor,
    acc_cal: Sequence[float] | torch.Tensor,
    acc_oracle: Sequence[float] | torch.Tensor,
    *,
    clip_range: tuple[float, float] | None = None,
    min_gap: float | None = None,
    title: str = "Oracle gap and recovery ratio",
    save_path: str | Path | None = None,
):
    """Two-panel gap closure (top) + per-window recovery ratio (bottom).

    `clip_range` and `min_gap` activate PREREGISTRATION §12 patch #1
    (NaN-gate on small gaps, clip to a safe range); legacy defaults
    leave both disabled to preserve v10 comparability.
    """
    import matplotlib.pyplot as plt

    w = _as_tensor(windows).cpu().numpy()
    au = _as_tensor(acc_uncal)
    ac = _as_tensor(acc_cal)
    ao = _as_tensor(acc_oracle)
    gap_uncal = (ao - au).cpu().numpy()
    gap_cal = (ao - ac).cpu().numpy()

    r = recovery_ratio(au, ac, ao, clip_range=clip_range, min_gap=min_gap).cpu().numpy()

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.1), sharex=True)
    axes[0].plot(w, gap_uncal, marker="o", markersize=4.1,
                 color=_PALETTE["uncal"],
                 label=r"$\Delta^{\mathrm{uncal}}$")
    axes[0].plot(w, gap_cal, marker="s", markersize=4.1,
                 color=_PALETTE["cal"],
                 label=r"$\Delta^{\mathrm{cal}}$")
    axes[0].set_ylabel("Accuracy gap")
    axes[0].set_title(title)
    _setup_axes(axes[0])
    axes[0].legend(frameon=True, facecolor="white",
                   edgecolor="#D4D7DB", framealpha=0.96)

    axes[1].plot(w, r, marker="d", markersize=4.1,
                 color=_PALETTE["recovery"], label="Recovery ratio")
    axes[1].set_xlabel("Deployment window")
    axes[1].set_ylabel("Recovery ratio")
    axes[1].set_ylim(-0.2, 1.2)
    _setup_axes(axes[1])
    axes[1].legend(frameon=True, facecolor="white",
                   edgecolor="#D4D7DB", framealpha=0.96)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(str(save_path), dpi=280, bbox_inches="tight")
    return fig, axes


__all__ = [
    "plot_accuracy_trajectory",
    "plot_nll_trajectory",
    "plot_gap_and_recovery",
]

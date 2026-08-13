"""Task-level metrics for deployment-calibration experiments.

Split by purpose:

*Regime-gap metrics* — relate uncal / cal / oracle trajectories:
    ``gap_metrics``           — G_uncal, G_cal per window.
    ``recovery_ratio``        — R = (G_uncal − G_cal) / max(G_uncal, ε).
                                Legacy behavior verbatim at default kwargs
                                (v10.py:1247-1257); PREREG §12 patch #1 clip
                                range and min-gap floor exposed as opt-ins.
    ``recovery_auc``          — trapezoidal AUC of R(window) over the run.

*Classification metrics* — legacy v10.py:414-440:
    ``confusion_and_classification_metrics`` (CM, precision, recall, F1)
    ``binomial_accuracy_band`` (±1σ from Binomial SE, v10.py:1154-1161)

*Coverage metrics* — posterior-interval fidelity:
    ``credible_interval_coverage`` — empirical coverage of credible intervals.

*Bootstrap / testing utilities*:
    ``bootstrap_mean_interval``   — quantile-bootstrap CI over a 1D sample
                                     (legacy pattern: pin_chip/mnist4:75-94).
    ``paired_bootstrap_bca``      — BCa bootstrap CI for a paired statistic
                                     (Efron 1987).
    ``holm_bonferroni``           — Holm step-down adjustment of p-values.

All functions use PyTorch; bootstrap routines switch to numpy/scipy-free
implementations so they run without extra deps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GapMetrics:
    gap_uncal: torch.Tensor  # (T,)
    gap_cal: torch.Tensor    # (T,)


def gap_metrics(
    acc_uncal: torch.Tensor,
    acc_cal: torch.Tensor,
    acc_oracle: torch.Tensor,
) -> GapMetrics:
    """Per-window accuracy gaps against the oracle."""
    return GapMetrics(gap_uncal=acc_oracle - acc_uncal, gap_cal=acc_oracle - acc_cal)


def recovery_ratio(
    acc_uncal: torch.Tensor,
    acc_cal: torch.Tensor,
    acc_oracle: torch.Tensor,
    *,
    eps: float = 1e-8,
    clip_range: tuple[float, float] | None = None,
    min_gap: float | None = None,
) -> torch.Tensor:
    """Recovery ratio R = (G_uncal − G_cal) / max(G_uncal, ε).

    * ``eps`` — denominator floor to avoid division by zero (legacy 1e-8).
    * ``clip_range`` — optional clamp to ``[lo, hi]`` (PREREG §12 patch #1
      uses (−1, 1)). Default ``None`` preserves legacy behavior.
    * ``min_gap`` — when ``|G_uncal| < min_gap``, R is set to NaN so
      reporting aggregates can skip windows with no drift to recover
      from. Default ``None`` preserves legacy behavior (zero return).

    Legacy (v10.py:1247-1257): ``eps=1e-8, clip_range=None, min_gap=None``.
    """
    gap_uncal = acc_oracle - acc_uncal
    gap_cal = acc_oracle - acc_cal
    numerator = gap_uncal - gap_cal
    denominator = torch.clamp(gap_uncal, min=eps)
    R = torch.where(
        torch.abs(gap_uncal) > eps,
        numerator / denominator,
        torch.zeros_like(gap_uncal),
    )
    if clip_range is not None:
        lo, hi = clip_range
        R = R.clamp(min=lo, max=hi)
    if min_gap is not None:
        R = torch.where(
            torch.abs(gap_uncal) >= float(min_gap),
            R,
            torch.full_like(R, float("nan")),
        )
    return R


def recovery_auc(
    windows: torch.Tensor,
    recovery: torch.Tensor,
    *,
    ignore_nan: bool = True,
) -> float:
    """Trapezoidal AUC of R(window) over the run.

    If ``ignore_nan`` is True, NaN-gated windows (from ``min_gap``) are
    dropped before integration. Otherwise NaNs propagate.
    """
    x = windows.to(torch.float64)
    y = recovery.to(torch.float64)
    if ignore_nan:
        mask = ~torch.isnan(y)
        x, y = x[mask], y[mask]
    if x.numel() < 2:
        return float("nan")
    return float(torch.trapz(y, x).item())


def binomial_accuracy_band(
    acc: torch.Tensor, n_eval: torch.Tensor | float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-window ±1σ band from Binomial SE.

    Matches legacy ``accuracy_std_band`` (v10.py:1154-1161):
        σ(acc) = √(acc · (1−acc) / n_eval)
        lo = clamp(acc − σ, 0, 1); hi = clamp(acc + σ, 0, 1)

    ``n_eval`` may be a scalar or a (T,) per-window tensor.
    """
    acc_t = torch.as_tensor(acc, dtype=torch.float32)
    if not torch.is_tensor(n_eval):
        n_eval_t = torch.full_like(acc_t, float(n_eval))
    else:
        n_eval_t = n_eval.to(torch.float32)
    n_eval_t = torch.clamp(n_eval_t, min=1.0)
    var = torch.clamp(acc_t * (1.0 - acc_t), min=0.0) / n_eval_t
    std = torch.sqrt(var)
    lo = torch.clamp(acc_t - std, min=0.0, max=1.0)
    hi = torch.clamp(acc_t + std, min=0.0, max=1.0)
    return lo, hi


def confusion_and_classification_metrics(
    logits: torch.Tensor, y_true: torch.Tensor, n_classes: int = 10
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Confusion matrix + per-class precision / recall / F1.

    Port of v10.py:414-440 verbatim. Empty-denominator cases return 0.
    """
    y_pred = logits.argmax(dim=1)
    idx = y_true.to(torch.long) * n_classes + y_pred.to(torch.long)
    cm = (
        torch.bincount(idx, minlength=n_classes * n_classes)
        .reshape(n_classes, n_classes)
        .to(torch.float32)
    )
    tp = torch.diag(cm)
    fn = cm.sum(dim=1) - tp
    fp = cm.sum(dim=0) - tp
    precision_denom = tp + fp
    recall_denom = tp + fn
    precision = torch.where(
        precision_denom > 0,
        tp / torch.clamp(precision_denom, min=1e-8),
        torch.zeros_like(tp),
    )
    recall = torch.where(
        recall_denom > 0,
        tp / torch.clamp(recall_denom, min=1e-8),
        torch.zeros_like(tp),
    )
    f1 = torch.where(
        (precision + recall) > 0,
        2.0 * precision * recall / torch.clamp(precision + recall, min=1e-8),
        torch.zeros_like(tp),
    )
    return cm, precision, recall, f1


def credible_interval_coverage(
    obs: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> torch.Tensor:
    """Fraction of observations inside [lower, upper] intervals.

    Port of the coverage pattern at pin_chip/mnist4.py:1116:
        coverage = ((obs >= lower) & (obs <= upper)).mean()
    All inputs must have matching shape.
    """
    if obs.shape != lower.shape or obs.shape != upper.shape:
        raise ValueError("obs, lower, upper must share shape")
    inside = (obs >= lower) & (obs <= upper)
    return inside.to(torch.float32).mean()


def bootstrap_mean_interval(
    values: torch.Tensor,
    *,
    seed: int,
    num_bootstrap: int = 512,
    q_lo: float = 0.16,
    q_hi: float = 0.84,
) -> tuple[float, float]:
    """Quantile bootstrap CI for the sample mean.

    Port of pin_chip/mnist4.py:75-94. Default quantiles (0.16, 0.84) give a
    roughly ±1σ interval.
    """
    flat = values.detach().to(device="cpu", dtype=torch.float64).flatten()
    if flat.numel() == 0:
        return float("nan"), float("nan")
    if flat.numel() == 1:
        mean = float(flat.item())
        return mean, mean
    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randint(
        0, flat.numel(), (int(num_bootstrap), int(flat.numel())), generator=g
    )
    boot_means = flat[idx].mean(dim=1)
    lo = torch.quantile(boot_means, float(q_lo))
    hi = torch.quantile(boot_means, float(q_hi))
    return float(lo.item()), float(hi.item())


def _standard_normal_cdf(x: torch.Tensor | float) -> torch.Tensor:
    xt = torch.as_tensor(x, dtype=torch.float64)
    return 0.5 * (1.0 + torch.erf(xt / math.sqrt(2.0)))


def _standard_normal_ppf(p: torch.Tensor | float) -> torch.Tensor:
    pt = torch.as_tensor(p, dtype=torch.float64)
    pt = torch.clamp(pt, min=1e-12, max=1.0 - 1e-12)
    return math.sqrt(2.0) * torch.erfinv(2.0 * pt - 1.0)


def paired_bootstrap_bca(
    pairs: torch.Tensor,
    *,
    alpha: float = 0.05,
    n_boot: int = 2000,
    seed: int = 0,
    statistic: str = "mean",
) -> tuple[float, float, float]:
    """BCa bootstrap CI for a paired difference (Efron 1987).

    ``pairs`` is shape (N, 2) — each row a paired (cal, oracle) or
    (uncal, cal) observation; the statistic is computed on the
    differences pairs[:, 0] − pairs[:, 1]. ``statistic`` is "mean" or
    "median" (the only two the current implementation supports).

    Returns (point_estimate, ci_low, ci_high) at confidence 1 − α.
    """
    if pairs.dim() != 2 or pairs.shape[1] != 2:
        raise ValueError("pairs must be (N, 2)")
    if statistic not in ("mean", "median"):
        raise ValueError("statistic must be 'mean' or 'median'")
    diff = (pairs[:, 0] - pairs[:, 1]).detach().to(torch.float64).cpu()
    n = diff.numel()
    if n < 2:
        val = float(diff.mean().item()) if n == 1 else float("nan")
        return val, float("nan"), float("nan")

    if statistic == "mean":
        stat_fn = lambda t: t.mean()
    else:
        stat_fn = lambda t: t.median()

    theta_hat = float(stat_fn(diff).item())

    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randint(0, n, (int(n_boot), n), generator=g)
    boot = diff[idx]
    if statistic == "mean":
        boot_stats = boot.mean(dim=1)
    else:
        boot_stats = boot.median(dim=1).values
    boot_stats = boot_stats.to(torch.float64)

    p_less = float((boot_stats < theta_hat).to(torch.float64).mean().item())
    p_less = min(max(p_less, 1e-12), 1.0 - 1e-12)
    z0 = _standard_normal_ppf(p_less)

    jack_stats = torch.empty(n, dtype=torch.float64)
    for i in range(n):
        mask = torch.ones(n, dtype=torch.bool)
        mask[i] = False
        jack_stats[i] = stat_fn(diff[mask])
    jack_mean = jack_stats.mean()
    centered = jack_mean - jack_stats
    num = (centered ** 3).sum()
    den = 6.0 * (centered ** 2).sum().pow(1.5)
    a = float((num / den).item()) if den.item() > 0 else 0.0

    z_alpha_lo = _standard_normal_ppf(alpha / 2.0)
    z_alpha_hi = _standard_normal_ppf(1.0 - alpha / 2.0)
    alpha_lo = _standard_normal_cdf(
        z0 + (z0 + z_alpha_lo) / (1.0 - a * (z0 + z_alpha_lo))
    )
    alpha_hi = _standard_normal_cdf(
        z0 + (z0 + z_alpha_hi) / (1.0 - a * (z0 + z_alpha_hi))
    )
    alpha_lo_f = float(alpha_lo.item())
    alpha_hi_f = float(alpha_hi.item())
    ci_lo = float(torch.quantile(boot_stats, alpha_lo_f).item())
    ci_hi = float(torch.quantile(boot_stats, alpha_hi_f).item())
    return theta_hat, ci_lo, ci_hi


def holm_bonferroni(
    p_values: torch.Tensor, *, alpha: float = 0.05
) -> tuple[torch.Tensor, torch.Tensor]:
    """Holm step-down adjustment for multiple testing.

    Returns (reject, adjusted_p):
      * ``reject`` — boolean tensor in the input order, True where H0 is
        rejected at family-wise level ``alpha``.
      * ``adjusted_p`` — step-up-monotone Holm-adjusted p-values in the
        input order.

    The algorithm: sort p ascending as p_{(1)} ≤ … ≤ p_{(m)}. Reject the
    k smallest such that p_{(i)} ≤ α/(m−i+1) holds for every i ≤ k.
    Adjusted p_{(i)} = min_{j ≤ i} max_{k ≤ j}((m−k+1) · p_{(k)})
    with monotone enforcement and clipping to [0, 1].
    """
    p = p_values.detach().to(torch.float64).flatten()
    m = p.numel()
    if m == 0:
        return torch.empty(0, dtype=torch.bool), torch.empty(0, dtype=torch.float64)
    order = torch.argsort(p)
    sorted_p = p[order]
    multipliers = torch.arange(m, 0, -1, dtype=torch.float64)  # m, m-1, ..., 1
    adjusted_sorted = sorted_p * multipliers
    # enforce monotone-increasing: running max
    adjusted_sorted_mono = torch.cummax(adjusted_sorted, dim=0).values
    adjusted_sorted_mono = torch.clamp(adjusted_sorted_mono, max=1.0)
    adjusted = torch.empty_like(adjusted_sorted_mono)
    adjusted[order] = adjusted_sorted_mono
    reject = adjusted <= float(alpha)
    return reject, adjusted


__all__ = [
    "GapMetrics",
    "gap_metrics",
    "recovery_ratio",
    "recovery_auc",
    "binomial_accuracy_band",
    "confusion_and_classification_metrics",
    "credible_interval_coverage",
    "bootstrap_mean_interval",
    "paired_bootstrap_bca",
    "holm_bonferroni",
]

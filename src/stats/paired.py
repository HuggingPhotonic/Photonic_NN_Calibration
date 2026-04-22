from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PairedTestResult:
    """Output of `paired_comparison`.

    `test_used` is one of {"t", "wilcoxon"} depending on the Shapiro-Wilk
    check on the paired differences (§4 of PREREGISTRATION.md).
    """

    test_used: Literal["t", "wilcoxon"]
    statistic: float
    p_value: float
    effect_size: float
    effect_size_name: str
    n_pairs: int
    mean_diff: float
    ci_low: float
    ci_high: float
    shapiro_p: float


def seed_paired_bootstrap(
    diffs: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n_replicates: int = 5000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Resample seed indices with replacement and recompute `statistic`.

    This is the correct paired bootstrap: a single resampled index vector
    is applied to the per-seed difference array. Resampling observations
    independently would inflate CI width and is the bug found in the
    reference worktree.
    """
    if diffs.ndim != 1:
        raise ValueError("diffs must be a 1-D array of per-seed paired differences")
    if rng is None:
        rng = np.random.default_rng()
    n = diffs.shape[0]
    idx = rng.integers(0, n, size=(n_replicates, n))
    boot = np.empty(n_replicates, dtype=np.float64)
    for r in range(n_replicates):
        boot[r] = statistic(diffs[idx[r]])
    return boot


def bca_ci(
    diffs: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    alpha: float = 0.05,
    n_replicates: int = 5000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Bias-corrected and accelerated bootstrap CI.

    Correct choice for small N (< 20) with potential skew in the
    differences; percentile bootstrap is known to under-cover in that
    regime.
    """
    if rng is None:
        rng = np.random.default_rng()

    theta_hat = statistic(diffs)
    boot = seed_paired_bootstrap(diffs, statistic, n_replicates=n_replicates, rng=rng)

    # Bias correction z0
    prop_less = np.mean(boot < theta_hat)
    prop_less = np.clip(prop_less, 1e-6, 1 - 1e-6)
    z0 = stats.norm.ppf(prop_less)

    # Acceleration via jackknife
    n = diffs.shape[0]
    jack = np.empty(n, dtype=np.float64)
    for i in range(n):
        jack[i] = statistic(np.delete(diffs, i))
    jack_mean = jack.mean()
    num = np.sum((jack_mean - jack) ** 3)
    den = 6.0 * (np.sum((jack_mean - jack) ** 2) ** 1.5)
    a = num / den if den > 0 else 0.0

    z_lo = stats.norm.ppf(alpha / 2)
    z_hi = stats.norm.ppf(1 - alpha / 2)
    alpha_lo = stats.norm.cdf(z0 + (z0 + z_lo) / (1 - a * (z0 + z_lo)))
    alpha_hi = stats.norm.cdf(z0 + (z0 + z_hi) / (1 - a * (z0 + z_hi)))
    lo = float(np.quantile(boot, alpha_lo))
    hi = float(np.quantile(boot, alpha_hi))
    return lo, hi


def paired_comparison(
    x: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float = 0.05,
    normality_threshold: float = 0.05,
    n_replicates: int = 5000,
    rng: np.random.Generator | None = None,
) -> PairedTestResult:
    """Run the full paired comparison pipeline specified in §4.

    1. Compute per-seed differences d = x - y.
    2. Shapiro-Wilk on d.
    3. If normal: paired t-test + Cohen's d_z = mean(d)/sd(d).
       Else: Wilcoxon signed-rank + rank-biserial correlation.
    4. BCa bootstrap CI for the mean of d (always, regardless of test).
    """
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape; got {x.shape} vs {y.shape}")
    if x.ndim != 1:
        raise ValueError("paired_comparison expects 1-D per-seed arrays")

    d = (x - y).astype(np.float64)
    n = d.shape[0]

    shapiro_stat, shapiro_p = stats.shapiro(d) if n >= 3 else (float("nan"), float("nan"))

    if np.isnan(shapiro_p) or shapiro_p > normality_threshold:
        t_stat, p_val = stats.ttest_rel(x, y)
        sd_d = d.std(ddof=1)
        cohens_dz = float(d.mean() / sd_d) if sd_d > 0 else 0.0
        test_used: Literal["t", "wilcoxon"] = "t"
        effect = cohens_dz
        effect_name = "cohens_dz"
        statistic = float(t_stat)
    else:
        w_stat, p_val = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        rank_biserial = _rank_biserial(d)
        test_used = "wilcoxon"
        effect = rank_biserial
        effect_name = "rank_biserial"
        statistic = float(w_stat)

    lo, hi = bca_ci(d, statistic=lambda a: float(a.mean()), alpha=alpha, n_replicates=n_replicates, rng=rng)

    return PairedTestResult(
        test_used=test_used,
        statistic=statistic,
        p_value=float(p_val),
        effect_size=float(effect),
        effect_size_name=effect_name,
        n_pairs=int(n),
        mean_diff=float(d.mean()),
        ci_low=lo,
        ci_high=hi,
        shapiro_p=float(shapiro_p),
    )


def _rank_biserial(d: np.ndarray) -> float:
    """Wilcoxon signed-rank effect size: rank-biserial correlation.

    r_rb = (sum of positive ranks - sum of negative ranks) / sum of all ranks.
    Non-zero differences only.
    """
    nz = d[d != 0]
    if nz.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz))
    pos = ranks[nz > 0].sum()
    neg = ranks[nz < 0].sum()
    total = ranks.sum()
    return float((pos - neg) / total) if total > 0 else 0.0


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[tuple[float, float, bool]]:
    """Holm-Bonferroni step-down correction.

    Returns a list of (raw_p, adjusted_p, reject_H0) in the input order.
    `adjusted_p` is the Holm-adjusted p-value comparable to `alpha`.
    """
    n = len(p_values)
    if n == 0:
        return []
    order = np.argsort(p_values)
    adjusted_sorted = np.empty(n, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        factor = n - rank
        adj = min(1.0, factor * p_values[idx])
        running_max = max(running_max, adj)
        adjusted_sorted[rank] = running_max

    result: list[tuple[float, float, bool]] = [(0.0, 0.0, False)] * n
    for rank, idx in enumerate(order):
        adj = float(adjusted_sorted[rank])
        result[idx] = (float(p_values[idx]), adj, adj < alpha)
    return result

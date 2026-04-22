from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..priors.modes import PriorSpec


@dataclass(frozen=True)
class PosteriorDiagnostics:
    """Geometry-level diagnostics pre-registered in PREREGISTRATION.md §1.

    These are the quantities that legitimize the word "identifiability".
    Primary metric: entropy. Secondary: KL(q||p), covariance spectrum,
    posterior-predictive bimodality.
    """

    entropy_nats: float
    entropy_per_dim: float
    kl_q_p: float
    eig_spectrum: torch.Tensor
    effective_dim: float
    bimodality: float | None


def posterior_entropy(q_std: torch.Tensor) -> tuple[float, float]:
    """Differential entropy of a diagonal Gaussian posterior (nats).

    Returns (total_entropy, entropy_per_dim). For a diagonal Gaussian with
    per-dim std sigma_i:
        H = 0.5 * sum_i log(2*pi*e*sigma_i^2)
    """
    d = q_std.numel()
    total = 0.5 * d * math.log(2.0 * math.pi * math.e) + q_std.log().sum().item()
    per_dim = total / max(d, 1)
    return float(total), float(per_dim)


def kl_posterior_prior(
    q_mean: torch.Tensor,
    q_std: torch.Tensor,
    prior: PriorSpec,
) -> float:
    """KL(q || p) for diagonal Gaussian q and PriorSpec's implied Gaussian p."""
    p_mean, p_std = prior.mean, prior.std
    var_ratio = (q_std / p_std).pow(2)
    mean_term = ((q_mean - p_mean) / p_std).pow(2)
    kl = 0.5 * (var_ratio + mean_term - 1.0 - 2.0 * (q_std.log() - p_std.log()))
    return float(kl.sum().item())


def posterior_covariance_spectrum(q_std: torch.Tensor) -> tuple[torch.Tensor, float]:
    """For a diagonal Gaussian the covariance is diag(q_std^2).

    Returns (sorted_eigenvalues_desc, effective_dim) where effective_dim
    is the participation ratio (sum(lambda)^2) / sum(lambda^2); a rough
    proxy for how many directions carry most of the posterior variance.
    """
    eig = q_std.pow(2)
    sorted_eig, _ = torch.sort(eig, descending=True)
    s1 = sorted_eig.sum()
    s2 = sorted_eig.pow(2).sum()
    effective = float((s1.pow(2) / s2.clamp_min(1e-30)).item())
    return sorted_eig.detach().cpu(), effective


def bimodality_coefficient(samples: torch.Tensor) -> float | None:
    """Sarle's bimodality coefficient from posterior-predictive samples.

    b = (skew^2 + 1) / (kurt + 3*(n-1)^2 / ((n-2)*(n-3)))
    b > 5/9 is a weak indicator of bimodality / non-normality. Returns
    None if fewer than 4 samples are supplied (insufficient moments).
    """
    n = samples.numel()
    if n < 4:
        return None
    x = samples.flatten().to(dtype=torch.float64)
    mean = x.mean()
    xc = x - mean
    std = xc.pow(2).mean().sqrt()
    if std < 1e-30:
        return None
    m3 = (xc.pow(3)).mean()
    m4 = (xc.pow(4)).mean()
    skew = (m3 / std.pow(3)).item()
    kurt_excess = (m4 / std.pow(4) - 3.0).item()
    correction = 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    b = (skew * skew + 1.0) / (kurt_excess + correction)
    return float(b)


def summarize_posterior(
    q_mean: torch.Tensor,
    q_std: torch.Tensor,
    prior: PriorSpec,
    predictive_samples: torch.Tensor | None = None,
) -> PosteriorDiagnostics:
    total_H, per_dim_H = posterior_entropy(q_std)
    kl = kl_posterior_prior(q_mean, q_std, prior)
    eig, eff_dim = posterior_covariance_spectrum(q_std)
    bimod = bimodality_coefficient(predictive_samples) if predictive_samples is not None else None
    return PosteriorDiagnostics(
        entropy_nats=total_H,
        entropy_per_dim=per_dim_H,
        kl_q_p=kl,
        eig_spectrum=eig,
        effective_dim=eff_dim,
        bimodality=bimod,
    )

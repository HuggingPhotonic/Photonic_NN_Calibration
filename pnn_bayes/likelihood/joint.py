from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch.distributions import Bernoulli, Categorical, Distribution, Independent, Normal

from ..calibrator.base import JointObservation


@dataclass(frozen=True)
class NoiseModel:
    """Observation noise variances, learned or measured (not hand-tuned).

    Intensity-channel noise model (heteroscedastic when shot_coeff is set):

        σ²(I) = intensity_sigma² + shot_coeff · max(I, 0)

    where `intensity_sigma` is the read+dark-current floor (absolute units,
    characterized on dark frames) and `shot_coeff` is the photon-counting
    coefficient such that σ²_shot = shot_coeff · I. When `shot_coeff is
    None` the channel is homoscedastic (legacy read-noise-only path).

    `probe_sigma` is still read-only; add a probe shot coefficient later if
    the pilot ever puts light through the probe channel.

    All σ's must come from a characterization (dark frames, photon-count
    calibration), NOT hand-tuned. Hand-picking reintroduces the bug this
    module exists to remove.

    `label_temperature` is only used when `label_kind == "categorical"`,
    where the likelihood is Categorical with logits scaled by 1/T. T=1
    is the unbiased maximum-likelihood default; T>1 softens, T<1 sharpens.
    For binary labels (Bernoulli), use T=1.
    """

    intensity_sigma: torch.Tensor | None = None
    shot_coeff: torch.Tensor | None = None
    probe_sigma: torch.Tensor | None = None
    label_kind: str = "categorical"
    label_temperature: float = 1.0


@dataclass(frozen=True)
class JointLogLik:
    """Decomposed log-likelihood for a joint observation.

    Fields are the per-term log-likelihoods summed over their respective
    dimensions (scalar tensors). `total` is their sum — this is what the
    ELBO wants. Keeping the decomposition lets diagnostics report which
    channel drives the calibration and detect when one silently dominates.
    """

    label: torch.Tensor
    intensity: torch.Tensor
    probe: torch.Tensor
    total: torch.Tensor


def _per_obs_normal(mean: torch.Tensor, sigma: torch.Tensor) -> Distribution:
    """Independent diagonal Normal with broadcasted (mean, sigma)."""
    dist = Normal(mean, sigma)
    return Independent(dist, reinterpreted_batch_ndims=mean.dim())


def joint_log_likelihood(
    obs: JointObservation,
    predicted_label_logits: torch.Tensor | None,
    predicted_intensity: torch.Tensor | None,
    predicted_probe: torch.Tensor | None,
    noise: NoiseModel,
) -> JointLogLik:
    """log p(y, I, probe | z) with each factor weighted only by its
    measurement noise — no hand-tuned loss scalars.

    Any predicted tensor that is None (or whose observation is None) is
    dropped from the sum; the corresponding log-lik is set to 0.0 so the
    diagnostic field still exists. This lets the calibrator handle
    task-specific subsets without conditional branches in `elbo`.
    """
    device = _pick_device(predicted_label_logits, predicted_intensity, predicted_probe)
    zero = torch.tensor(0.0, device=device)

    log_lik_label = zero
    if predicted_label_logits is not None and obs.labels is not None:
        if noise.label_kind == "categorical":
            scaled = predicted_label_logits / noise.label_temperature
            log_lik_label = Categorical(logits=scaled).log_prob(obs.labels).sum()
        elif noise.label_kind == "bernoulli":
            log_lik_label = Bernoulli(logits=predicted_label_logits).log_prob(obs.labels.float()).sum()
        else:
            raise ValueError(f"Unsupported label_kind: {noise.label_kind}")

    log_lik_intensity = zero
    if predicted_intensity is not None and obs.intensity_mean is not None:
        sigma = _resolve_sigma(
            noise.intensity_sigma,
            obs.intensity_var,
            predicted_intensity.shape,
            shot_coeff=noise.shot_coeff,
            observed_mean=obs.intensity_mean,
        )
        dist = _per_obs_normal(predicted_intensity, sigma)
        log_lik_intensity = dist.log_prob(obs.intensity_mean)

    log_lik_probe = zero
    if predicted_probe is not None and obs.probe_mean is not None:
        sigma = _resolve_sigma(noise.probe_sigma, obs.probe_var, predicted_probe.shape)
        dist = _per_obs_normal(predicted_probe, sigma)
        log_lik_probe = dist.log_prob(obs.probe_mean)

    total = log_lik_label + log_lik_intensity + log_lik_probe
    return JointLogLik(
        label=log_lik_label,
        intensity=log_lik_intensity,
        probe=log_lik_probe,
        total=total,
    )


def _resolve_sigma(
    declared: torch.Tensor | None,
    observed_var: torch.Tensor | None,
    shape: torch.Size,
    *,
    shot_coeff: torch.Tensor | None = None,
    observed_mean: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pick a sigma tensor for this observation channel.

    Preference order:
      1. Per-observation variance from the data (`observed_var`) — pure
         plug-in, used when the data already carries error bars.
      2. Heteroscedastic read + shot with OBSERVED plug-in:
         σ² = declared² + shot_coeff · max(observed_mean, 0).
         Active when both `shot_coeff` and `observed_mean` are supplied.
         Using the observation (not the model's prediction) avoids an
         ELBO-cheating attractor where q pushes predicted → 0 to shrink σ.
      3. Homoscedastic: σ = declared (legacy read-noise-only path).
      4. Raise — we refuse a default sigma because that's the bug.
    """
    if observed_var is not None:
        return observed_var.sqrt().clamp_min(1e-12).expand(shape)
    if declared is None:
        raise ValueError(
            "No observation noise sigma available. Either set obs.intensity_var/"
            "obs.probe_var at data load time, or configure NoiseModel with "
            "characterized absolute sigma."
        )
    read_var = declared.pow(2).expand(shape)
    if shot_coeff is None or observed_mean is None:
        return read_var.sqrt().clamp_min(1e-12)
    shot_var = shot_coeff * observed_mean.clamp_min(0.0)
    return (read_var + shot_var).sqrt().clamp_min(1e-12)


def _pick_device(*tensors: torch.Tensor | None) -> torch.device:
    for t in tensors:
        if t is not None:
            return t.device
    return torch.device("cpu")


def make_elbo(
    forward_fn: Callable[[torch.Tensor], tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]],
    obs: JointObservation,
    noise: NoiseModel,
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
    *,
    n_samples: int = 1,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build an ELBO callable ready for `fit_vi`.

    `forward_fn(z)` is the architecture-specific push from calibration
    parameters z → (predicted_label_logits, predicted_intensity,
    predicted_probe). Any of the three may be None for task subsets.

    The ELBO is E_q[log p(obs | z)] - KL(q || p) with the reparameterization
    trick. KL is closed-form for diagonal Gaussians.
    """
    from ..calibrator.base import _kl_diag_gaussian

    def elbo(q_mean: torch.Tensor, q_std: torch.Tensor) -> torch.Tensor:
        eps = torch.randn((n_samples,) + q_mean.shape, device=q_mean.device, dtype=q_mean.dtype)
        log_liks = []
        for i in range(n_samples):
            z = q_mean + q_std * eps[i]
            pred_lbl, pred_int, pred_prb = forward_fn(z)
            ll = joint_log_likelihood(obs, pred_lbl, pred_int, pred_prb, noise)
            log_liks.append(ll.total)
        ell = torch.stack(log_liks).mean()
        kl = _kl_diag_gaussian(q_mean, q_std, prior_mean, prior_std)
        return ell - kl

    return elbo

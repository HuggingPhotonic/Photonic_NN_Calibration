from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
from torch.distributions import Distribution

from ..priors.modes import PriorMode, PriorSpec


@dataclass(frozen=True)
class ELBOTolerance:
    """Convergence criterion for VI that replaces a fixed step count.

    Convergence is declared when the relative change in smoothed ELBO
    over `patience_steps` consecutive windows is below `rel_tol`, subject
    to having run at least `min_steps` and not exceeding `max_steps`.
    """

    rel_tol: float = 1e-4
    patience_steps: int = 20
    min_steps: int = 100
    max_steps: int = 2000
    smoothing: int = 10


@dataclass
class VIConvergenceReport:
    converged: bool
    steps_taken: int
    final_elbo: float
    elbo_trace: list[float] = field(default_factory=list)
    reason: str = ""


@dataclass
class JointObservation:
    """Container for all observations consumed by the joint likelihood.

    Every field is optional so that task variants (classification vs
    regression vs reconstruction) can use the subset they need, but the
    ELBO factorization must still be derived explicitly in the subclass
    from whichever fields are populated — no hidden hardcoded weights.
    """

    labels: torch.Tensor | None = None
    intensity_mean: torch.Tensor | None = None
    intensity_var: torch.Tensor | None = None
    probe_powers: torch.Tensor | None = None
    probe_mean: torch.Tensor | None = None
    probe_var: torch.Tensor | None = None
    extras: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Posterior:
    """Variational posterior returned by `fit_window`.

    Stores the variational parameters (mean, std) and enough context to
    recompute the distribution, entropy, and KL against the prior it was
    fit with. Diagnostics are computed on demand by `posterior_diagnostics`.

    `block_chol` is optional structured-VI output: when the posterior
    was fit with a block-diagonal family, each entry is the Cholesky
    factor L_b of Σ_b = L_b L_b^T for one block. `block_indices[b]`
    holds the 1-D indices of block b into the flat parameter vector.
    Downstream code that only reads `mean` and `std` (derived from
    Σ_b[i,i] per block, see `vi_structured.block_diag_cov_diag`) is
    unaffected — these fields are purely diagnostic.
    """

    mean: torch.Tensor
    std: torch.Tensor
    prior: PriorSpec
    convergence: VIConvergenceReport
    block_chol: list[torch.Tensor] | None = None
    block_indices: list[torch.Tensor] | None = None

    def distribution(self) -> Distribution:
        from torch.distributions import Independent, Normal

        return Independent(Normal(self.mean, self.std), reinterpreted_batch_ndims=self.mean.dim())


class BayesianCalibrator(ABC):
    """Interface every architecture-specific calibrator implements.

    Design intent:
    - One class per architecture (Clements first; Reck, MRR, PIN later).
    - `physics_prior` returns a PriorSpec given a PriorMode; subclass is
      responsible for ensuring FABRICATION_SCALE is actually built from a
      physics-propagated uncertainty chain, not a heuristic scale factor.
    - `likelihood` returns a torch Distribution over observations for a
      given set of parameters. Subclass must factorize p(y, I, probe | z)
      explicitly; no hidden multi-loss scalars.
    - `elbo` returns the scalar ELBO; by default it composes log-lik +
      negative KL, which is why the subclass does not override `elbo`
      unless it uses a non-standard family.
    - `fit_window` runs VI to the ELBOTolerance and returns a Posterior.
    - `posterior_diagnostics` is a dict of the geometry-level metrics
      pre-registered in PREREGISTRATION.md section 1.
    """

    @abstractmethod
    def physics_prior(self, mode: PriorMode) -> PriorSpec:
        ...

    @abstractmethod
    def likelihood(self, params: torch.Tensor, obs: JointObservation) -> Distribution:
        ...

    @abstractmethod
    def variational_family(self, prior: PriorSpec) -> tuple[torch.Tensor, torch.Tensor]:
        """Initialize (mean, log_std) variational parameters from the prior."""

    @abstractmethod
    def fit_window(
        self,
        obs: JointObservation,
        prior: PriorSpec,
        tolerance: ELBOTolerance,
    ) -> Posterior:
        ...

    @abstractmethod
    def posterior_diagnostics(self, posterior: Posterior) -> dict[str, Any]:
        ...

    def elbo(
        self,
        q_mean: torch.Tensor,
        q_std: torch.Tensor,
        prior: PriorSpec,
        obs: JointObservation,
        n_samples: int = 1,
    ) -> torch.Tensor:
        """Default ELBO: E_q[log p(obs|z)] - KL(q || p).

        Uses the reparameterization trick with `n_samples` Monte Carlo
        draws. KL is computed in closed form for diagonal Gaussians.
        """
        eps = torch.randn((n_samples,) + q_mean.shape, device=q_mean.device, dtype=q_mean.dtype)
        z = q_mean.unsqueeze(0) + q_std.unsqueeze(0) * eps
        log_lik = torch.stack([self.likelihood(z[i], obs).log_prob(self._obs_vector(obs)).sum() for i in range(n_samples)])
        log_lik_mean = log_lik.mean()
        kl = _kl_diag_gaussian(q_mean, q_std, prior.mean, prior.std)
        return log_lik_mean - kl

    @staticmethod
    def _obs_vector(obs: JointObservation) -> torch.Tensor:
        """Subclass override point: flatten observation into a tensor
        matching the likelihood's `log_prob` input shape. Default raises
        so subclasses must choose their convention explicitly."""
        raise NotImplementedError(
            "Subclasses must decide how to pack JointObservation into a tensor"
        )


def _kl_diag_gaussian(
    q_mean: torch.Tensor,
    q_std: torch.Tensor,
    p_mean: torch.Tensor,
    p_std: torch.Tensor,
) -> torch.Tensor:
    """Closed-form KL(N(q_mean, q_std^2) || N(p_mean, p_std^2)) summed over dims."""
    var_ratio = (q_std / p_std).pow(2)
    mean_term = ((q_mean - p_mean) / p_std).pow(2)
    return 0.5 * (var_ratio + mean_term - 1.0 - 2.0 * (q_std.log() - p_std.log())).sum()

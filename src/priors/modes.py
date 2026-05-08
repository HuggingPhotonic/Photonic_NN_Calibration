from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch
from torch.distributions import Distribution, Independent, Normal


class PriorMode(Enum):
    FABRICATION_SCALE = "fabrication_scale"
    WEAK_GAUSSIAN = "weak_gaussian"
    NO_PRIOR = "no_prior"


class TransitionMode(Enum):
    """How the prior mean AND std propagate across drift windows.

    Orthogonal to PriorMode: this axis is the cross-window (temporal) half
    of the prior; PriorMode is the within-window (static) half. Together
    they form the pre-registered 3×3 factorial that Claims B and C rest on.

    The axis is a 3-point ladder that isolates TWO mechanisms separately:
      (a) mean propagation: carry the previous posterior mean forward vs.
          re-center at the nominal reference every window.
      (b) std inflation: inject the AR(1) one-step drift variance into the
          prior std vs. keep the fabrication-only std.

    - FROZEN: prior = (z_ref, fab_std) for every window. Both mechanisms
      OFF. Naive baseline: recalibrate from scratch each window, ignore
      deployment history.
    - POSTERIOR_RELAY: prior = (posterior_mean_{w-1}, fab_std). Mechanism
      (a) ON, (b) OFF. Naive ML-practitioner choice: carry the mean
      forward but keep the prior width tight. Over-constrains when drift
      is real — an informative adversary for Claim B.
    - PHYSICS_RELAY: prior = (posterior_mean_{w-1}, √(fab_std² +
      drift_std²)). Both mechanisms ON. Kalman-style predictive prior
      with the AR(1) one-step variance added. This is the physics-informed
      transition that Claim B asserts is superior to FROZEN; beating
      POSTERIOR_RELAY as well isolates the std-inflation contribution.

    Window-0 behavior is identical across all three modes (no history, so
    the distinction collapses). Divergence starts at w=1.
    """

    FROZEN = "frozen"
    POSTERIOR_RELAY = "posterior_relay"
    PHYSICS_RELAY = "physics_relay"


@dataclass(frozen=True)
class PriorSpec:
    """A pre-materialized prior: mean, per-parameter std, and the source mode.

    Keeping the tensors explicit (not lazy) makes KL reproducible across runs
    and lets diagnostics hash the exact prior used.
    """

    mode: PriorMode
    mean: torch.Tensor
    std: torch.Tensor

    def distribution(self) -> Distribution:
        base = Normal(self.mean, self.std)
        return Independent(base, reinterpreted_batch_ndims=self.mean.dim())

    def rms_std(self) -> float:
        return float(torch.sqrt(torch.mean(self.std.pow(2))).item())


def kalman_ar1_predict(
    *,
    relay_mean: torch.Tensor,
    relay_std: torch.Tensor,
    z_ref: torch.Tensor,
    drift_std: torch.Tensor,
    control_std: torch.Tensor,
    rho: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-step Kalman predict for an AR(1) latent + iid control model.

    Process model (per parameter, independently):
        z[w] - z_ref = ρ · (z[w-1] - z_ref) + √(1-ρ²)·σ_drift·ε_d + σ_control·ε_c
    with ε_d, ε_c ~ N(0, I) independent across dims and windows, ρ = exp(-1/τ).

    Given posterior q(z[w-1]) = N(μ_post, σ_post²), the one-step predictive
    distribution on z[w] — marginalizing the innovations — is Gaussian with:
        E[z[w]]   = ρ·μ_post + (1-ρ)·z_ref
        Var[z[w]] = ρ²·σ_post² + (1-ρ²)·σ_drift² + σ_control²

    σ_fab is NOT refolded here: the posterior at w-1 already absorbed the
    static fabrication uncertainty at window 0 (where PHYSICS_RELAY collapses
    to FROZEN = (z_ref, σ_fab)).

    `rho` may be a scalar float (homogeneous AR(1) — original contract) OR
    a tensor broadcastable against `relay_mean`. The tensor form is what
    PIN's hybrid 2-block latent uses: MZI dims carry ρ_MZI ≈ 0.99 (slow
    thermal heater drift, τ ≈ 100 s) while MRR-detune dims carry
    ρ_MRR ≈ 0.90 (composite thermal+FCD+Kerr, τ ≈ 10 s). All tensor ops
    below are dim-broadcasting (Hadamard), so the scalar path is a
    strict subset and remains bit-identical.

    Limiting cases (useful as tests):
      ρ → 0 : mean = z_ref (full mean reversion);
              var = σ_drift² + σ_control² (posterior "forgotten" — under
              ρ=0 the AR(1) past and present are independent).
      ρ → 1 : mean = μ_post (no mean reversion);
              var = σ_post² + σ_control² (posterior carries forward
              unchanged, drift innovation is zero).
      σ_drift=σ_ctrl=0, ρ ∈ (0,1): deterministic geometric contraction
              toward z_ref with std multiplied by ρ per window. This is
              the STATIONARY AR(1) "no innovation" limit, NOT an
              identity-propagation limit — if you want identity, use ρ=1.
    """
    if isinstance(rho, torch.Tensor):
        if rho.shape != relay_mean.shape and rho.numel() != 1:
            # Allow either shape-match or scalar-tensor (numel=1 broadcast).
            raise ValueError(
                f"rho tensor shape {tuple(rho.shape)} is not broadcastable "
                f"against relay_mean shape {tuple(relay_mean.shape)}"
            )
        rho_t = rho.to(dtype=relay_mean.dtype, device=relay_mean.device)
    else:
        rho_t = torch.as_tensor(float(rho), dtype=relay_mean.dtype, device=relay_mean.device)
    mean = rho_t * relay_mean + (1.0 - rho_t) * z_ref
    innov_var = drift_std.pow(2) * (1.0 - rho_t * rho_t) + control_std.pow(2)
    std = torch.sqrt(rho_t * rho_t * relay_std.pow(2) + innov_var)
    return mean, std


def build_prior_spec(
    fabrication_std: torch.Tensor,
    *,
    mode: PriorMode,
    mean: torch.Tensor | None = None,
    no_prior_multiplier: float = 4.0,
    no_prior_floor: float = 0.25,
) -> PriorSpec:
    """Construct a PriorSpec from a fabrication-derived per-parameter std.

    - FABRICATION_SCALE keeps the per-parameter std as given (physics-propagated).
    - WEAK_GAUSSIAN replaces it with a constant vector whose value equals the
      RMS of the fabrication std. Same degrees of freedom, no directional info.
    - NO_PRIOR uses a much wider isotropic std (floor-protected) to emulate an
      uninformative-but-proper prior; kept proper so ELBO stays finite.
    """
    if fabrication_std.ndim == 0:
        raise ValueError("fabrication_std must be at least 1-D")
    if mean is None:
        mean = torch.zeros_like(fabrication_std)
    if mean.shape != fabrication_std.shape:
        raise ValueError(
            f"mean shape {tuple(mean.shape)} does not match std shape {tuple(fabrication_std.shape)}"
        )

    if mode is PriorMode.FABRICATION_SCALE:
        std = fabrication_std.clone()
    elif mode is PriorMode.WEAK_GAUSSIAN:
        rms = torch.sqrt(torch.mean(fabrication_std.pow(2)))
        std = torch.full_like(fabrication_std, float(rms.item()))
    elif mode is PriorMode.NO_PRIOR:
        rms = float(torch.sqrt(torch.mean(fabrication_std.pow(2))).item())
        wide = max(no_prior_multiplier * rms, no_prior_floor)
        std = torch.full_like(fabrication_std, wide)
    else:
        raise ValueError(f"Unknown PriorMode: {mode}")

    return PriorSpec(mode=mode, mean=mean, std=std)

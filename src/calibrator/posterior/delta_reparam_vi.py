"""Architecture-agnostic VI on the drift δ = z_ref − z rather than on z.

Method R of the physics-informed Bayesian calibration pipeline. The
controller downstream only consumes δ̂ = z_ref − ẑ (the correction it
must apply). Re-parameterizing the variational family directly on δ
changes the optimizer's starting geometry (variational mean starts at
0, the prior mean of δ) without changing the posterior distribution
under an expressive Gaussian family.

Math
----
Original model (z-space):
    p(z)          = N(z_ref, diag(σ_prior²))
    p(I_obs | z)  = as defined by the forward / likelihood callables
    q_φ(z)        = N(μ_z, diag(σ_z²))     (mean-field Gaussian)

δ-reparameterized model (δ = z_ref − z, inverse z = z_ref − δ):
    p(δ)          = N(0, diag(σ_prior²))          (same std, zero mean)
    p(I_obs | δ)  = p(I_obs | z_ref − δ)
    q_φ(δ)        = N(μ_δ, diag(σ_δ²))     (mean-field) or
                    Σ_k π_k N(μ_δ^(k), diag(σ_δ^(k)²))  (mixture variant)

ELBO (Gaussian q):
    ELBO(φ) = E_{δ ∼ q_φ} [ log p(I_obs | z_ref − δ) ] − KL[q_φ(δ) || p(δ)]

ELBO (K-component mixture q):
    E_q [log p] estimated via MC samples from each component, weighted
    by π_k. The KL term for a Gaussian-mixture vs. Gaussian prior has
    no closed form; we use the standard MC estimate
        KL ≈ E_{k∼π, δ∼q_k} [log q_φ(δ) − log p(δ)]
    with the log-mixture density computed via log-sum-exp. When K=1
    this collapses to the closed-form diagonal-Gaussian KL.

Mathematical equivalence with the z-parameterization
----------------------------------------------------
For a full-rank Gaussian q, δ-VI and z-VI have identical objective
landscapes (the change of variable is linear with |det J| = 1 and the
std vector is identical). Any numerical gap observed in practice must
come from optimizer dynamics: the variational mean starts at 0 in
δ-space vs. z_ref in z-space, which can matter for Adam whose running
statistics accumulate differently when the active coordinate is near
the prior mode. A reliably non-zero gap is evidence that the
z-parameterization was poorly-conditioned; a zero gap is evidence that
conditioning is NOT the bottleneck.

Architecture-agnostic constraint
--------------------------------
Mirrors linearized_kalman.py: callers pass `forward_model(z)` and a
`likelihood_logprob(obs, pred)` closure. This module never imports
ClementsMesh, ReckMesh, etc. The same class is reusable for any
mesh architecture in the multi-project codebase (Reck, MRR bank,
PIN hybrid, PCNN, ...).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch


# A forward model maps a 1-D parameter vector z to a prediction tensor.
# The prediction can be any shape the likelihood understands (flat, 2-D
# intensity grid, per-class logits, etc.) — the module never introspects it.
ForwardModel = Callable[[torch.Tensor], torch.Tensor]

# A likelihood log-probability callable takes (observation, prediction)
# and returns a scalar log-likelihood (summed over all observation dims).
# The client owns the noise model entirely — heteroscedastic, homoscedastic,
# categorical, mixed, whatever.
LogLikFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class DeltaReparamResult:
    """Posterior summary returned by `DeltaReparamVI.fit`.

    Conventions:
      * All tensors are detached CPU tensors (or on whichever device the
        caller supplied the priors on).
      * `mu_z` and `sigma_z` are the z-space reparameterization of the
        δ-space posterior, ready to drop into an existing shrinkage
        controller that expects z-space outputs:
            mu_z    = z_ref − mu_delta
            sigma_z = sigma_delta   (pure linear reparam preserves std)
      * `mixture_weights`, `mu_delta_components`, `sigma_delta_components`
        are populated when K > 1. The top-level `mu_delta` / `sigma_delta`
        still return the MIXTURE first two moments in that case, so callers
        that only care about a point estimate can ignore K.
      * `elbo_trace` is the raw per-step ELBO.
      * `converged` / `reason` / `steps_taken` follow the same semantics
        as `src.inference.vi.fit_vi`.
    """

    mu_delta: torch.Tensor
    sigma_delta: torch.Tensor
    mu_z: torch.Tensor
    sigma_z: torch.Tensor
    elbo_trace: list[float] = field(default_factory=list)
    converged: bool = False
    steps_taken: int = 0
    final_elbo: float = float("-inf")
    reason: str = ""
    # Mixture-only fields.
    K: int = 1
    mixture_weights: Optional[torch.Tensor] = None              # (K,)
    mu_delta_components: Optional[torch.Tensor] = None          # (K, n_params)
    sigma_delta_components: Optional[torch.Tensor] = None       # (K, n_params)


class DeltaReparamVI:
    """Mean-field or mixture-Gaussian VI on δ = z_ref − z.

    The class is deliberately *callable-first*: it has no knowledge of
    the photonic mesh topology, of the observation layout, or of any
    parameter-block convention (θ/φ). Callers build a thin adapter
    closing over their architecture-specific forward.

    Parameters
    ----------
    forward_model:
        Callable z -> prediction tensor. Must be differentiable under
        torch.autograd. Internally invoked with z = z_ref − δ on
        re-parameterized samples of δ.
    likelihood_logprob:
        Callable (obs, pred) -> scalar log-likelihood summed over all
        observation dims. The client owns the noise model — heteroscedastic
        or otherwise.
    z_ref:
        Reference parameter vector of shape (n_params,). Defines the
        relation z = z_ref − δ. Typically the classifier's ideal_params.
    prior_std:
        Diagonal prior std on δ (same as on z since z = z_ref − δ), of
        shape (n_params,). The prior mean of δ is identically 0.
    q_family:
        'gaussian' for a single-component mean-field Gaussian (K=1),
        or 'mixture_gaussian' for a K-component mixture. Mixtures give
        up the closed-form KL but can capture multimodality that the
        Laplace "mode-near-z_ref" finding raised as a possibility.
    K:
        Number of mixture components. Ignored when q_family='gaussian'.
        Typical values: 2 or 3.
    init_sigma:
        Initial variational std per coord. Defaults to None which
        initializes σ_δ ← σ_prior (matches the prior exactly). Mixture
        variant perturbs component means by ±0.5·σ_prior so components
        start at distinguishable locations; components that collapse
        onto the same point are free to diverge later via the stochastic
        gradient.
    clip_grad_norm:
        Gradient clip threshold (matches src.inference.vi default).
    """

    def __init__(
        self,
        forward_model: ForwardModel,
        likelihood_logprob: LogLikFn,
        z_ref: torch.Tensor,
        prior_std: torch.Tensor,
        *,
        q_family: str = "gaussian",
        K: int = 1,
        init_sigma: Optional[torch.Tensor] = None,
        clip_grad_norm: float = 10.0,
    ) -> None:
        if z_ref.shape != prior_std.shape:
            raise ValueError(
                f"z_ref shape {tuple(z_ref.shape)} must match prior_std shape "
                f"{tuple(prior_std.shape)}"
            )
        if q_family not in ("gaussian", "mixture_gaussian"):
            raise ValueError(
                f"q_family must be 'gaussian' or 'mixture_gaussian', got {q_family!r}"
            )
        if q_family == "gaussian":
            K = 1
        if K < 1:
            raise ValueError(f"K must be >= 1, got {K}")
        if q_family == "mixture_gaussian" and K < 2:
            raise ValueError(
                "q_family='mixture_gaussian' requires K >= 2; use q_family='gaussian' for K=1"
            )

        self.forward_model = forward_model
        self.likelihood_logprob = likelihood_logprob
        self.z_ref = z_ref.detach().clone()
        self.prior_std = prior_std.detach().clone()
        self.q_family = q_family
        self.K = K
        self.clip_grad_norm = clip_grad_norm

        if init_sigma is None:
            init_sigma = prior_std.detach().clone()
        else:
            init_sigma = init_sigma.detach().clone()
        if init_sigma.shape != prior_std.shape:
            raise ValueError(
                f"init_sigma shape {tuple(init_sigma.shape)} must match prior_std shape"
            )
        self.init_sigma = init_sigma

    # ---- variational family init ------------------------------------------------

    def _init_gaussian(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Single Gaussian: μ_δ ← 0, log σ_δ ← log σ_prior."""
        mu = torch.zeros_like(self.z_ref)
        log_sigma = self.init_sigma.clamp_min(1e-8).log()
        return mu, log_sigma

    def _init_mixture(
        self,
        rng: Optional[torch.Generator],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """K-component mixture: perturb component means by ±0.5·σ_prior
        so components start at distinguishable locations; all start with
        equal weights and component std = prior std.

        Without perturbation every component would be initialized to the
        same (μ_δ=0, σ_δ=σ_prior) and the mixture would collapse to a
        single Gaussian under the softmax gradient. Small, deterministic
        perturbations (no RNG needed for K<=4) give the components
        distinct gradient signals from step 1.
        """
        n = self.z_ref.shape[0]
        mu = torch.zeros(self.K, n, dtype=self.z_ref.dtype, device=self.z_ref.device)
        # Deterministic perturbation pattern: component k gets a shift of
        # sign(k-mid) · 0.5 · σ_prior on all coords. This keeps the
        # initialization reproducible (no RNG consumed from the VI seed).
        mid = (self.K - 1) / 2.0
        for k in range(self.K):
            scale = (k - mid)  # ranges over {-mid, ..., +mid}
            mu[k] = scale * 0.5 * self.prior_std
        log_sigma = self.init_sigma.clamp_min(1e-8).log().expand(self.K, n).clone()
        # Mixture logits initialized to 0 → softmax = 1/K (equal weights).
        mixture_logits = torch.zeros(self.K, dtype=self.z_ref.dtype, device=self.z_ref.device)
        return mu, log_sigma, mixture_logits

    # ---- ELBO components --------------------------------------------------------

    @staticmethod
    def _kl_diag_gaussian(
        q_mean: torch.Tensor,
        q_std: torch.Tensor,
        p_mean: torch.Tensor,
        p_std: torch.Tensor,
    ) -> torch.Tensor:
        """Closed-form KL(N(q) || N(p)) for diagonal Gaussians, summed over dims.

        Matches src.calibrator.base._kl_diag_gaussian exactly so that
        Gaussian δ-VI is directly comparable to the baseline z-VI.
        """
        var_ratio = (q_std / p_std).pow(2)
        mean_term = ((q_mean - p_mean) / p_std).pow(2)
        return 0.5 * (var_ratio + mean_term - 1.0 - 2.0 * (q_std.log() - p_std.log())).sum()

    def _log_prob_mixture(
        self,
        delta: torch.Tensor,  # (n_mc, K, n_params) — delta[s, k] sampled from component k
        mu: torch.Tensor,  # (K, n_params)
        sigma: torch.Tensor,  # (K, n_params)
        log_weights: torch.Tensor,  # (K,) log π
    ) -> torch.Tensor:
        """log q(δ) for a K-component Gaussian mixture, evaluated at the
        δ-samples used in the MC ELBO.

        We need log q(δ_{s,k}) where δ_{s,k} was drawn from component k.
        For each sample, the mixture log-density is:
            log q(δ) = logsumexp_j [ log π_j − 0.5·Σ_i ((δ_i − μ_j_i)/σ_j_i)²
                                     − 0.5·Σ_i log(2π σ_j_i²) ]
        Shape: returns (n_mc, K).
        """
        n_mc, K, n = delta.shape
        # Broadcast delta against all components: (n_mc, K_sample, 1, n_params)
        # minus mu: (1, 1, K_eval, n_params) → (n_mc, K_sample, K_eval, n_params)
        d = delta.unsqueeze(2) - mu.unsqueeze(0).unsqueeze(0)
        sig = sigma.unsqueeze(0).unsqueeze(0)  # (1,1,K_eval,n)
        log_norm = -0.5 * (d / sig).pow(2) - sig.log() - 0.5 * math.log(2.0 * math.pi)
        log_norm = log_norm.sum(dim=-1)  # (n_mc, K_sample, K_eval)
        # Add mixture weights over the K_eval axis.
        log_mix = log_norm + log_weights.unsqueeze(0).unsqueeze(0)
        return torch.logsumexp(log_mix, dim=-1)  # (n_mc, K_sample)

    # ---- main fit routine -------------------------------------------------------

    def fit(
        self,
        obs: torch.Tensor,
        *,
        n_iter: int = 2000,
        lr: float = 5e-3,
        n_mc: int = 4,
        min_iter: int = 100,
        rel_tol: float = 1e-4,
        patience_steps: int = 20,
        smoothing: int = 10,
        vi_generator: Optional[torch.Generator] = None,
    ) -> DeltaReparamResult:
        """Maximize the δ-reparameterized ELBO.

        Convergence criterion mirrors `src.inference.vi.fit_vi`: OLS
        slope of the last `patience_steps + 1` smoothed-window means is
        below `rel_tol` in relative terms. Subject to min/max step bounds.

        Parameters
        ----------
        obs:
            Observation tensor consumed by `likelihood_logprob(obs, pred)`.
            Shape is client-defined; the module never inspects it.
        n_iter:
            Hard upper bound on Adam steps (matches `max_steps` in
            `ELBOTolerance`).
        lr:
            Adam learning rate. Match the baseline VI's lr for apples-to-
            apples comparison of optimizer dynamics.
        n_mc:
            Number of MC samples per ELBO evaluation. For mixtures the
            effective sample count is n_mc × K (one per component per step).
        min_iter, rel_tol, patience_steps, smoothing:
            Convergence parameters, same semantics as `ELBOTolerance`.
        vi_generator:
            Torch generator seeding the ε-stream. Pass a deterministically
            seeded generator per window to make the z-VI vs δ-VI paired
            comparison honest.
        """
        if self.q_family == "gaussian":
            return self._fit_gaussian(
                obs,
                n_iter=n_iter,
                lr=lr,
                n_mc=n_mc,
                min_iter=min_iter,
                rel_tol=rel_tol,
                patience_steps=patience_steps,
                smoothing=smoothing,
                vi_generator=vi_generator,
            )
        return self._fit_mixture(
            obs,
            n_iter=n_iter,
            lr=lr,
            n_mc=n_mc,
            min_iter=min_iter,
            rel_tol=rel_tol,
            patience_steps=patience_steps,
            smoothing=smoothing,
            vi_generator=vi_generator,
        )

    def _fit_gaussian(
        self,
        obs: torch.Tensor,
        *,
        n_iter: int,
        lr: float,
        n_mc: int,
        min_iter: int,
        rel_tol: float,
        patience_steps: int,
        smoothing: int,
        vi_generator: Optional[torch.Generator],
    ) -> DeltaReparamResult:
        init_mu, init_log_sigma = self._init_gaussian()
        mu = init_mu.detach().clone().requires_grad_(True)
        log_sigma = init_log_sigma.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([mu, log_sigma], lr=lr)

        prior_mean = torch.zeros_like(self.prior_std)  # δ-prior mean is 0
        trace: list[float] = []
        window_means: list[float] = []
        reason = "max_steps_reached"
        converged = False

        for step in range(1, n_iter + 1):
            opt.zero_grad()
            sigma = log_sigma.exp()
            eps = torch.randn(
                (n_mc,) + mu.shape,
                device=mu.device,
                dtype=mu.dtype,
                generator=vi_generator,
            )
            lls = []
            for i in range(n_mc):
                delta = mu + sigma * eps[i]
                z = self.z_ref - delta  # substitute z = z_ref − δ
                pred = self.forward_model(z)
                ll = self.likelihood_logprob(obs, pred)
                lls.append(ll)
            ell = torch.stack(lls).mean()
            kl = self._kl_diag_gaussian(mu, sigma, prior_mean, self.prior_std)
            elbo = ell - kl
            loss = -elbo
            loss.backward()
            if self.clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_([mu, log_sigma], self.clip_grad_norm)
            opt.step()

            elbo_val = float(elbo.detach().item())
            trace.append(elbo_val)

            if step % max(1, smoothing) == 0:
                window_means.append(sum(trace[-smoothing:]) / smoothing)

            if step < min_iter:
                continue
            if len(window_means) < patience_steps + 1:
                continue

            recent = window_means[-(patience_steps + 1):]
            n = len(recent)
            x_mean = (n - 1) / 2.0
            y_mean = sum(recent) / n
            num = 0.0
            den = 0.0
            for i, v in enumerate(recent):
                dx = i - x_mean
                num += dx * (v - y_mean)
                den += dx * dx
            slope = num / max(den, 1e-12)
            slope_rel = abs(slope) / max(abs(y_mean), 1e-12)
            if slope_rel < rel_tol:
                converged = True
                reason = "slope_rel_patience"
                break

        final_elbo = trace[-1] if trace else float("-inf")
        with torch.no_grad():
            mu_delta = mu.detach().clone()
            sigma_delta = log_sigma.detach().exp().clone()
            mu_z = self.z_ref - mu_delta
            sigma_z = sigma_delta.clone()  # linear reparam preserves std
        return DeltaReparamResult(
            mu_delta=mu_delta,
            sigma_delta=sigma_delta,
            mu_z=mu_z,
            sigma_z=sigma_z,
            elbo_trace=trace,
            converged=converged,
            steps_taken=len(trace),
            final_elbo=final_elbo,
            reason=reason,
            K=1,
        )

    def _fit_mixture(
        self,
        obs: torch.Tensor,
        *,
        n_iter: int,
        lr: float,
        n_mc: int,
        min_iter: int,
        rel_tol: float,
        patience_steps: int,
        smoothing: int,
        vi_generator: Optional[torch.Generator],
    ) -> DeltaReparamResult:
        init_mu, init_log_sigma, init_logits = self._init_mixture(vi_generator)
        mu = init_mu.detach().clone().requires_grad_(True)  # (K, n_params)
        log_sigma = init_log_sigma.detach().clone().requires_grad_(True)  # (K, n_params)
        mixture_logits = init_logits.detach().clone().requires_grad_(True)  # (K,)
        opt = torch.optim.Adam([mu, log_sigma, mixture_logits], lr=lr)

        n_params = self.z_ref.shape[0]
        trace: list[float] = []
        window_means: list[float] = []
        reason = "max_steps_reached"
        converged = False

        # Prior on δ is N(0, diag(σ_prior²)); log density used in MC KL.
        def log_prior(delta_flat: torch.Tensor) -> torch.Tensor:
            # delta_flat: (..., n_params). Returns (...).
            sig = self.prior_std
            return (-0.5 * (delta_flat / sig).pow(2) - sig.log() - 0.5 * math.log(2.0 * math.pi)).sum(dim=-1)

        for step in range(1, n_iter + 1):
            opt.zero_grad()
            sigma = log_sigma.exp()  # (K, n_params)
            log_weights = torch.log_softmax(mixture_logits, dim=0)  # (K,)
            weights = log_weights.exp()

            # Sample n_mc δ's per component: eps shape (n_mc, K, n_params).
            eps = torch.randn(
                (n_mc, self.K, n_params),
                device=mu.device,
                dtype=mu.dtype,
                generator=vi_generator,
            )
            # delta[s, k] = mu[k] + sigma[k] ⊙ eps[s, k]
            delta = mu.unsqueeze(0) + sigma.unsqueeze(0) * eps  # (n_mc, K, n)

            # log p(I | z_ref − δ) for each sample
            lls = torch.empty(n_mc, self.K, device=mu.device, dtype=mu.dtype)
            for s in range(n_mc):
                for k in range(self.K):
                    z = self.z_ref - delta[s, k]
                    pred = self.forward_model(z)
                    lls[s, k] = self.likelihood_logprob(obs, pred)
            # E_q[log p] ≈ Σ_k π_k · mean_s lls[s,k]
            ell = (weights.unsqueeze(0) * lls).sum(dim=1).mean()

            # MC KL: E_q[log q − log p]
            #   Component-k samples are fed into the FULL mixture density q(δ).
            log_q = self._log_prob_mixture(delta, mu, sigma, log_weights)  # (n_mc, K)
            log_p = log_prior(delta)  # (n_mc, K)
            # Expectation under q = Σ_k π_k · E_{δ|k}[·]
            kl_mc = (weights.unsqueeze(0) * (log_q - log_p)).sum(dim=1).mean()

            elbo = ell - kl_mc
            loss = -elbo
            loss.backward()
            if self.clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    [mu, log_sigma, mixture_logits], self.clip_grad_norm
                )
            opt.step()

            elbo_val = float(elbo.detach().item())
            trace.append(elbo_val)

            if step % max(1, smoothing) == 0:
                window_means.append(sum(trace[-smoothing:]) / smoothing)

            if step < min_iter:
                continue
            if len(window_means) < patience_steps + 1:
                continue

            recent = window_means[-(patience_steps + 1):]
            n = len(recent)
            x_mean = (n - 1) / 2.0
            y_mean = sum(recent) / n
            num = 0.0
            den = 0.0
            for i, v in enumerate(recent):
                dx = i - x_mean
                num += dx * (v - y_mean)
                den += dx * dx
            slope = num / max(den, 1e-12)
            slope_rel = abs(slope) / max(abs(y_mean), 1e-12)
            if slope_rel < rel_tol:
                converged = True
                reason = "slope_rel_patience"
                break

        final_elbo = trace[-1] if trace else float("-inf")
        with torch.no_grad():
            mu_comp = mu.detach().clone()  # (K, n)
            sigma_comp = log_sigma.detach().exp().clone()  # (K, n)
            log_w = torch.log_softmax(mixture_logits.detach(), dim=0)
            w = log_w.exp()  # (K,)
            # Mixture first moment: μ = Σ_k π_k · μ_k
            mu_delta = (w.unsqueeze(-1) * mu_comp).sum(dim=0)
            # Mixture second moment: E[δ²] = Σ_k π_k (σ_k² + μ_k²)
            second_moment = (w.unsqueeze(-1) * (sigma_comp.pow(2) + mu_comp.pow(2))).sum(dim=0)
            var_delta = (second_moment - mu_delta.pow(2)).clamp_min(0.0)
            sigma_delta = var_delta.sqrt()
            mu_z = self.z_ref - mu_delta
            sigma_z = sigma_delta.clone()

        return DeltaReparamResult(
            mu_delta=mu_delta,
            sigma_delta=sigma_delta,
            mu_z=mu_z,
            sigma_z=sigma_z,
            elbo_trace=trace,
            converged=converged,
            steps_taken=len(trace),
            final_elbo=final_elbo,
            reason=reason,
            K=self.K,
            mixture_weights=w,
            mu_delta_components=mu_comp,
            sigma_delta_components=sigma_comp,
        )

"""Architecture-agnostic posterior-predictive / BMA calibration controller.

Method A of the physics-informed Bayesian calibration pipeline. The
controller chooses a correction ``delta`` (equivalently a tuned target
``z_cal = z_ref + delta``) that minimizes a posterior expectation of a
task loss:

    L_hat(delta) = (1 / S) * sum_{s=1..S}  ell(delta, z^(s))

where ``{z^(s)}`` are samples from the posterior ``p(z | I_obs)``. This
is the Bayes-optimal controller under the actual downstream task loss
(not just quadratic weight-space error); it reduces to the classical
plug-in controller ONLY when ``ell`` is quadratic.

Why this matters
----------------
The baseline controller in this codebase is a Gaussian-Gaussian
plug-in: shrinkage weights applied to ``z_ref - z_hat``. That recipe
is Bayes-optimal for a ``|| . ||^2`` loss on the full parameter vector.
Two reasons that is the wrong loss:

  1. The downstream metric is classification accuracy, which is
     NON-quadratic in ``z``.
  2. The physical forward map ``I = |U(z)|^2`` is gauge-degenerate:
     several directions in parameter space are unobservable. A
     plug-in that treats those directions as signal injects gauge
     noise into the applied correction, hurting accuracy without
     reducing the thing we actually care about.

``PosteriorPredictiveController`` below accepts an arbitrary task loss
``ell(z_cal, z_sample)`` and a posterior sampler. It supports closed-form
solution for quadratic ``ell`` and gradient descent for general (e.g.
classification-accuracy-proxy) losses.

Generic interface (architecture-agnostic)
-----------------------------------------
This module MUST NOT import any specific mesh topology (ClementsMesh,
ReckMesh, MRRBankTopology, ...), nor any dataset/classifier. Clients
wrap whatever architecture they need in a closure:

    sampler   : int n_samples -> Tensor of shape (n_samples, n_params)
    loss_fn   : (z_cal: Tensor, z_sample: Tensor) -> scalar loss
    prior_mean: Tensor of shape (n_params,)    # usually z_ref

This mirrors the ``LinearizedKalman`` callable-first convention used by
Method E in this same subpackage.

Sign convention
---------------
We parametrize the controller's choice as ``z_cal`` in the SAME
parameter space as ``z`` (length ``n_params``). Semantically:

    delta (applied correction) = z_cal - z_ref
    z_eff (deployed state)      = z_true + delta = z_true + (z_cal - z_ref)

i.e. an identity correction has ``z_cal = z_ref`` and ``delta = 0``. The
standard plug-in "move hardware toward z_ref" corresponds to
``z_cal = 2*z_ref - posterior_mean`` equivalently ``delta = z_ref -
posterior_mean``. The helpers ``make_weight_l2_loss`` and
``make_jacobian_weighted_l2_loss`` in this module follow this
convention so that variant (a) reproduces the standard plug-in at its
closed-form optimum (and NOT the "plug in posterior mean as a state
estimate" degenerate interpretation, which would apply correction in
the wrong sign).

Closed forms
------------
For ``ell(z_cal, z) = (z_cal - (2*z_ref - z))^T A^T A (z_cal -
(2*z_ref - z))`` the posterior-predictive minimizer is

    z_cal* = 2*z_ref - E[z] + (null-space pin),

where the null-space pin may be set from a ridge prior that pulls
``z_cal`` toward ``z_ref`` in directions where ``A`` has no signal. See
``closed_form_quadratic`` below.

For general ``ell``, ``solve()`` runs Adam starting from ``z_ref`` and
returns the result. The caller controls ``n_samples`` and the number of
gradient steps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch


PosteriorSampler = Callable[[int], torch.Tensor]
"""(n_samples) -> Tensor of shape (n_samples, n_params)."""

TaskLossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""(z_cal: (n_params,), z_sample: (n_params,)) -> scalar Tensor.

Must be differentiable w.r.t. ``z_cal`` if used with ``solve()``. The
second argument may be a batched tensor ``(n_samples, n_params)``; task
loss implementations in this module support either, by preferring a
batched reduction where possible.
"""


@dataclass
class PosteriorPredictiveResult:
    """Output of ``PosteriorPredictiveController.solve``.

    Always populated:
      * z_cal          (n_params,)  controller decision in the same
                                    param space as z.
      * delta          (n_params,)  applied correction = z_cal - prior_mean.
      * loss_history   per-iteration (for gradient solver) or single-
                       entry (for closed form) training loss.
      * n_iters        steps actually taken.
      * method         "closed_form" or "adam".
    """

    z_cal: torch.Tensor
    delta: torch.Tensor
    loss_history: list[float]
    n_iters: int
    method: str


class PosteriorPredictiveController:
    """Choose a correction z_cal that minimizes posterior expectation of
    a task loss. Architecture-agnostic.

    Parameters
    ----------
    posterior_sampler:
        ``n -> Tensor (n, n_params)``. Called to draw posterior samples.
        For the mean-field Gaussian VI posterior used in the baseline
        this is trivially ``lambda n: mu + sigma * randn(n, n_params)``
        and the helper ``gaussian_diag_sampler`` below packages that up.
    task_loss_fn:
        ``(z_cal, z_sample) -> scalar``. Must be differentiable in
        ``z_cal`` for the gradient solver. Accepts either a single
        sample ``(n_params,)`` or a batched ``(S, n_params)`` tensor; the
        controller decides internally which to pass based on
        ``batched_loss``.
    prior_mean:
        Typically z_ref. Used as the initialization for the gradient
        solver and as the baseline in the default quadratic helpers.
    batched_loss:
        If True (default), ``task_loss_fn`` is called once per solver
        step with ``(z_cal, z_samples)`` where ``z_samples`` has leading
        batch dimension S. If False, we loop and average (slower but
        required for losses that take per-sample ``(n_params,)`` input).
    """

    def __init__(
        self,
        posterior_sampler: PosteriorSampler,
        task_loss_fn: TaskLossFn,
        prior_mean: torch.Tensor,
        *,
        batched_loss: bool = True,
    ) -> None:
        if prior_mean.dim() != 1:
            raise ValueError(
                f"prior_mean must be 1-D, got {prior_mean.dim()}-D"
            )
        self.posterior_sampler = posterior_sampler
        self.task_loss_fn = task_loss_fn
        self.prior_mean = prior_mean.detach().clone()
        self.batched_loss = bool(batched_loss)

    # ------------------------------------------------------------------
    # Gradient solver (general-purpose)

    def solve(
        self,
        *,
        n_samples: int = 64,
        n_iter: int = 50,
        lr: float = 1e-2,
        init: Optional[torch.Tensor] = None,
        resample_every: int = 1,
        verbose: bool = False,
    ) -> PosteriorPredictiveResult:
        """Minimize the Monte-Carlo posterior-predictive loss by Adam.

        Parameters
        ----------
        n_samples:
            S, number of posterior samples per outer loop.
        n_iter:
            Number of Adam steps.
        lr:
            Adam learning rate on z_cal (in the parameter-space units).
        init:
            Initial z_cal. Defaults to prior_mean (identity correction).
        resample_every:
            Redraw the posterior sample batch every k steps. 1 = every
            step (common-random-number pairs are NOT needed here since
            the loss is already an expectation). Use a larger value
            (or reuse a single batch) when sampling is expensive.
        verbose:
            Print a short log line per step.
        """
        z = (self.prior_mean if init is None else init.detach()).clone()
        z.requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        history: list[float] = []
        samples: Optional[torch.Tensor] = None
        for step in range(n_iter):
            if samples is None or (step % max(resample_every, 1) == 0):
                samples = self.posterior_sampler(n_samples).detach()
                if samples.dim() != 2 or samples.shape[1] != self.prior_mean.shape[0]:
                    raise ValueError(
                        f"posterior_sampler returned shape "
                        f"{tuple(samples.shape)}, expected "
                        f"(n_samples, {self.prior_mean.shape[0]})"
                    )
            if self.batched_loss:
                loss = self.task_loss_fn(z, samples)
            else:
                parts = [self.task_loss_fn(z, samples[s]) for s in range(samples.shape[0])]
                loss = torch.stack(parts).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            history.append(float(loss.detach().item()))
            if verbose and (step % max(n_iter // 10, 1) == 0):
                print(f"[ppc] step={step:4d}  loss={history[-1]:.6f}")
        z_final = z.detach().clone()
        return PosteriorPredictiveResult(
            z_cal=z_final,
            delta=z_final - self.prior_mean,
            loss_history=history,
            n_iters=n_iter,
            method="adam",
        )

    # ------------------------------------------------------------------
    # Closed-form solver (quadratic losses only)

    def closed_form_quadratic(
        self,
        weighting: Optional[torch.Tensor] = None,
        *,
        n_samples: int = 64,
        exact_posterior_mean: Optional[torch.Tensor] = None,
        ridge_to_prior: float = 0.0,
        invert: str = "pinv",
    ) -> PosteriorPredictiveResult:
        """Closed-form minimizer of the posterior-predictive loss when

            ell(z_cal, z) = || A (z_cal - (2 * z_ref - z)) ||^2

        for a (n_obs, n_params) weighting matrix A. The unconstrained
        minimizer has z_cal = 2 * z_ref - E[z]. When A has a non-trivial
        null-space (e.g. the gauge-unobservable directions of the
        intensity Jacobian), this is degenerate; we pin the null-space
        to prior_mean by adding a small ridge
        ``ridge_to_prior * || z_cal - z_ref ||^2``:

            z_cal* = z_ref + (A^T A + rho I)^{-1} A^T A (z_ref - E[z])

        which recovers the unregularized plug-in when rho -> 0 and A
        is full-rank, and projects onto the observable subspace of A
        when rho is a small positive number.

        Parameters
        ----------
        weighting:
            A of shape (n_obs, n_params). If None, uses the identity on
            parameter space (variant a, plain L2). This makes the
            closed form degenerate to ``z_cal* = 2*z_ref - E[z]``.
        n_samples:
            Number of posterior samples used for the Monte-Carlo E[z]
            estimate. With larger S the MC error on the mean shrinks
            as ``1 / sqrt(S)``. Ignored when ``exact_posterior_mean`` is
            supplied.
        exact_posterior_mean:
            When the caller already knows E[z] analytically (e.g. for a
            mean-field Gaussian VI posterior where ``post.mean`` is a
            variational parameter, not something to re-estimate by
            sampling), pass it here to bypass MC sampling entirely. This
            removes the 1/sqrt(S) MC-mean error that otherwise dominates
            the variant-(a) closed-form when the posterior std is
            comparable to the signal (as is the case for this codebase's
            VI posterior with sigma_phi ~ 1 rad).
        ridge_to_prior:
            rho in the formula above. Small positive values pin the
            null-space to z_ref without affecting the observable-
            subspace answer in any meaningful way. 0.0 is safe only
            when A is full-rank.
        invert:
            Either "pinv" (Moore-Penrose, robust to rank deficiency,
            ignores ridge_to_prior) or "cholesky" (fast, requires
            (A^T A + rho I) to be SPD which is guaranteed for
            rho > 0).
        """
        if exact_posterior_mean is not None:
            if exact_posterior_mean.shape != self.prior_mean.shape:
                raise ValueError(
                    f"exact_posterior_mean shape "
                    f"{tuple(exact_posterior_mean.shape)} != prior_mean shape"
                )
            post_mean = exact_posterior_mean.detach().clone()
        else:
            samples = self.posterior_sampler(n_samples).detach()
            if samples.dim() != 2 or samples.shape[1] != self.prior_mean.shape[0]:
                raise ValueError(
                    f"posterior_sampler returned shape {tuple(samples.shape)}, "
                    f"expected (n_samples, {self.prior_mean.shape[0]})"
                )
            post_mean = samples.mean(dim=0)
        # Unconstrained: z_cal = 2 * z_ref - E[z].
        # delta = z_cal - z_ref = z_ref - E[z]  (standard plug-in).
        delta_full = self.prior_mean - post_mean
        if weighting is None:
            z_cal = self.prior_mean + delta_full
        else:
            A = weighting.detach()
            if A.dim() != 2 or A.shape[1] != self.prior_mean.shape[0]:
                raise ValueError(
                    f"weighting must be (n_obs, n_params), got {tuple(A.shape)}"
                )
            ATA = A.t() @ A  # (n_params, n_params)
            rhs = ATA @ delta_full  # (n_params,)
            if invert == "pinv":
                # Robust: Moore-Penrose solution to ATA delta = rhs gives
                # the MINIMUM-NORM solution, which is EXACTLY "project
                # delta_full onto row-space(A) = observable subspace".
                # When A is full-rank pinv == inv. No regularization
                # ambiguity.
                delta = torch.linalg.pinv(ATA) @ rhs
            elif invert == "cholesky":
                reg = max(ridge_to_prior, 1e-12)
                M = ATA + reg * torch.eye(
                    ATA.shape[0], dtype=ATA.dtype, device=ATA.device
                )
                L = torch.linalg.cholesky(M)
                delta = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
            else:
                raise ValueError(f"invert must be 'pinv' or 'cholesky', got {invert!r}")
            z_cal = self.prior_mean + delta
        return PosteriorPredictiveResult(
            z_cal=z_cal,
            delta=z_cal - self.prior_mean,
            loss_history=[],
            n_iters=0,
            method="closed_form",
        )


# ---------------------------------------------------------------------
# Loss-factory helpers

def make_weight_l2_loss(
    prior_mean: torch.Tensor,
) -> TaskLossFn:
    """Variant (a): plain weight-space L2.

        ell(z_cal, z) = || z_cal - (2 * prior_mean - z) ||^2

    i.e. the target for z_cal is ``2 * z_ref - z`` so that the applied
    correction ``delta = z_cal - z_ref = z_ref - z`` is the standard
    plug-in toward ``z_ref`` if ``z`` were the true state.

    Minimizer of the posterior expectation:
        z_cal* = 2 * z_ref - E[z]   (unconstrained).
    """
    z_ref = prior_mean.detach().clone()

    def loss(z_cal: torch.Tensor, z_samples: torch.Tensor) -> torch.Tensor:
        # z_samples may be (S, n_params) or (n_params,).
        if z_samples.dim() == 1:
            target = 2.0 * z_ref - z_samples
            return (z_cal - target).pow(2).sum()
        target = 2.0 * z_ref.unsqueeze(0) - z_samples  # (S, n_params)
        return (z_cal.unsqueeze(0) - target).pow(2).sum(dim=-1).mean()

    return loss


def make_jacobian_weighted_l2_loss(
    forward_model: Callable[[torch.Tensor], torch.Tensor],
    linearization_point: torch.Tensor,
    *,
    correction_baseline: Optional[torch.Tensor] = None,
    jacobian: Optional[torch.Tensor] = None,
) -> tuple[TaskLossFn, torch.Tensor]:
    """Variant (b): J-weighted L2 in observation space.

        ell(z_cal, z) = || J (z_cal - (2 * z_ref - z)) ||^2
                      = || J ((z_cal - z_ref) - (z_ref - z)) ||^2

    with J = dh/dz evaluated at ``linearization_point``, and ``z_ref`` =
    ``correction_baseline`` (the controller's "neutral" state, usually
    the trained ideal params). Penalizes only the OBSERVABLE components
    of the correction error; directions in the null-space of J (the
    gauge-unobservable subspace) incur zero loss and contribute nothing
    to z_cal. This is the key theoretical improvement over variant (a)
    for intensity-only calibration, where |U(z)|^2 is invariant under
    many degrees of freedom at N=16.

    Returns the loss function AND the Jacobian tensor so the caller can
    also feed it into ``closed_form_quadratic(weighting=J)`` for an
    optimization-free solution.

    Parameters
    ----------
    forward_model:
        Differentiable z -> 1-D observation. Identical contract to
        ``LinearizedKalman.forward_model`` so the same adapter can be
        reused.
    linearization_point:
        z_0 at which J is evaluated. For the photonic mesh the informative
        choice is the CURRENT POSTERIOR MEAN (equivalently the IEKF
        converged linearization), NOT z_ref — the Jacobian rank at a
        near-identity z_ref collapses to a tiny observable subspace that
        does not reflect the information the controller actually has at
        a deployed (drifted) operating point.
    correction_baseline:
        z_ref in the formula above — the state toward which the
        controller wants to move. Defaults to ``linearization_point`` for
        backwards compatibility, but for the photonic-mesh case the
        caller should pass the trained ``z_ref`` explicitly.
    jacobian:
        Pre-computed J. If supplied, ``forward_model`` is unused. Useful
        when the caller wants to reuse a J already built by Method E.
    """
    lin_point = linearization_point.detach().clone()
    z_ref = (correction_baseline if correction_baseline is not None else lin_point).detach().clone()
    if jacobian is None:
        z_req = lin_point.clone().requires_grad_(True)
        J = torch.autograd.functional.jacobian(forward_model, z_req, create_graph=False)
        if J.dim() == 1:
            J = J.unsqueeze(0)
        J = J.detach()
    else:
        J = jacobian.detach()

    def loss(z_cal: torch.Tensor, z_samples: torch.Tensor) -> torch.Tensor:
        if z_samples.dim() == 1:
            target = 2.0 * z_ref - z_samples
            diff = z_cal - target
            return (J @ diff).pow(2).sum()
        # Batched.
        target = 2.0 * z_ref.unsqueeze(0) - z_samples  # (S, n_params)
        diff = z_cal.unsqueeze(0) - target             # (S, n_params)
        proj = diff @ J.t()                            # (S, n_obs)
        return proj.pow(2).sum(dim=-1).mean()

    return loss, J


# ---------------------------------------------------------------------
# Convenience: Gaussian mean-field posterior sampler

def gaussian_diag_sampler(
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    generator: Optional[torch.Generator] = None,
) -> PosteriorSampler:
    """Build a ``PosteriorSampler`` for a mean-field diagonal Gaussian.

    The baseline VI posterior in this codebase is exactly a diagonal
    Gaussian (``Posterior.distribution() = Independent(Normal(mean,
    std), 1)``), so this helper turns its ``.mean`` and ``.std`` into
    the callable interface the controller expects.
    """
    mean = mean.detach().clone()
    std = std.detach().clone()
    n_params = mean.shape[0]

    def sample(n: int) -> torch.Tensor:
        eps = torch.randn((n, n_params), generator=generator, dtype=mean.dtype)
        return mean.unsqueeze(0) + std.unsqueeze(0) * eps

    return sample


__all__ = [
    "PosteriorPredictiveController",
    "PosteriorPredictiveResult",
    "PosteriorSampler",
    "TaskLossFn",
    "gaussian_diag_sampler",
    "make_jacobian_weighted_l2_loss",
    "make_weight_l2_loss",
]

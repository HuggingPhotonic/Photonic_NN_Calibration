"""Architecture-agnostic linearized-Gaussian closed-form posterior.

Method E of the physics-informed Bayesian calibration pipeline. Given:
  * a differentiable forward model h(z) mapping a parameter vector z of
    shape (n_params,) to a flat observation vector of shape (n_obs,),
  * a diagonal Gaussian prior p(z) = N(mu_p, diag(sigma_p^2)),
  * a (possibly heteroscedastic) diagonal Gaussian likelihood with
    per-observation std sigma_r provided by an arbitrary callable,

compute the closed-form Gaussian posterior under a first-order Taylor
expansion of h around a linearization point z_0 (single step = linearized
Kalman / Gauss-Newton; N steps with re-linearization at the running
posterior mean = iterated extended Kalman filter, IEKF).

Math
----
Let J = dh/dz |_{z_k}  in R^{n_obs x n_params}.
Let r = y - h(z_k)    in R^{n_obs}.
Information-matrix form (avoids dense covariance in most of the steps):

    Omega_post = diag(1 / sigma_p^2) + J^T diag(1 / sigma_r^2) J
    mu_post    = z_k + Omega_post^{-1} ( diag(1 / sigma_p^2) (mu_p - z_k)
                                       + J^T diag(1 / sigma_r^2) r )

where Omega_post is the inverse covariance. With a diagonal prior this
IS the standard Gauss-Newton / Kalman update; the posterior mean is the
regularized least-squares point and Omega_post is its Fisher information.

We solve the two linear systems via Cholesky of Omega_post, never forming
the inverse. The marginal (diagonal) posterior std is recovered from the
inverse-of-Omega diagonal via `torch.cholesky_inverse`.

Iterated variant (IEKF)
-----------------------
At each iteration k, relinearize J and h at mu_post_{k-1}, recompute the
prior-relative offset (mu_p - mu_post_{k-1}), and solve a fresh system.
This is the standard IEKF recursion and coincides with damped Gauss-
Newton on the negative log posterior. Converges in ~3 to 5 iterations
for moderately nonlinear forwards like the MZI mesh's intensity map.

Architecture-agnostic constraint
--------------------------------
This module must NOT import ClementsMesh, ReckMesh, MRRBankTopology,
etc., and must not hardcode parameter layouts (theta/phi blocks). It is
designed to be reused across every photonic architecture in the
multi-project codebase — callers wrap their own forward model in a
closure and pass it in.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch


# A forward model maps a 1-D parameter vector to a 1-D observation vector.
ForwardModel = Callable[[torch.Tensor], torch.Tensor]
# An observation-noise callable maps a predicted observation vector to a
# per-observation std of the same shape. This supports heteroscedastic
# (shot-noise) likelihoods that depend on the predicted intensity.
ObsNoiseFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class LinearizedKalmanResult:
    """Posterior summary returned by `LinearizedKalman.fit`.

    Always populated:
      * mu_post          (n_params,)  posterior mean
      * std_post_diag    (n_params,)  diagonal of Sigma_post^{1/2}
      * linearization_point           the final z at which J was evaluated
      * n_iters                       number of Gauss-Newton steps taken
      * residual_norm_history         ||y - h(z_k)||_2 per iteration

    Populated when `return_full_covariance=True`:
      * cov_post         (n_params, n_params)  full posterior covariance

    Diagnostics:
      * jac_rank         rank of the final J (rtol 1e-6 of sigma_max)
      * nll              negative log-posterior at mu_post (Gaussian,
                          identical form to diagnostic_laplace.py so runs
                          are directly comparable)
    """

    mu_post: torch.Tensor
    std_post_diag: torch.Tensor
    linearization_point: torch.Tensor
    n_iters: int
    residual_norm_history: list[float]
    cov_post: Optional[torch.Tensor] = None
    jac_rank: Optional[int] = None
    nll: Optional[float] = None


class LinearizedKalman:
    """Closed-form linearized Gaussian posterior (Kalman / IEKF).

    The module is deliberately *callable-first*: it has no knowledge of
    the parameter layout (no theta / phi block assumption), no knowledge
    of the observation layout (no N x N probe grid assumption), and no
    imports from `src.calibrator.clements`, `src.calibrator.reck`, etc.
    Clients build a thin adapter closing over their architecture-specific
    forward.

    Parameters
    ----------
    forward_model:
        Callable z -> 1-D observation tensor. Must be differentiable
        under `torch.autograd` (or decorated with torch.func). The
        observation ordering is client-defined; keep it stable.
    prior_mean, prior_std:
        Diagonal Gaussian prior on z. Both of shape (n_params,).
    obs_noise_fn:
        Callable taking a predicted observation tensor and returning a
        per-observation std of the same shape. Pass a closure if you
        need to condition the noise on the *observed* intensity (as
        `src.calibrator.clements.ClementsCalibrator.likelihood` does) —
        just capture `I_obs` in the closure and ignore the argument.
    iterations:
        Number of Gauss-Newton / IEKF relinearization steps. 1 = single
        linearized Kalman update. 3 to 5 is typical for the MZI mesh
        when the linearization point is far from the true mode.
    damping:
        Small ridge added to the diagonal of Omega_post for numerical
        stability. Should be <<min(1/sigma_p^2).

    Notes
    -----
    The computational cost is dominated by building J (n_obs * n_params
    autograd scalars) and a single Cholesky on an (n_params, n_params)
    symmetric matrix per iteration. For n_params ~= 240 and n_obs = 256
    this is well under 10 ms on CPU.
    """

    def __init__(
        self,
        forward_model: ForwardModel,
        prior_mean: torch.Tensor,
        prior_std: torch.Tensor,
        obs_noise_fn: ObsNoiseFn,
        *,
        iterations: int = 1,
        damping: float = 1e-8,
    ) -> None:
        if prior_mean.shape != prior_std.shape:
            raise ValueError(
                f"prior_mean shape {tuple(prior_mean.shape)} != "
                f"prior_std shape {tuple(prior_std.shape)}"
            )
        if prior_mean.dim() != 1:
            raise ValueError(
                f"prior_mean/std must be 1-D, got {prior_mean.dim()}-D"
            )
        if iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {iterations}")
        if damping < 0:
            raise ValueError(f"damping must be >= 0, got {damping}")
        self.forward_model = forward_model
        self.prior_mean = prior_mean.detach().clone()
        self.prior_std = prior_std.detach().clone()
        self.obs_noise_fn = obs_noise_fn
        self.iterations = int(iterations)
        self.damping = float(damping)

    # --------------------------------------------------------------
    # Internal helpers

    @staticmethod
    def _jacobian(fn: ForwardModel, z: torch.Tensor) -> torch.Tensor:
        """Autograd Jacobian of `fn` at `z`. Returns (n_obs, n_params)."""
        z_req = z.detach().clone().requires_grad_(True)
        # torch.autograd.functional.jacobian handles vector outputs
        # natively. For very large problems switch to torch.func.jacrev,
        # but at n_params ~= 240 this is already cheap.
        J = torch.autograd.functional.jacobian(fn, z_req, create_graph=False)
        # jacobian returns shape (n_obs, n_params) for scalar-free vector
        # output; ensure 2D.
        if J.dim() == 1:
            J = J.unsqueeze(0)
        return J.detach()

    def _gaussian_nll(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
    ) -> float:
        """Negative log prior+likelihood at z. Same normalization as
        `experiments/task_recovery_pilot/diagnostic_laplace.py` so that
        the Kalman NLL is directly comparable to the Laplace/MAP NLL
        already reported for the VI baseline.
        """
        with torch.no_grad():
            pred = self.forward_model(z)
            sigma_r = self.obs_noise_fn(pred).clamp_min(1e-12)
            log_lik = (
                -0.5 * ((y - pred) / sigma_r).pow(2) - sigma_r.log()
            ).sum()
            log_prior = (
                -0.5 * ((z - self.prior_mean) / self.prior_std).pow(2)
                - self.prior_std.log()
            ).sum()
            return float(-(log_lik + log_prior).item())

    # --------------------------------------------------------------
    # Public API

    def fit(
        self,
        obs: torch.Tensor,
        linearization_point: Optional[torch.Tensor] = None,
        *,
        return_full_covariance: bool = False,
        record_nll: bool = True,
    ) -> LinearizedKalmanResult:
        """Fit the linearized Gaussian posterior.

        Parameters
        ----------
        obs:
            Observed y. 1-D tensor; must match `forward_model(z)`'s shape.
            A multi-dim observation (e.g. the MZI 16x16 intensity grid)
            must be flattened by the caller into the same ordering the
            forward_model returns — the module just treats it as a vector.
        linearization_point:
            z_0 at which the first Jacobian is evaluated. Defaults to the
            prior mean. In the photonic-mesh use case, z_0 = z_ref (the
            trained ideal phases) is the natural choice.
        return_full_covariance:
            If True, populate `cov_post` on the result. O(n_params^2)
            memory; turn off for very large meshes.
        record_nll:
            If True, evaluate and store the Gaussian neg-log-posterior
            at mu_post for reporting. Negligible cost.
        """
        if obs.dim() != 1:
            raise ValueError(f"obs must be 1-D, got shape {tuple(obs.shape)}")
        y = obs.detach()
        z_k = (
            self.prior_mean.clone()
            if linearization_point is None
            else linearization_point.detach().clone()
        )
        if z_k.shape != self.prior_mean.shape:
            raise ValueError(
                f"linearization_point shape {tuple(z_k.shape)} != "
                f"prior shape {tuple(self.prior_mean.shape)}"
            )

        prior_prec_diag = 1.0 / self.prior_std.pow(2)  # (n_params,)
        n_params = self.prior_mean.numel()

        residual_norm_history: list[float] = []
        J = None

        for k in range(self.iterations):
            # Linearize at current estimate.
            J = self._jacobian(self.forward_model, z_k)
            with torch.no_grad():
                h_zk = self.forward_model(z_k)
            if h_zk.shape != y.shape:
                raise ValueError(
                    f"forward_model output shape {tuple(h_zk.shape)} "
                    f"!= obs shape {tuple(y.shape)} — flatten one of them"
                )
            r = y - h_zk  # (n_obs,)
            residual_norm_history.append(float(r.norm().item()))

            # Observation-noise std evaluated at the predicted intensity
            # (not the observed) by default. If a client wants the VI
            # convention (shot noise conditioned on the observed
            # intensity), it must supply a closure that ignores the
            # argument and returns sigma_r(I_obs) directly.
            sigma_r = self.obs_noise_fn(h_zk).clamp_min(1e-12)
            inv_var_r = 1.0 / sigma_r.pow(2)  # (n_obs,)

            # Omega_post = diag(1/sigma_p^2) + J^T diag(1/sigma_r^2) J
            # Efficient form: (J * sqrt(inv_var))^T @ (J * sqrt(inv_var)).
            J_scaled = J * inv_var_r.sqrt().unsqueeze(1)  # (n_obs, n_params)
            info_lik = J_scaled.t() @ J_scaled             # (n_params, n_params)
            info = info_lik.clone()
            info.diagonal().add_(prior_prec_diag)
            if self.damping > 0:
                info.diagonal().add_(self.damping)

            # Right-hand side.
            # Omega_post * (mu_post - z_k) = J^T inv_var_r r + diag(1/sigma_p^2) (mu_p - z_k)
            rhs_prior = prior_prec_diag * (self.prior_mean - z_k)
            rhs_lik = J.t() @ (inv_var_r * r)
            rhs = rhs_lik + rhs_prior

            # Solve via Cholesky (info is SPD by construction when the
            # prior std is finite).
            L = torch.linalg.cholesky(info)
            delta = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)

            z_k = z_k + delta

        assert J is not None
        # Final posterior covariance: Omega^{-1}. Use the Cholesky of the
        # final `info` from the last iteration (it is exactly the
        # posterior-precision at the converged linearization point).
        # torch.cholesky_inverse returns a SYMMETRIC inverse.
        cov_full = torch.cholesky_inverse(L)
        std_diag = cov_full.diagonal().clamp_min(0.0).sqrt()

        # Rank of the Jacobian at the converged linearization point —
        # useful for the paper to report on the gauge / information
        # structure without a separate diagnostic script.
        with torch.no_grad():
            sv = torch.linalg.svdvals(J)
            rank_tol = float(sv[0].item()) * 1e-6 if sv.numel() else 0.0
            jac_rank = int((sv > rank_tol).sum().item()) if sv.numel() else 0

        nll_val = self._gaussian_nll(z_k, y) if record_nll else None

        return LinearizedKalmanResult(
            mu_post=z_k,
            std_post_diag=std_diag,
            linearization_point=z_k.clone(),
            n_iters=self.iterations,
            residual_norm_history=residual_norm_history,
            cov_post=cov_full if return_full_covariance else None,
            jac_rank=jac_rank,
            nll=nll_val,
        )


__all__ = ["LinearizedKalman", "LinearizedKalmanResult", "ForwardModel", "ObsNoiseFn"]

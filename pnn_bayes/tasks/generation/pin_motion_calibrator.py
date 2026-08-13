"""PIN motion Bayesian calibrator (paper §2.5 Stage 1+).

Follows the `BayesianCalibrator` ABC pattern established by
`PCNNKernelCalibrator` and `PINHybridCalibrator`: physics-propagated prior
+ task likelihood (per-joint heteroscedastic Gaussian on (B, 20, 3) output)
+ diagonal Gaussian variational posterior via `fit_vi`.

Observation model (frozen for Stage 1b)
---------------------------------------
`MotionObservation` packages:
  - `pose_input` : (B_probe, 20, 24) float32 context window (4 past + 4 future)
  - `pose_target`: (B_probe, 20, 3)  float32 observed middle-frame joints
    (drifted model output + per-joint Gaussian noise)

Likelihood:  y_target ~ N( pin_motion_flat_forward(model, z, x_input, spec), diag(σ_j²) )
with σ_j shared across x/y/z coords within a joint (20 σ's total).

Latent: full 11088 dims (MZI + NL), mean-field Gaussian posterior. Prior is
centered at z_ref with per-block fabrication std (σ_mzi for MZI block,
σ_nl for NL block). No structured (block-diag) posterior in Stage 1b.

Stage-1b gate (frozen, see `project_pin_motion_jacobian_2026-04-23` expert panel):
  PASS = MPJPE_cal < MPJPE_uncal (p<0.05 paired, ≥5 seeds, 1×σ drift)
         AND  FID_cal ≤ 1.2 × FID_uncal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
import torch.nn as nn
from torch.distributions import Distribution, Independent, Normal

from ...calibrator.base import (
    BayesianCalibrator,
    ELBOTolerance,
    JointObservation,
    Posterior,
    _kl_diag_gaussian,
)
from ...inference.diagnostics import posterior_entropy, summarize_posterior
from ...inference.vi import fit_vi
from ...priors.modes import PriorMode, PriorSpec, build_prior_spec

from .pin_motion_forward import (
    PINMotionLatentSpec,
    pin_motion_flat_forward,
)

__all__ = [
    "PoseNoiseModel",
    "MotionObservation",
    "PINMotionCalibrator",
]


# ---------------------------------------------------------------------------
# Noise model + observation container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoseNoiseModel:
    """Per-joint heteroscedastic Gaussian on MSR-Action3D pose output.

    `sigma_j` has shape (n_joints,) and is shared across the 3 coordinate
    axes within each joint. This is the minimum physically-justifiable model
    (elbow/wrist are noisier than shoulder/hip in Kinect data); a per-coord
    extension is straightforward but deferred to Stage 2.
    """

    sigma_j: torch.Tensor  # (n_joints,)

    def broadcast_to(self, shape: torch.Size) -> torch.Tensor:
        """Broadcast σ_j to full (B, n_joints, 3) tensor shape."""
        if len(shape) != 3:
            raise ValueError(f"Expected (B, J, 3) shape, got {tuple(shape)}")
        _, n_j, _ = shape
        if self.sigma_j.numel() != n_j:
            raise ValueError(
                f"sigma_j has {self.sigma_j.numel()} joints; output has {n_j}."
            )
        return self.sigma_j.view(1, n_j, 1).expand(shape).clamp_min(1e-8)


@dataclass(frozen=True)
class MotionObservation:
    """Input/target pair for one motion-probe batch.

    Uses `JointObservation.extras` for compat with the base ABC, but the
    dedicated container keeps the tensor shapes and semantics explicit.
    """

    pose_input: torch.Tensor   # (B, n_joints, 2 * (frames/2) * 3 = 24)
    pose_target: torch.Tensor  # (B, n_joints, 3)

    def as_joint(self) -> JointObservation:
        return JointObservation(
            extras={
                "pose_input": self.pose_input,
                "pose_target": self.pose_target,
            }
        )


def _pose_input_from(obs: JointObservation) -> torch.Tensor:
    pi = obs.extras.get("pose_input") if obs.extras else None
    if pi is None:
        raise ValueError(
            "PINMotionCalibrator requires obs.extras['pose_input'] (B, 20, 24)."
        )
    return pi


def _pose_target_from(obs: JointObservation) -> torch.Tensor:
    pt = obs.extras.get("pose_target") if obs.extras else None
    if pt is None:
        raise ValueError(
            "PINMotionCalibrator requires obs.extras['pose_target'] (B, 20, 3)."
        )
    return pt


# ---------------------------------------------------------------------------
# Calibrator
# ---------------------------------------------------------------------------


@dataclass
class PINMotionCalibrator(BayesianCalibrator):
    """Mean-field Gaussian calibrator for Yan-2025 OpticalConvNetwork(6).

    Latent layout is frozen by `spec`; prior std splits into an MZI block
    (σ_mzi) and NL block (σ_nl). Prior mean = z_ref (the trained weights).
    """

    model: nn.Module
    spec: PINMotionLatentSpec
    noise: PoseNoiseModel
    z_ref: torch.Tensor                 # (n_total,) trained-weights vector
    # Fabrication priors aligned with §2.1 / §2.2 (Clements/Reck) FDTD MC
    # pushforward σ_θ = 0.0953 rad on SiN MZI phase shifters. Yan-2025
    # OpticalConvNetwork(6) MZIs are the same device class (SiN MZI mesh)
    # as Clements/Reck and share the geometric tolerance pushforward.
    # See `experiments/clements_pilot/audit.py:51 SIGMA_PRIOR_THETA`.
    #
    # NL block (nl_coef_in/out, pre-sigmoid scalars) has no direct analogue
    # in Clements/Reck/PCNN/MRR. Default σ_nl = σ_mzi here is a placeholder
    # under the same fabrication-tolerance assumption; a NL-specific FDTD
    # pushforward is future work pending Yan's nonlinear-unit characterisation.
    sigma_mzi: float = 0.0953           # per-dim fabrication std on MZI block (rad)
    sigma_nl: float = 0.0953            # per-dim fabrication std on NL block (placeholder)
    init_log_std_offset: float = -1.0   # q.std init = prior.std * exp(offset)

    # Cached fabrication std vector (materialized in __post_init__)
    prior_std_fab: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        n_mzi = self.spec.n_mzi
        n_nl = self.spec.n_nl
        device = self.z_ref.device
        dtype = self.z_ref.dtype
        std_fab = torch.empty(n_mzi + n_nl, dtype=dtype, device=device)
        std_fab[:n_mzi] = self.sigma_mzi
        std_fab[n_mzi:] = self.sigma_nl
        self.prior_std_fab = std_fab

    # ---- ABC contract ----
    def physics_prior(self, mode: PriorMode) -> PriorSpec:
        return build_prior_spec(self.prior_std_fab, mode=mode, mean=self.z_ref.clone())

    def likelihood(self, params: torch.Tensor, obs: JointObservation) -> Distribution:
        pose_input = _pose_input_from(obs)
        pred = pin_motion_flat_forward(self.model, params, pose_input, self.spec)
        sigma = self.noise.broadcast_to(pred.shape).to(pred.dtype)
        return Independent(Normal(pred, sigma), reinterpreted_batch_ndims=3)

    def variational_family(self, prior: PriorSpec) -> tuple[torch.Tensor, torch.Tensor]:
        mean = prior.mean.clone()
        # Init q.std below prior.std so the posterior starts "confident at z_ref"
        # and the optimizer widens only when the likelihood disagrees. A pure
        # mean=prior.mean, std=prior.std init is also valid but wastes early
        # steps on vacuous prior-equality.
        log_std = torch.log(prior.std.clamp_min(1e-8)) + self.init_log_std_offset
        return mean, log_std

    def fit_window(
        self,
        obs: JointObservation,
        prior: PriorSpec,
        tolerance: ELBOTolerance,
        *,
        lr: float = 5e-3,
        n_mc: int = 1,
        vi_generator: torch.Generator | None = None,
        verbose_every: int = 0,
    ) -> Posterior:
        init_mean, init_log_std = self.variational_family(prior)
        pose_input = _pose_input_from(obs)
        pose_target = _pose_target_from(obs)
        sigma = self.noise.broadcast_to(pose_target.shape).to(pose_target.dtype)
        step_counter = [0]

        def elbo_fn(q_mean: torch.Tensor, q_std: torch.Tensor) -> torch.Tensor:
            eps = torch.randn(
                (n_mc,) + q_mean.shape,
                device=q_mean.device,
                dtype=q_mean.dtype,
                generator=vi_generator,
            )
            lls = []
            for i in range(n_mc):
                z = q_mean + q_std * eps[i]
                pred = pin_motion_flat_forward(self.model, z, pose_input, self.spec)
                # Scalar log-lik summed over (B, J, 3)
                log_lik = Normal(pred, sigma).log_prob(pose_target.to(pred.dtype)).sum()
                lls.append(log_lik)
            ell = torch.stack(lls).mean()
            kl = _kl_diag_gaussian(q_mean, q_std, prior.mean, prior.std)
            out = ell - kl
            step_counter[0] += 1
            if verbose_every and step_counter[0] % verbose_every == 0:
                with torch.no_grad():
                    n_mzi = self.spec.n_mzi
                    dm = (q_mean - prior.mean)
                    dmzi = float(dm[:n_mzi].pow(2).mean().sqrt().item())
                    dnl = float(dm[n_mzi:].pow(2).mean().sqrt().item())
                    smzi = float(q_std[:n_mzi].mean().item())
                    snl = float(q_std[n_mzi:].mean().item())
                print(
                    f"    [VI step {step_counter[0]:4d}] "
                    f"ELBO={float(out.item()):.3e} "
                    f"ell={float(ell.item()):.3e} kl={float(kl.item()):.3e} "
                    f"|μ-μ₀| mzi={dmzi:.4f} nl={dnl:.4f} "
                    f"σ mzi={smzi:.4f} nl={snl:.4f}"
                )
            return out

        mean, std, report = fit_vi(
            init_mean.to(torch.float64),
            init_log_std.to(torch.float64),
            elbo_fn,
            tolerance,
            lr=lr,
        )
        return Posterior(mean=mean, std=std, prior=prior, convergence=report)

    def posterior_diagnostics(self, posterior: Posterior) -> dict[str, Any]:
        diags = summarize_posterior(posterior.mean, posterior.std, posterior.prior)
        H_theta, H_theta_per_dim = posterior_entropy(posterior.std)
        # Per-block split for the §2.5 "MZI vs NL" narrative.
        n_mzi = self.spec.n_mzi
        prior_std = posterior.prior.std
        post_std = posterior.std
        shrink = post_std / prior_std.clamp_min(1e-12)
        block_shrink_mzi = float(shrink[:n_mzi].mean().item())
        block_shrink_nl = float(shrink[n_mzi:].mean().item())
        return {
            "entropy_theta": H_theta,
            "entropy_theta_per_dim": H_theta_per_dim,
            "entropy_nats": diags.entropy_nats,
            "entropy_per_dim": diags.entropy_per_dim,
            "kl_q_p": diags.kl_q_p,
            "effective_dim": diags.effective_dim,
            "bimodality": diags.bimodality,
            "block_shrink_mzi": block_shrink_mzi,
            "block_shrink_nl": block_shrink_nl,
        }


# --------------------------------------------------------------------------
# §11.13 Task basis for active correction (mirror of pin_reconstruction's
# compute_pin_recon_task_basis; SVD-based to handle PIN motion's 11088-dim
# parameter space without forming the full 11088×11088 covariance matrix).
# --------------------------------------------------------------------------

import torch.nn.functional as _F  # noqa: E402  (alias to avoid shadowing torch.functional)


def compute_pin_motion_task_basis(
    *,
    model: nn.Module,
    spec: PINMotionLatentSpec,
    z_lin: Tensor,
    val_x: Tensor,        # (N, 20, 24) probe inputs
    val_target: Tensor,   # (N, 20, 3) reference outputs at the linearisation point
    n_samples: int,
    tau: float,
) -> tuple[Tensor, dict[str, float | int]]:
    """PIN motion analogue of compute_pin_recon_task_basis.

    G_T = (1/N) · Σ_i ∇_z ‖f(x_i; z) − target_i‖² · ∇_z⊤
    P_T = top-k eigenvectors of G_T by cumulative energy ≥ τ.

    Implementation note: PIN motion has n_params=11088, so the full
    n × n covariance matrix would be ~1 GB. Instead we form the per-sample
    gradient matrix G_mat ∈ R^{n_params × N} and use SVD: the non-zero
    eigenvectors of G_mat G_mat^T are the left-singular vectors of G_mat.
    Cost: O(n_params · N) memory, O(n_params · N²) for SVD.
    """
    from pnn_bayes.tasks.generation.pin_motion_forward import pin_motion_flat_forward

    n = min(int(n_samples), int(val_x.shape[0]))
    xs = val_x[:n]
    ts = val_target[:n]
    n_params = int(z_lin.numel())
    grads: list[Tensor] = []
    for j in range(n):
        z = z_lin.detach().clone().to(torch.float64).requires_grad_(True)
        y_hat = pin_motion_flat_forward(model, z, xs[j : j + 1], spec)
        loss = _F.mse_loss(y_hat.to(ts.dtype), ts[j : j + 1])
        (g,) = torch.autograd.grad(loss, z)
        grads.append(g.detach().to(torch.float64).view(-1))
    G_mat = torch.stack(grads, dim=1)            # (n_params, n)
    # Singular-value decomposition: G_mat = U Σ V^T
    # G G^T = U Σ² U^T, so eigenvalues of G_T = (1/n) G_mat G_mat^T are σ_i² / n
    U, S, _ = torch.linalg.svd(G_mat, full_matrices=False)
    eigvals_desc = (S ** 2 / float(n)).clamp_min(0.0)  # already in descending order
    eigvecs_desc = U
    total = float(eigvals_desc.sum().item())
    if total <= 0.0:
        k = 1
    else:
        cum = torch.cumsum(eigvals_desc, dim=0) / total
        k = int((cum < float(tau)).sum().item()) + 1
    k = max(1, min(k, eigvecs_desc.shape[1]))
    P_T = eigvecs_desc[:, :k].contiguous().to(z_lin.dtype)
    info = {
        "k_task": int(k),
        "n_samples_used": int(n),
        "eig_top": [float(v) for v in eigvals_desc[: min(k, 8)].tolist()],
        "total_energy": float(total),
    }
    return P_T, info

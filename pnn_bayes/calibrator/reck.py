"""Reck triangular-mesh Bayesian calibrator.

Topology differs from Clements but the MZI unit cell is identical, so we
reuse `mzi_block` and `intensity_from_unitary` from the Clements module
without modification. The fabrication prior (σ_θ=0.0953 rad from FDTD MC
pushforward, σ_φ=π/√3 rad from moment-matched uniform) is process-level
and applies identically to both architectures; the caller populates
`prior_mean_fab` / `prior_std_fab` from the same `src/priors/fabrication.py`
helpers used for Clements.

Parameter packing convention (same as Clements):
    params[0 : n_mzi]       = θ phases
    params[n_mzi : 2*n_mzi] = φ phases

Reck schedule (classical triangular decomposition):
    for col in range(N-1):
        for row in range(N-2, col-1, -1):
            act on (row, row+1)

Total MZIs = N(N-1)/2 — same count as Clements.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch.distributions import Distribution, Independent, Normal

from ..inference.diagnostics import posterior_entropy, summarize_posterior
from ..inference.vi import fit_vi
from ..likelihood.joint import NoiseModel, joint_log_likelihood
from ..priors.modes import PriorMode, PriorSpec, build_prior_spec
from .base import (
    BayesianCalibrator,
    ELBOTolerance,
    JointObservation,
    Posterior,
    _kl_diag_gaussian,
)
from .clements import batched_probe_intensity, intensity_from_unitary, mzi_block


@dataclass(frozen=True)
class ReckMesh:
    """Topology of a Reck triangular MZI mesh.

    `pair_layers` follows the same tuple-of-tuples shape as ClementsMesh
    so downstream code can be topology-agnostic. Each inner tuple is a
    layer; Reck's sequential schedule stores one MZI per layer (no
    intra-layer parallelism). This is semantic equivalence — the
    resulting unitary matches the legacy ReckTriangularMesh forward.
    """

    n_modes: int
    pair_layers: tuple[tuple[tuple[int, int], ...], ...]

    @property
    def n_mzi(self) -> int:
        return sum(len(layer) for layer in self.pair_layers)

    @property
    def n_params(self) -> int:
        return 2 * self.n_mzi

    def split_params(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if params.shape[-1] != self.n_params:
            raise ValueError(
                f"expected {self.n_params} params for {self.n_modes}-mode Reck mesh, got {params.shape[-1]}"
            )
        theta = params[..., : self.n_mzi]
        phi = params[..., self.n_mzi :]
        return theta, phi


def build_reck_mesh(n_modes: int) -> ReckMesh:
    """Standard Reck triangular schedule.

    col=0: rows N-2 .. 0  → N-1 MZIs
    col=1: rows N-2 .. 1  → N-2 MZIs
    ...
    col=N-2: row N-2      → 1 MZI
    Total = N(N-1)/2.
    """
    if n_modes < 2:
        raise ValueError(f"Reck mesh requires n_modes >= 2, got {n_modes}")
    layers: list[tuple[tuple[int, int], ...]] = []
    for col in range(n_modes - 1):
        for row in range(n_modes - 2, col - 1, -1):
            layers.append(((row, row + 1),))
    return ReckMesh(n_modes=n_modes, pair_layers=tuple(layers))


def reck_unitary(mesh: ReckMesh, params: torch.Tensor) -> torch.Tensor:
    """Apply the Reck mesh to the identity and return the N×N unitary.

    Walks `mesh.pair_layers` left-to-right, composing 2×2 MZI blocks via
    the shared `mzi_block` primitive. Differentiable through θ and φ.
    """
    theta, phi = mesh.split_params(params)
    device = params.device
    n = mesh.n_modes
    U = torch.eye(n, dtype=torch.complex64, device=device)
    ptr = 0
    for pairs in mesh.pair_layers:
        layer = torch.eye(n, dtype=torch.complex64, device=device)
        for (i, j) in pairs:
            block = mzi_block(theta[ptr], phi[ptr])
            ptr += 1
            layer = layer.clone()
            layer[i, i] = block[0, 0]
            layer[i, j] = block[0, 1]
            layer[j, i] = block[1, 0]
            layer[j, j] = block[1, 1]
        U = layer @ U
    return U


@dataclass
class ReckCalibrator(BayesianCalibrator):
    """Bayesian calibrator for a Reck triangular mesh.

    API mirrors ClementsCalibrator exactly — same PriorSpec contract, same
    JointObservation contract, same Posterior diagnostics. This is
    intentional: the §2.3 architecture-agnostic claim requires that the
    inference-and-control pipeline is identical across meshes; only
    `reck_unitary` replaces `clements_unitary` in the forward.
    """

    mesh: ReckMesh
    input_field: torch.Tensor
    noise: NoiseModel
    prior_mean_fab: torch.Tensor
    prior_std_fab: torch.Tensor

    def physics_prior(self, mode: PriorMode) -> PriorSpec:
        return build_prior_spec(self.prior_std_fab, mode=mode, mean=self.prior_mean_fab)

    def likelihood(self, params: torch.Tensor, obs: JointObservation) -> Distribution:
        U = reck_unitary(self.mesh, params)
        if obs.probe_powers is not None and obs.probe_mean is not None:
            pred = batched_probe_intensity(U, obs.probe_powers)
            observed_var = obs.probe_var
            observed_mean = obs.probe_mean
        elif obs.intensity_mean is not None:
            pred = intensity_from_unitary(U, self.input_field)
            observed_var = obs.intensity_var
            observed_mean = obs.intensity_mean
        else:
            raise ValueError(
                "ReckCalibrator requires either probe_powers+probe_mean "
                "or intensity_mean on the JointObservation."
            )
        if observed_var is not None:
            sigma = observed_var.sqrt().clamp_min(1e-12)
        else:
            read_var = self.noise.intensity_sigma.pow(2).expand(pred.shape)
            if self.noise.shot_coeff is None:
                sigma = read_var.sqrt().clamp_min(1e-12)
            else:
                shot_var = self.noise.shot_coeff * observed_mean.clamp_min(0.0)
                sigma = (read_var + shot_var).sqrt().clamp_min(1e-12)
        return Independent(Normal(pred, sigma), reinterpreted_batch_ndims=pred.dim())

    def variational_family(self, prior: PriorSpec) -> tuple[torch.Tensor, torch.Tensor]:
        mean = prior.mean.clone()
        init_std = 0.1
        log_std = torch.full_like(prior.std, math.log(init_std))
        return mean, log_std

    def fit_window(
        self,
        obs: JointObservation,
        prior: PriorSpec,
        tolerance: ELBOTolerance,
        *,
        lr: float = 5e-3,
        n_mc: int = 4,
        vi_generator: torch.Generator | None = None,
        init_std_override: torch.Tensor | None = None,
        n_iekf: int = 1,
        iekf_tol: float = 1e-3,
        vi_family: str = "meanfield",
    ) -> Posterior:
        """Fit the variational posterior for one window (Reck topology).

        API matches :meth:`ClementsCalibrator.fit_window` so the §2.3
        deployment pipeline calls the same signature for both meshes.
        ``init_std_override``, ``n_iekf``, ``iekf_tol`` are topology-agnostic
        and behave identically to the Clements implementation.

        ``vi_family='blockdiag'`` is NOT implemented for Reck — Clements'
        block-diagonal Cholesky is indexed by column blocks of the Clements
        schedule, and Reck's strictly-sequential single-MZI layers collapse
        the equivalent structure to per-MZI blocks of size 1 (which is just
        mean-field). Requesting blockdiag on Reck therefore raises rather
        than silently pretending to apply off-diagonal mass.
        """
        if vi_family not in ("meanfield", "blockdiag"):
            raise ValueError(
                f"vi_family must be 'meanfield' or 'blockdiag', got {vi_family!r}"
            )
        if vi_family == "blockdiag":
            raise NotImplementedError(
                "vi_family='blockdiag' is not implemented for ReckCalibrator: "
                "Reck's sequential schedule has per-MZI layers of size 1, so "
                "the structured Cholesky would collapse to mean-field. Use "
                "'meanfield' or switch the calibrator to ClementsCalibrator."
            )

        init_mean, init_log_std = self.variational_family(prior)
        if init_std_override is not None:
            init_std = torch.as_tensor(init_std_override, dtype=init_log_std.dtype)
            init_log_std = torch.log(init_std.clamp_min(1e-6))

        use_probe = obs.probe_powers is not None and obs.probe_mean is not None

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
                U = reck_unitary(self.mesh, z)
                if use_probe:
                    pred_probe = batched_probe_intensity(U, obs.probe_powers)
                    pred_intensity = None
                else:
                    pred_probe = None
                    pred_intensity = intensity_from_unitary(U, self.input_field)
                ll = joint_log_likelihood(
                    obs,
                    predicted_label_logits=None,
                    predicted_intensity=pred_intensity,
                    predicted_probe=pred_probe,
                    noise=self.noise,
                )
                lls.append(ll.total)
            ell = torch.stack(lls).mean()
            kl = _kl_diag_gaussian(q_mean, q_std, prior.mean, prior.std)
            return ell - kl

        n_iekf_eff = max(1, int(n_iekf))
        cur_mean = init_mean
        cur_log_std = init_log_std
        report = None
        iekf_rounds_used = 0
        iekf_delta_final = float("nan")
        for t in range(n_iekf_eff):
            mean, std, report = fit_vi(
                cur_mean, cur_log_std, elbo_fn, tolerance, lr=lr,
            )
            iekf_rounds_used = t + 1
            if n_iekf_eff > 1 and t > 0:
                iekf_delta_final = float((mean - cur_mean).abs().max().item())
                if iekf_delta_final < iekf_tol:
                    break
            cur_mean = mean.detach().clone()
            cur_log_std = std.detach().clamp_min(1e-6).log()

        if report is not None and n_iekf_eff > 1:
            report.reason = (
                f"{report.reason} | iekf_rounds={iekf_rounds_used} "
                f"delta_last={iekf_delta_final:.2e}"
            )
        return Posterior(mean=mean, std=std, prior=prior, convergence=report)

    def posterior_diagnostics(self, posterior: Posterior) -> dict[str, Any]:
        diags = summarize_posterior(posterior.mean, posterior.std, posterior.prior)
        theta_std, phi_std = self.mesh.split_params(posterior.std)
        H_theta, H_theta_per_dim = posterior_entropy(theta_std)
        H_phi, H_phi_per_dim = posterior_entropy(phi_std)
        return {
            "entropy_theta": H_theta,
            "entropy_theta_per_dim": H_theta_per_dim,
            "entropy_phi": H_phi,
            "entropy_phi_per_dim": H_phi_per_dim,
            "entropy_nats": diags.entropy_nats,
            "entropy_per_dim": diags.entropy_per_dim,
            "kl_q_p": diags.kl_q_p,
            "effective_dim": diags.effective_dim,
            "bimodality": diags.bimodality,
        }


__all__ = [
    "ReckCalibrator",
    "ReckMesh",
    "build_reck_mesh",
    "reck_unitary",
]

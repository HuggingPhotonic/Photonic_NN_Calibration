from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch.distributions import Distribution, Independent, Normal

from ..inference.diagnostics import posterior_entropy, summarize_posterior
from ..inference.vi import fit_mhe_map, fit_vi
from ..inference.vi_structured import (
    block_diag_cov_diag,
    fit_vi_blockdiag,
    kl_block_diag_to_diag_prior,
)
from ..likelihood.joint import NoiseModel, joint_log_likelihood
from ..priors.modes import PriorMode, PriorSpec, build_prior_spec
from .base import (
    BayesianCalibrator,
    ELBOTolerance,
    JointObservation,
    Posterior,
    _kl_diag_gaussian,
)


@dataclass(frozen=True)
class ClementsMesh:
    """Topology of a Clements column-by-column MZI mesh.

    `pair_layers[k]` is a list of (i, i+1) row indices for column k. For
    N modes the mesh has N columns alternating even/odd offsets and
    N(N-1)/2 MZIs total, giving N(N-1) calibration phases (θ, φ per MZI).

    Parameter packing convention (enforced here and documented once):
      params[0 : n_mzi]           = θ phases, layer-major then intra-layer
      params[n_mzi : 2*n_mzi]     = φ phases, same ordering
    Callers must use `ClementsMesh.split_params` to avoid silent misalignment.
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
                f"expected {self.n_params} params for {self.n_modes}-mode mesh, got {params.shape[-1]}"
            )
        theta = params[..., : self.n_mzi]
        phi = params[..., self.n_mzi :]
        return theta, phi

    def column_block_indices(self) -> list[torch.Tensor]:
        """Indices into the flat 240-vector for each column's (θ, φ) block.

        Block k covers the M_k MZIs in column k. Because `params[0:n_mzi]`
        is θ layer-major and `params[n_mzi:2*n_mzi]` is φ layer-major
        (same ordering), the block's indices are:
            [ptr_k, ptr_k+1, ..., ptr_k+M_k-1,                    # θ slots
             ptr_k+n_mzi, ptr_k+1+n_mzi, ..., ptr_k+M_k-1+n_mzi]  # φ slots
        where `ptr_k = Σ_{k'<k} M_{k'}`. Each block is therefore 2·M_k
        params wide, with no overlap between blocks. Returned tensors are
        int64 so they can be used as fancy-index into flat param vectors.
        """
        n_mzi = self.n_mzi
        blocks: list[torch.Tensor] = []
        ptr = 0
        for layer in self.pair_layers:
            M = len(layer)
            theta_idx = torch.arange(ptr, ptr + M, dtype=torch.long)
            phi_idx = torch.arange(ptr + n_mzi, ptr + n_mzi + M, dtype=torch.long)
            blocks.append(torch.cat([theta_idx, phi_idx], dim=0))
            ptr += M
        return blocks


def build_clements_mesh(n_modes: int) -> ClementsMesh:
    """Standard Clements decomposition: N columns, alternating offsets.

    Column k (0-indexed, k < N):
      - k even: pairs (0,1), (2,3), ..., (2*floor(N/2)-2, 2*floor(N/2)-1)
      - k odd : pairs (1,2), (3,4), ..., last pair is (2*ceil(N/2)-3, ...)
    """
    if n_modes < 2:
        raise ValueError(f"Clements mesh requires n_modes >= 2, got {n_modes}")
    layers: list[tuple[tuple[int, int], ...]] = []
    for k in range(n_modes):
        start = 0 if (k % 2 == 0) else 1
        pairs = tuple((i, i + 1) for i in range(start, n_modes - 1, 2))
        layers.append(pairs)
    return ClementsMesh(n_modes=n_modes, pair_layers=tuple(layers))


def mzi_block(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """2×2 unitary block for one MZI.

    Convention:
      U = [[e^{iφ} cos(θ/2),   i sin(θ/2)],
           [i e^{iφ} sin(θ/2), cos(θ/2)]]

    θ and φ are real scalars or broadcast-compatible tensors. Returns a
    (..., 2, 2) complex64 tensor.
    """
    c = torch.cos(0.5 * theta).to(torch.complex64)
    s = torch.sin(0.5 * theta).to(torch.complex64)
    ejphi = torch.exp(1j * phi.to(torch.complex64))
    row0 = torch.stack([ejphi * c, 1j * s], dim=-1)
    row1 = torch.stack([1j * ejphi * s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def clements_unitary(mesh: ClementsMesh, params: torch.Tensor) -> torch.Tensor:
    """Apply the Clements mesh to an identity and return the unitary.

    Differentiable — gradients flow through θ and φ. Works on CPU or CUDA
    depending on `params.device`. The returned tensor has dtype
    complex64 regardless of the input dtype (phases are expected in
    float32/64).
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
            # Write the 2x2 block into positions (i,i), (i,j), (j,i), (j,j)
            layer = layer.clone()
            layer[i, i] = block[0, 0]
            layer[i, j] = block[0, 1]
            layer[j, i] = block[1, 0]
            layer[j, j] = block[1, 1]
        U = layer @ U
    return U


def intensity_from_unitary(U: torch.Tensor, input_field: torch.Tensor) -> torch.Tensor:
    """|U @ E_in|^2 per output port, real-valued."""
    out_field = U @ input_field.to(torch.complex64)
    return (out_field.real ** 2 + out_field.imag ** 2)


def batched_probe_intensity(
    U: torch.Tensor, probe_powers: torch.Tensor
) -> torch.Tensor:
    """Per-probe output intensity for a batch of input-power probes.

    `probe_powers`: (K, n_modes) real non-negative per-port power. Each
    probe is converted to a zero-phase field ``E_k = sqrt(p_k)`` and
    pushed through the mesh. Returns a real (K, n_modes) intensity tensor
    matching the `measure_probe_statistics` convention in probe.py.
    """
    probe_fields = probe_powers.clamp_min(0.0).sqrt().to(torch.complex64)
    out_fields = (U @ probe_fields.t()).t()
    return out_fields.real.pow(2) + out_fields.imag.pow(2)


@dataclass
class ClementsCalibrator(BayesianCalibrator):
    """Pilot-architecture Bayesian calibrator for a Clements MZI mesh.

    The forward model is:
        z ∈ R^{N(N-1)}  =  calibration phases (θ and φ stacked)
        U = clements_unitary(mesh, z)
        predicted_intensity = |U @ E_in|^2
    Observation model is a NoiseModel (characterized sigma), not hand-
    tuned scalars. Prior is a PriorSpec produced by `physics_prior`.

    Only the intensity channel is wired up in this pilot. Probe-power
    and label factors can be added by subclassing and extending
    `_forward_fields`.
    """

    mesh: ClementsMesh
    input_field: torch.Tensor
    noise: NoiseModel
    prior_mean_fab: torch.Tensor
    prior_std_fab: torch.Tensor

    def physics_prior(self, mode: PriorMode) -> PriorSpec:
        return build_prior_spec(self.prior_std_fab, mode=mode, mean=self.prior_mean_fab)

    def likelihood(self, params: torch.Tensor, obs: JointObservation) -> Distribution:
        U = clements_unitary(self.mesh, params)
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
                "ClementsCalibrator requires either probe_powers+probe_mean "
                "or intensity_mean on the JointObservation."
            )
        if observed_var is not None:
            sigma = observed_var.sqrt().clamp_min(1e-12)
        else:
            read_var = self.noise.intensity_sigma.pow(2).expand(pred.shape)
            if self.noise.shot_coeff is None:
                sigma = read_var.sqrt().clamp_min(1e-12)
            else:
                # Plug the OBSERVED intensity (not predicted) into the shot
                # term. Using predicted creates an ELBO-cheating attractor
                # at pred≈0 where σ shrinks and NLL drops simultaneously.
                shot_var = self.noise.shot_coeff * observed_mean.clamp_min(0.0)
                sigma = (read_var + shot_var).sqrt().clamp_min(1e-12)
        return Independent(Normal(pred, sigma), reinterpreted_batch_ndims=pred.dim())

    def variational_family(self, prior: PriorSpec) -> tuple[torch.Tensor, torch.Tensor]:
        """Initialize VI params from the prior mean, but with a FIXED init std.

        We deliberately do NOT initialize log_std from prior.std. That would
        make WEAK_GAUSSIAN (std≈0.91 RMS) and NO_PRIOR (std≈3.64) start at
        dramatically different posterior widths than FABRICATION_SCALE (θ≈0.1,
        φ≈1.8), confounding "prior effect on inference" with "init effect on
        the optimizer's starting basin". Using a fixed small init means all
        modes begin at the same variational width and any divergence in the
        final posterior is attributable to the prior via the ELBO's KL term,
        not to where we dropped the optimizer.

        `init_std` is intentionally small (0.1 rad) so the optimizer expands
        outward — this matches standard practice (Pyro's AutoNormal default)
        and avoids the "prior-width as init" footgun identified in the
        clean-methodology audit.
        """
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
        """Fit the variational posterior for one window.

        `vi_generator` seeds the MC `eps` stream inside the ELBO. Pass a
        deterministically-seeded generator per (seed, snr, window) so that
        different (prior_mode, transition_mode) cells in the same cell
        consume an identical eps sequence — this is what makes the paired
        comparison claim honest. If None, the global torch RNG is used.

        `init_std_override` (optional) replaces the default 0.1 fixed init
        for q_std — use to test VI warm-start policies (e.g. init from
        drift-step width or prior.std). Must broadcast against init_mean.
        The fixed-0.1 default stays in `variational_family` so §1/§2.2
        cross-mode comparisons remain honest when this kwarg is None.

        `n_iekf` >= 1 enables the iterated-EKF outer loop. Round 1 is the
        standard VI fit (init_mean = prior.mean). Round t > 1 restarts
        VI from the previous round's posterior (mean, std), which is the
        VI analog of re-linearising h(z) at z_hat_{t-1}: the gradient is
        evaluated at a better center, so the Gaussian-MF approximation
        bias (|Δz|² curvature term) relaxes iteratively. Same prior, same
        likelihood, same tolerance — only the optimiser warm-start changes.
        Loop terminates when ‖μ_t − μ_{t−1}‖_∞ < `iekf_tol` rad or after
        `n_iekf` rounds. `n_iekf=1` reproduces the original single-shot VI.

        `vi_family` selects the variational family: 'meanfield' (default,
        unchanged single-diag-Gaussian behaviour) or 'blockdiag' (one
        lower-triangular Cholesky factor per Clements column block). The
        blockdiag family captures within-column θ/φ correlations while
        leaving between-column parameters independent — this targets the
        MF Tierney–Kadane bias O(σ²·∂²log ℓ/∂z_i∂z_j) on correlated dims
        without paying for a full 240×240 Cholesky. Not compatible with
        n_iekf > 1 (they solve orthogonal problems).
        """
        init_mean, init_log_std = self.variational_family(prior)
        if init_std_override is not None:
            init_std = torch.as_tensor(init_std_override, dtype=init_log_std.dtype)
            init_log_std = torch.log(init_std.clamp_min(1e-6))

        use_probe = obs.probe_powers is not None and obs.probe_mean is not None

        if vi_family not in ("meanfield", "blockdiag"):
            raise ValueError(
                f"vi_family must be 'meanfield' or 'blockdiag', got {vi_family!r}"
            )

        if vi_family == "blockdiag":
            return self._fit_window_blockdiag(
                obs=obs,
                prior=prior,
                tolerance=tolerance,
                init_mean=init_mean,
                init_log_std=init_log_std,
                use_probe=use_probe,
                lr=lr,
                n_mc=n_mc,
                vi_generator=vi_generator,
            )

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
                U = clements_unitary(self.mesh, z)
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

    def _fit_window_blockdiag(
        self,
        *,
        obs: JointObservation,
        prior: PriorSpec,
        tolerance: ELBOTolerance,
        init_mean: torch.Tensor,
        init_log_std: torch.Tensor,
        use_probe: bool,
        lr: float,
        n_mc: int,
        vi_generator: torch.Generator | None,
    ) -> Posterior:
        """Structured-VI path: one Cholesky factor per Clements column.

        Per-block init: L_b = diag(exp(init_log_std_b)), off-diagonal = 0.
        Starting isotropic (no off-diag) means the first step is exactly
        the MF ELBO gradient; off-diag mass is grown only if it helps the
        likelihood term enough to overcome the log|L| KL cost.

        The block Cholesky is kept in flat (log_diag, off_tril) tensors
        so Adam can own them as two torch Parameters; the per-step
        reassembly via `make_block_L` is cheap at d_b ≤ 16. The MC draw
        consumes the same `vi_generator` stream as meanfield so paired
        seeds line up, but each step draws (n_mc, d) eps — identical
        shape to meanfield — and splits by block indices.
        """
        block_indices = self.mesh.column_block_indices()
        block_sizes = [int(idx.numel()) for idx in block_indices]
        d_total = sum(block_sizes)
        if d_total != self.mesh.n_params:
            raise RuntimeError(
                f"column block sizes sum to {d_total} != mesh.n_params={self.mesh.n_params}"
            )

        # Flat (log_diag, off_tril) init. log_diag concatenates per-block
        # slices of init_log_std (which is per-parameter already). off_tril
        # starts at zero so the opt begins at a diagonal-equivalent posterior.
        log_diag_parts = [init_log_std[idx] for idx in block_indices]
        init_log_diag_flat = torch.cat(log_diag_parts, dim=0).clone()
        n_off_total = sum(d_b * (d_b - 1) // 2 for d_b in block_sizes)
        init_off_tril_flat = torch.zeros(
            n_off_total, dtype=init_mean.dtype, device=init_mean.device
        )

        def elbo_fn(
            q_mean: torch.Tensor, L_blocks: list[torch.Tensor]
        ) -> torch.Tensor:
            # Sample eps in the MF-compatible shape (n_mc, d) to keep the
            # generator stream aligned with meanfield. Within each MC draw,
            # slice out block-ε and form z_b = μ_b + L_b ε_b.
            eps = torch.randn(
                (n_mc,) + q_mean.shape,
                device=q_mean.device,
                dtype=q_mean.dtype,
                generator=vi_generator,
            )
            lls = []
            for i in range(n_mc):
                z = q_mean.clone()
                for b, L_b in enumerate(L_blocks):
                    idx = block_indices[b]
                    eps_b = eps[i, idx]
                    delta_b = L_b @ eps_b
                    z = z.index_copy(0, idx, q_mean[idx] + delta_b)
                U = clements_unitary(self.mesh, z)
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
            kl = kl_block_diag_to_diag_prior(
                q_mean, L_blocks, block_indices, prior.mean, prior.std
            )
            return ell - kl

        mean, L_blocks_star, report = fit_vi_blockdiag(
            init_mean=init_mean,
            init_log_diag_flat=init_log_diag_flat,
            init_off_tril_flat=init_off_tril_flat,
            block_sizes=block_sizes,
            elbo_fn=elbo_fn,
            tolerance=tolerance,
            lr=lr,
        )

        # Build full-d marginal std from per-block Σ_b[i,i] = Σ_k L_b[i,k]².
        std = torch.zeros_like(mean)
        per_block_diag = block_diag_cov_diag(L_blocks_star)
        for idx, diag_b in zip(block_indices, per_block_diag):
            std = std.index_copy(0, idx, diag_b.clamp_min(0.0).sqrt())

        # Tag the report with the family so callers can tell what was run.
        report.reason = f"{report.reason} | vi_family=blockdiag"

        return Posterior(
            mean=mean,
            std=std,
            prior=prior,
            convergence=report,
            block_chol=L_blocks_star,
            block_indices=block_indices,
        )

    def fit_mhe(
        self,
        obs_list: list[JointObservation],
        u_list: list[torch.Tensor],
        prior_start: "PriorSpec",
        drift_std: torch.Tensor,
        control_std: torch.Tensor,
        tolerance: ELBOTolerance,
        *,
        lr: float = 5e-3,
        init_means: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, Any]:
        """Moving-horizon joint MAP estimate of z_{w-K+1}..z_w.

        Minimises:
            Σ_{k=0..K-1} ½‖y_k − h(z_k)‖²_{Σ_obs(I_obs_k)⁻¹}
          + Σ_{k=1..K-1} ½‖z_k − z_{k-1} − u_{k-1}‖²_{Σ_proc⁻¹}
          + ½‖z_0 − μ_prior‖²_{Σ_prior⁻¹}

        where Σ_proc = diag(drift_std² + control_std²) is the single-step
        transition noise and h(z_k) = |U(z_k) E_in|² is the anchor-probe
        forward. The observation noise at each k uses the same
        heteroscedastic model as :meth:`likelihood`: σ² = intensity_sigma²
        + shot_coeff · max(I_obs_k, 0). This is MAP-only — no variational
        std across time — because the primary use case is to return the
        final-block mean z_w to the controller. Per-coord σ for downstream
        shrinkage are computed afterwards via a short `fit_window` re-run
        anchored at the MHE-estimated z_w (same API surface as `fit_window`
        so callers can interoperate).

        Parameters
        ----------
        obs_list : list of JointObservation, length K, oldest-first
            Buffered intensity observations for windows w-K+1..w.
        u_list : list of torch.Tensor, length K-1
            Committed control increments u_k (what landed on hardware
            between window k and k+1). u_list[0] = u_{w-K+1} → z_{w-K+2}.
        prior_start : PriorSpec
            Prior on z_0 := z_{w-K+1}. Typically the same prior used for
            the single-window fit at that window (PHYSICS_RELAY propagated
            from posterior_{w-K}).
        drift_std, control_std : torch.Tensor (n_params,)
            Per-coord drift step std and control std. Process noise =
            √(drift_std² + control_std²) per step.
        tolerance : ELBOTolerance
            Early-stop criterion for the Adam inner loop.
        init_means : optional list of Tensor
            Warm-start for each z_k block. If None, initialise z_0 =
            prior_start.mean and z_k = z_{k-1} + u_{k-1}.

        Returns
        -------
        z_w : torch.Tensor, shape (n_params,)
            MAP estimate of the final-timestep phases (latest block).
        info : dict
            Diagnostic fields (steps, converged flag, final loss,
            per-block norms) — mirrors VIConvergenceReport at coarse
            granularity plus MHE-specific keys.
        """
        K = len(obs_list)
        if K < 1:
            raise ValueError(f"obs_list must be non-empty, got K={K}")
        if len(u_list) != K - 1:
            raise ValueError(
                f"u_list length must be K-1={K - 1}, got {len(u_list)}"
            )

        n_params = prior_start.mean.numel()
        proc_var = (drift_std.pow(2) + control_std.pow(2)).clamp_min(1e-12)
        # Initial z trajectory: z_0 = prior.mean; z_k = z_{k-1} + u_{k-1}
        if init_means is None:
            z_blocks = [prior_start.mean.detach().clone()]
            for k in range(K - 1):
                z_blocks.append(z_blocks[-1] + u_list[k].detach())
        else:
            if len(init_means) != K:
                raise ValueError(
                    f"init_means length must be K={K}, got {len(init_means)}"
                )
            z_blocks = [m.detach().clone() for m in init_means]
        init_z_flat = torch.cat(z_blocks, dim=0)

        # Precompute per-window observation tensors — kept fixed during opt.
        # We pre-capture observed_mean (for shot-noise sigma) and the target
        # tensor (for the residual) once per window.
        obs_targets = []
        obs_sigmas = []
        use_probe_list = []
        for k, obs in enumerate(obs_list):
            use_probe = obs.probe_powers is not None and obs.probe_mean is not None
            use_probe_list.append(use_probe)
            if use_probe:
                observed_mean = obs.probe_mean
                observed_var = obs.probe_var
            elif obs.intensity_mean is not None:
                observed_mean = obs.intensity_mean
                observed_var = obs.intensity_var
            else:
                raise ValueError(
                    "ClementsCalibrator.fit_mhe requires intensity_mean or "
                    "probe_mean on every JointObservation"
                )
            if observed_var is not None:
                sigma = observed_var.sqrt().clamp_min(1e-12)
            else:
                read_var = self.noise.intensity_sigma.pow(2).expand(
                    observed_mean.shape
                )
                if self.noise.shot_coeff is None:
                    sigma = read_var.sqrt().clamp_min(1e-12)
                else:
                    shot_var = self.noise.shot_coeff * observed_mean.clamp_min(0.0)
                    sigma = (read_var + shot_var).sqrt().clamp_min(1e-12)
            obs_targets.append(observed_mean.detach())
            obs_sigmas.append(sigma.detach())

        # Cache u and prior tensors outside the closure.
        u_tensor_list = [u.detach() for u in u_list]
        prior_mean = prior_start.mean.detach()
        prior_std = prior_start.std.detach().clamp_min(1e-12)

        def neg_log_posterior(z_flat: torch.Tensor) -> torch.Tensor:
            total = z_flat.new_zeros(())
            for k in range(K):
                z_k = z_flat[k * n_params : (k + 1) * n_params]
                U = clements_unitary(self.mesh, z_k)
                if use_probe_list[k]:
                    pred = batched_probe_intensity(U, obs_list[k].probe_powers)
                else:
                    pred = intensity_from_unitary(U, self.input_field)
                resid = (pred - obs_targets[k]) / obs_sigmas[k]
                total = total + 0.5 * (resid * resid).sum()
            # Process-noise terms linking successive blocks.
            for k in range(1, K):
                z_prev = z_flat[(k - 1) * n_params : k * n_params]
                z_cur = z_flat[k * n_params : (k + 1) * n_params]
                delta = (z_cur - z_prev) - u_tensor_list[k - 1]
                total = total + 0.5 * ((delta * delta) / proc_var).sum()
            # Prior on z_0.
            z0 = z_flat[0:n_params]
            total = total + 0.5 * (((z0 - prior_mean) / prior_std) ** 2).sum()
            return total

        z_star_flat, report = fit_mhe_map(
            init_z_flat, neg_log_posterior, tolerance, lr=lr,
        )
        z_w = z_star_flat[(K - 1) * n_params : K * n_params].detach()
        info = {
            "K": int(K),
            "converged": bool(report.converged),
            "steps": int(report.steps_taken),
            "final_loss": float(-report.final_elbo),
            "reason": str(report.reason),
            "z_blocks": [
                z_star_flat[k * n_params : (k + 1) * n_params].detach()
                for k in range(K)
            ],
        }
        return z_w, info

    def posterior_diagnostics(self, posterior: Posterior) -> dict[str, Any]:
        """Posterior geometry metrics, reported per-block (θ / φ) AND full.

        The PREREG (§1) names "posterior entropy of θ_dyn residuals" as the
        primary metric, so we must not collapse θ and φ into a single 56-dim
        scalar: φ has a non-informative fabrication prior (≈π/√3 rad) whose
        huge contribution would drown out θ's small FABRICATION_SCALE effect
        in the full-vector entropy. The φ block is reported alongside for
        completeness, but H1/H3 tests consume `entropy_theta` specifically.
        """
        diags = summarize_posterior(posterior.mean, posterior.std, posterior.prior)
        theta_std, phi_std = self.mesh.split_params(posterior.std)
        H_theta, H_theta_per_dim = posterior_entropy(theta_std)
        H_phi, H_phi_per_dim = posterior_entropy(phi_std)
        return {
            # θ_dyn block — PREREG §1 primary metric.
            "entropy_theta": H_theta,
            "entropy_theta_per_dim": H_theta_per_dim,
            # φ block — reported alongside but not the primary metric.
            "entropy_phi": H_phi,
            "entropy_phi_per_dim": H_phi_per_dim,
            # Full 56-dim — kept for backward compatibility with smoke-test
            # dashboards. Do not use for primary H1/H3 inference.
            "entropy_nats": diags.entropy_nats,
            "entropy_per_dim": diags.entropy_per_dim,
            "kl_q_p": diags.kl_q_p,
            "effective_dim": diags.effective_dim,
            "bimodality": diags.bimodality,
        }

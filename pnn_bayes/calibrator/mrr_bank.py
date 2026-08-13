"""MRR add-drop weight-bank Bayesian calibrator.

Forward model (single heater-control latent θ per ring — no φ like MZI):

    θ_eff  = thermal_kernel @ θ_flat                  # flattened crosstalk
    λ_res  = λ_c + detuning_scale · tanh(θ_eff)       # resonance shift
    Δ      = λ_col - λ_res                            # per-channel detuning
    L      = 1 / (1 + (Δ / γ)²)                       # Lorentzian drop
    T      = t_min + (t_max - t_min) · L              # per-ring transmission
    y      = (x · (T · row_attn)^T) · detector_gain   # photodetected intensity

Calibration latent:
    z = flatten(θ) ∈ R^{rows·cols}
All other quantities (thermal_kernel, row_attn, detector_gain, λ grid,
Q, detuning_scale_nm, crosstalk strength) are fixed physical constants
per chip — see MRRPhysicsConfig.

Prior:
    The caller builds `prior_mean_fab` / `prior_std_fab` via
    `src.priors.build_mrr_fabrication_prior`, which mirrors the Clements
    DC-coupler `dc_theta_cpl_prior_fit.json` → `fab_std` flow:
    fabrication MC samples (radius/width/height/n_eff) are pushed forward
    to a residual-resonance σ_λ (after folding to ±FSR/2 for the in-comb
    fine-trim regime), then linearised through the tanh forward at θ=0
    using `detuning_scale_nm` to give σ_θ broadcast across all rings.
    `detuning_scale_nm` itself is a *forward-model device constant* — the
    heater's tuning range from the chip datasheet, NOT a prior parameter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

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


@dataclass(frozen=True)
class MRRPhysicsConfig:
    """Fixed physical constants of an MRR add-drop weight bank.

    Defaults reproduce the legacy `baseline_architectures/mrr_bank_cross.py`
    behavior verbatim. `detuning_scale_nm` is the *heater tuning range*
    (a device constant from the chip datasheet, not a prior parameter);
    the fabrication-induced σ_θ used as the prior std is built separately
    by `src.priors.build_mrr_fabrication_prior`.
    """

    # NOTE (S11.14.5 audit): `transmission_matrix` evaluates
    # lorentz = 1/(1+(δ/γ)²) with γ = λ/q_factor, so γ acts as the
    # HALF-width — the modeled lineshape has FWHM = 2λ/q_factor, i.e. an
    # effective quality factor Q_eff = q_factor/2 (= 4500 at the default).
    # The modeled ring is physically valid at Q_eff; only the parameter
    # NAME overstates it. Kept as-is because changing the formula would
    # invalidate every pretrained checkpoint trained through this
    # forward; paper text must quote Q_eff or define γ as the half-width.
    q_factor: float = 9000.0
    center_wavelength_nm: float = 1550.0
    # FSR at nominal R0=3.1153 µm (λ²/(2π·R·n_g) with n_g=2.1 at 1550 nm).
    # Must match the radius used by the fabrication MC in
    # fabricated_prior/n_eff.py — σ_θ from build_mrr_fabrication_prior is
    # only faithful when the two FSRs agree.
    # NOTE (S11.14.5 audit): the geometry/LUT chain is silicon-platform
    # (n_eff0=2.059 at 400x180 nm exceeds the Si3N4 core index, R=3.1 µm
    # is sub-SiN-bend-radius); n_g=2.1≈n_eff is a no-dispersion
    # approximation. The dispersion-corrected chain (n_g=4.2 ⇒ FSR≈28.8 nm,
    # σ_θ 0.579→0.284) ships as mrr_prior_samples_si_ng4p2.npz; the legacy
    # values are retained as the conservative (wider-prior) tier.
    fsr_nm: float = 58.7
    channel_span_nm: float = 0.8

    t_min: float = 0.02
    t_max: float = 0.98

    # Heater tuning range — set to accommodate the post-trim fabrication
    # residual σ_λ ≈ 1.7 nm (UV-trim literature: Atabaki 2013, Carolan
    # 2014). Earlier default 0.22 nm pushed σ_θ to ~50 and saturated tanh;
    # 3.0 nm keeps σ_θ ≈ 0.58, inside the linearisation regime.
    detuning_scale_nm: float = 3.0

    linewidth_scale: float = 1.0

    thermal_crosstalk_strength: float = 0.06
    thermal_crosstalk_decay: float = 1.2

    row_path_loss_db: float = 0.15
    col_path_loss_db: float = 0.15

    detector_gain_mean: float = 1.0
    detector_gain_std: float = 0.03

    input_power_scale: float = 1.0

    eps: float = 1e-8


@dataclass
class MRRBankTopology:
    """Static per-chip topology and routing tensors.

    Built once from `MRRPhysicsConfig` + (rows, cols) + a seeded generator
    (so detector-gain realizations are reproducible). Consumed by
    `mrr_bank_forward`. The calibration latent θ is NOT stored here — it
    is passed into the forward as `params` so the same topology can be
    evaluated under {ideal, drifted, calibrated} θ-vectors.
    """

    rows: int
    cols: int
    physics: MRRPhysicsConfig
    thermal_kernel: torch.Tensor    # (rows·cols, rows·cols)
    row_atten_forward: torch.Tensor  # (rows, cols)
    lambda_in_nm: torch.Tensor       # (cols,)
    detector_gain_forward: torch.Tensor  # (rows,)

    @property
    def n_params(self) -> int:
        return self.rows * self.cols


def _build_thermal_kernel(rows: int, cols: int, physics: MRRPhysicsConfig, device: torch.device) -> torch.Tensor:
    """Exponential-decay crosstalk on Manhattan distance (legacy convention)."""
    n = rows * cols
    kernel = torch.zeros(n, n, device=device)
    for r1 in range(rows):
        for c1 in range(cols):
            i = r1 * cols + c1
            for r2 in range(rows):
                for c2 in range(cols):
                    j = r2 * cols + c2
                    if i == j:
                        kernel[i, j] = 1.0
                    else:
                        dist = abs(r1 - r2) + abs(c1 - c2)
                        kernel[i, j] = (
                            physics.thermal_crosstalk_strength
                            * math.exp(-physics.thermal_crosstalk_decay * dist)
                        )
    return kernel


def _build_path_attenuation(rows: int, cols: int, physics: MRRPhysicsConfig, device: torch.device) -> torch.Tensor:
    """Forward-direction routing attenuation in dB → linear per (row, col)."""
    attn = torch.zeros(rows, cols, device=device)
    for i in range(rows):
        for j in range(cols):
            loss_db = j * physics.row_path_loss_db + i * physics.col_path_loss_db
            attn[i, j] = 10.0 ** (-loss_db / 10.0)
    return attn


def _build_channel_wavelengths(cols: int, physics: MRRPhysicsConfig, device: torch.device) -> torch.Tensor:
    if cols == 1:
        return torch.tensor([physics.center_wavelength_nm], dtype=torch.float32, device=device)
    span = physics.channel_span_nm
    return torch.linspace(
        physics.center_wavelength_nm - span / 2.0,
        physics.center_wavelength_nm + span / 2.0,
        steps=cols,
        dtype=torch.float32,
        device=device,
    )


def build_mrr_bank_topology(
    rows: int,
    cols: int,
    *,
    physics: MRRPhysicsConfig | None = None,
    device: torch.device | None = None,
    generator: torch.Generator | None = None,
) -> MRRBankTopology:
    """Construct a reproducible MRR bank topology.

    `generator` seeds the detector-gain realization so that the same
    (rows, cols, physics, generator-seed) tuple always yields the same
    topology — required for paired-bootstrap honesty.
    """
    if physics is None:
        physics = MRRPhysicsConfig()
    if device is None:
        device = torch.device("cpu")
    thermal = _build_thermal_kernel(rows, cols, physics, device)
    row_attn = _build_path_attenuation(rows, cols, physics, device)
    lam = _build_channel_wavelengths(cols, physics, device)
    dg = torch.normal(
        mean=physics.detector_gain_mean,
        std=physics.detector_gain_std,
        size=(rows,),
        device=device,
        generator=generator,
    ).clamp_min(0.5)
    return MRRBankTopology(
        rows=rows,
        cols=cols,
        physics=physics,
        thermal_kernel=thermal,
        row_atten_forward=row_attn,
        lambda_in_nm=lam,
        detector_gain_forward=dg,
    )


def transmission_matrix(topology: MRRBankTopology, params: torch.Tensor) -> torch.Tensor:
    """Lorentzian transmission T ∈ (t_min, t_max) of shape (rows, cols).

    `params` is a flat vector of length `rows·cols` (row-major packing:
    index = r*cols + c). Differentiable through θ.
    """
    if params.shape[-1] != topology.n_params:
        raise ValueError(
            f"expected {topology.n_params} params for {topology.rows}x{topology.cols} bank, got {params.shape[-1]}"
        )
    physics = topology.physics
    theta_eff = topology.thermal_kernel @ params
    theta_eff = theta_eff.reshape(topology.rows, topology.cols)

    gamma_nm = (physics.center_wavelength_nm / physics.q_factor) * physics.linewidth_scale
    gamma_nm = max(gamma_nm, 1e-6)

    lam = topology.lambda_in_nm.unsqueeze(0).expand(topology.rows, topology.cols)
    lam_res = physics.center_wavelength_nm + physics.detuning_scale_nm * torch.tanh(theta_eff)
    delta = lam - lam_res
    lorentz = 1.0 / (1.0 + (delta / gamma_nm) ** 2)
    T = physics.t_min + (physics.t_max - physics.t_min) * lorentz
    return T.clamp(physics.t_min, physics.t_max)


def mrr_bank_forward(
    topology: MRRBankTopology,
    params: torch.Tensor,
    input_intensity: torch.Tensor,
) -> torch.Tensor:
    """Photodetected intensity at each row output.

    `input_intensity` has shape (cols,) or (batch, cols); returns (rows,)
    or (batch, rows). Matches the legacy `forward_propagate` semantics
    exactly: input scaling → transmission → row attenuation → detector
    gain.
    """
    physics = topology.physics
    x = input_intensity * physics.input_power_scale
    T = transmission_matrix(topology, params)
    T_eff = T * topology.row_atten_forward
    if x.dim() == 1:
        y = T_eff @ x
    else:
        y = x @ T_eff.t()
    return y * topology.detector_gain_forward


@dataclass
class MRRBankCalibrator(BayesianCalibrator):
    """Bayesian calibrator for an MRR add-drop weight bank.

    Same ABC as Clements/Reck — `physics_prior` / `likelihood` /
    `variational_family` / `fit_window` / `posterior_diagnostics`.
    Posterior diagnostics report θ-block metrics only (no φ block — MRR
    latent is θ-only).
    """

    topology: MRRBankTopology
    input_intensity: torch.Tensor
    noise: NoiseModel
    prior_mean_fab: torch.Tensor
    prior_std_fab: torch.Tensor

    def physics_prior(self, mode: PriorMode) -> PriorSpec:
        return build_prior_spec(self.prior_std_fab, mode=mode, mean=self.prior_mean_fab)

    def likelihood(self, params: torch.Tensor, obs: JointObservation) -> Distribution:
        if obs.probe_powers is not None and obs.probe_mean is not None:
            pred = mrr_bank_forward(self.topology, params, obs.probe_powers)
            observed_var = obs.probe_var
            observed_mean = obs.probe_mean
        elif obs.intensity_mean is not None:
            pred = mrr_bank_forward(self.topology, params, self.input_intensity)
            observed_var = obs.intensity_var
            observed_mean = obs.intensity_mean
        else:
            raise ValueError(
                "MRRBankCalibrator requires either probe_powers+probe_mean "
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
    ) -> Posterior:
        init_mean, init_log_std = self.variational_family(prior)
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
                if use_probe:
                    pred_probe = mrr_bank_forward(self.topology, z, obs.probe_powers)
                    pred_intensity = None
                else:
                    pred_probe = None
                    pred_intensity = mrr_bank_forward(self.topology, z, self.input_intensity)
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

        mean, std, report = fit_vi(init_mean, init_log_std, elbo_fn, tolerance, lr=lr)
        return Posterior(mean=mean, std=std, prior=prior, convergence=report)

    def posterior_diagnostics(self, posterior: Posterior) -> dict[str, Any]:
        diags = summarize_posterior(posterior.mean, posterior.std, posterior.prior)
        H_theta, H_theta_per_dim = posterior_entropy(posterior.std)
        return {
            "entropy_theta": H_theta,
            "entropy_theta_per_dim": H_theta_per_dim,
            "entropy_nats": diags.entropy_nats,
            "entropy_per_dim": diags.entropy_per_dim,
            "kl_q_p": diags.kl_q_p,
            "effective_dim": diags.effective_dim,
            "bimodality": diags.bimodality,
        }


def mrr_bank_forward_signed(
    topology: MRRBankTopology,
    params_pos: torch.Tensor,
    params_neg: torch.Tensor,
    input_intensity: torch.Tensor,
) -> torch.Tensor:
    """Signed dual-bank MRR forward: (y_pos - y_neg) photodetected difference.

    Represents a two-crossbar broadcast-and-weight layer (Tait et al. 2017,
    Nahmias et al. 2019) where the positive and negative banks share the
    same chip-level physics (Q, FSR, detuning_scale, thermal kernel,
    routing, detector gain realization) but carry independent heater
    states θ_pos and θ_neg. The electrical output is the photodetected
    difference, which breaks the positivity barrier of a single passive
    MRR bank (which can only implement entrywise-positive mixing).

    Both params_pos and params_neg have shape (rows·cols,); input and
    output follow the same batching rules as `mrr_bank_forward`.
    """
    y_pos = mrr_bank_forward(topology, params_pos, input_intensity)
    y_neg = mrr_bank_forward(topology, params_neg, input_intensity)
    return y_pos - y_neg


@dataclass
class SignedMRRBankCalibrator(BayesianCalibrator):
    """Bayesian calibrator for a signed dual-bank MRR layer.

    State dimension is 2·rows·cols (first half = θ_pos, second half =
    θ_neg). Same ABC as the single-bank calibrator. Each fabrication /
    drift / noise assumption is replicated across the two banks:
    independent θ per bank, shared physics.

    Observations: two probe sets, one per bank. `obs.probe_mean` (and
    `obs.probe_var`) stack as `(2, cols, rows)` — first slice is the
    positive bank's response to `obs.probe_powers`, second is the
    negative bank's. The likelihood evaluates both banks via
    `mrr_bank_forward` under the appropriate half of `params`, stacks
    them, and compares to the stacked observation.
    """

    topology: MRRBankTopology
    input_intensity: torch.Tensor
    noise: NoiseModel
    prior_mean_fab: torch.Tensor   # shape (2·rows·cols,) — concat of pos, neg priors
    prior_std_fab: torch.Tensor    # shape (2·rows·cols,) — concat of pos, neg priors
    # Composite-labels channel: if provided, `fit_window` calls this with
    # the per-MC-sample latent z (shape 2·rows·cols,) and expects logits
    # of shape (batch, n_classes) for `obs.labels`. Supplied by the runner
    # as a closure that reassembles the full classifier state (fc1 = z,
    # fc2 = z_ref_fc2) and invokes model.forward on a held label batch.
    # When None (default), the label log-lik term stays zero and the
    # calibrator behaves like the probe-only baseline.
    label_forward_fn: Callable[[torch.Tensor], torch.Tensor] | None = None

    @property
    def n_params_per_bank(self) -> int:
        return self.topology.n_params

    def physics_prior(self, mode: PriorMode) -> PriorSpec:
        return build_prior_spec(self.prior_std_fab, mode=mode, mean=self.prior_mean_fab)

    def _split_params(self, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.n_params_per_bank
        if params.shape[-1] != 2 * n:
            raise ValueError(
                f"expected {2*n} params for signed dual-bank {self.topology.rows}x{self.topology.cols}, "
                f"got {params.shape[-1]}"
            )
        return params[..., :n], params[..., n:]

    def likelihood(self, params: torch.Tensor, obs: JointObservation) -> Distribution:
        theta_pos, theta_neg = self._split_params(params)
        if obs.probe_powers is not None and obs.probe_mean is not None:
            pred_pos = mrr_bank_forward(self.topology, theta_pos, obs.probe_powers)
            pred_neg = mrr_bank_forward(self.topology, theta_neg, obs.probe_powers)
            pred = torch.stack([pred_pos, pred_neg], dim=0)
            observed_var = obs.probe_var
            observed_mean = obs.probe_mean
        elif obs.intensity_mean is not None:
            pred = mrr_bank_forward_signed(
                self.topology, theta_pos, theta_neg, self.input_intensity
            )
            observed_var = obs.intensity_var
            observed_mean = obs.intensity_mean
        else:
            raise ValueError(
                "SignedMRRBankCalibrator requires either probe_powers+probe_mean "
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
    ) -> Posterior:
        init_mean, init_log_std = self.variational_family(prior)
        use_probe = obs.probe_powers is not None and obs.probe_mean is not None
        use_labels = self.label_forward_fn is not None and obs.labels is not None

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
                theta_pos, theta_neg = self._split_params(z)
                if use_probe:
                    pred_pos = mrr_bank_forward(self.topology, theta_pos, obs.probe_powers)
                    pred_neg = mrr_bank_forward(self.topology, theta_neg, obs.probe_powers)
                    pred_probe = torch.stack([pred_pos, pred_neg], dim=0)
                    pred_intensity = None
                else:
                    pred_probe = None
                    pred_intensity = mrr_bank_forward_signed(
                        self.topology, theta_pos, theta_neg, self.input_intensity
                    )
                pred_logits = self.label_forward_fn(z) if use_labels else None
                ll = joint_log_likelihood(
                    obs,
                    predicted_label_logits=pred_logits,
                    predicted_intensity=pred_intensity,
                    predicted_probe=pred_probe,
                    noise=self.noise,
                )
                lls.append(ll.total)
            ell = torch.stack(lls).mean()
            kl = _kl_diag_gaussian(q_mean, q_std, prior.mean, prior.std)
            return ell - kl

        mean, std, report = fit_vi(init_mean, init_log_std, elbo_fn, tolerance, lr=lr)
        return Posterior(mean=mean, std=std, prior=prior, convergence=report)

    def posterior_diagnostics(self, posterior: Posterior) -> dict[str, Any]:
        diags = summarize_posterior(posterior.mean, posterior.std, posterior.prior)
        H_theta, H_theta_per_dim = posterior_entropy(posterior.std)
        return {
            "entropy_theta": H_theta,
            "entropy_theta_per_dim": H_theta_per_dim,
            "entropy_nats": diags.entropy_nats,
            "entropy_per_dim": diags.entropy_per_dim,
            "kl_q_p": diags.kl_q_p,
            "effective_dim": diags.effective_dim,
            "bimodality": diags.bimodality,
        }


__all__ = [
    "MRRBankCalibrator",
    "MRRBankTopology",
    "MRRPhysicsConfig",
    "SignedMRRBankCalibrator",
    "build_mrr_bank_topology",
    "mrr_bank_forward",
    "mrr_bank_forward_signed",
    "transmission_matrix",
]

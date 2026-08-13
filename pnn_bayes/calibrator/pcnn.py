"""PCNN (photonic CNN) kernel-bank Bayesian calibrator.

The PCNN optical primitive is a *single convolution kernel* realized as
N_weights parallel add-drop MRR units, each operating at a distinct
wavelength channel. The per-ring transfer produces a **signed** weight
via the balanced combination F = T_drop − T_through. Stacking Cout such
banks gives a photonic conv layer (Huang 2023). Pooling, nonlinearity
and the FC head are digital and live in the task module.

This calibrator covers ONE kernel bank — the optical primitive — so the
§2.3 architecture-agnostic claim holds at the bank level. Task code in
`src/tasks/classification/pcnn_fmnist.py` (TODO, follow-up pass) will
instantiate Cout banks and wire in the digital head.

Forward model for a single bank with n_weights rings at wavelengths
λ = (λ_1, …, λ_N):

    θ_i   = 4π² · neff · r / λ_i + detune_i          (detune_mode="theta")
    c_i   = cos(θ_i)
    D_i   = 1 − 2 t1 t2 α c_i + (t1 t2 α)²
    Td_i  = (1 − t1²)(1 − t2²) α / D_i
    Tt_i  = (t2² α² − 2 t1 t2 α c_i + t1²) / D_i
    F_i   = Td_i − Tt_i                                # signed weight
    y     = x · F                                      # per-patch dot product

Calibration latent z = detune ∈ R^{n_weights}.

Prior: same contract as Clements/Reck/MRRBank — caller builds
`prior_mean_fab` / `prior_std_fab`. The material parameters (neff, radius)
are sourced from the **same FDTD LUT** used by the MRR calibrator
(`fabricated_prior/n_eff/mrr_prior_config.json`) so §2.3 uses a single,
coherent SiN material system across MRR and PCNN architectures. The
add-drop coupler ratios (t1, t2) and round-trip loss (alpha_rt) are
design-level nominals held at Huang 2023 values until a dedicated
add-drop DC FDTD sweep is available; these enter the forward model as
fixed geometry, not as calibration-latent quantities.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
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


# Path to the FDTD-derived SiN MRR material LUT (same file the MRR
# calibrator consumes via src/priors/mrr_resonance.py). Resolved relative
# to the repo root so test / experiment code can override.
_FDTD_LUT_PATH = (
    Path(__file__).resolve().parents[2]
    / "fabricated_prior"
    / "n_eff"
    / "mrr_prior_config.json"
)


@dataclass(frozen=True)
class AddDropMRRPhysics:
    """Fixed add-drop MRR device parameters.

    Default values come from the FDTD-derived SiN LUT
    (`fabricated_prior/n_eff/mrr_prior_config.json`): nominal neff and
    radius match the add-drop MRR stripe used by the MRR calibrator
    (SiN, w=400 nm, h=180 nm, R=3.1153 µm, λ_0=1550 nm). Coupler ratios
    t1 = t2 and round-trip loss alpha_rt are design-level geometry —
    they are not in the fabricated_prior LUT (that sweep covers neff,
    not add-drop coupler geometry) and stay at their Huang 2023
    nominals until a dedicated add-drop DC FDTD pass is added.

    Pass `physics=AddDropMRRPhysics.legacy_huang_soi()` to reproduce the
    pre-SiN SOI configuration (neff=2.4, R=6 µm). For the paper's §2.3
    experiments every code path uses the SiN defaults.
    """

    # SiN FDTD nominals (from mrr_prior_config.json derived_nominal)
    r_m: float = 3.1153e-6
    neff: float = 2.0590510991110818
    # Design-level (add-drop DC coupler + waveguide loss); fixed, not
    # calibration-latent. Room for a future FDTD-derived LUT.
    alpha_rt: float = 0.98
    t1: float = 0.9
    t2: float = 0.9
    detune_mode: str = "theta"  # "theta" or "dneff"

    @classmethod
    def legacy_huang_soi(cls) -> "AddDropMRRPhysics":
        """Pre-2026-04 Huang 2023 SOI defaults (neff=2.4, R=6 µm).

        Retained for reproducing earlier PCNN §2.3 runs; not used by any
        active experiment entrypoint.
        """
        return cls(r_m=6e-6, neff=2.4, alpha_rt=0.98, t1=0.9, t2=0.9)

    @classmethod
    def from_fdtd_lut(
        cls,
        lut_path: str | Path | None = None,
        *,
        alpha_rt: float = 0.98,
        t1: float = 0.9,
        t2: float = 0.9,
        detune_mode: str = "theta",
    ) -> "AddDropMRRPhysics":
        """Build SiN physics from the FDTD LUT config JSON.

        Reads `derived_nominal.neff0` and `nominal_geometry.R0_m` from
        `fabricated_prior/n_eff/mrr_prior_config.json` (or an override
        path). The coupler/loss parameters are passed in because they
        are not part of this LUT.
        """
        path = Path(lut_path) if lut_path is not None else _FDTD_LUT_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"FDTD MRR LUT config not found at {path}. "
                "Re-run fabricated_prior/n_eff_simulation_mrr.py to regenerate."
            )
        with open(path) as f:
            cfg = json.load(f)
        try:
            neff = float(cfg["derived_nominal"]["neff0"])
            r_m = float(cfg["nominal_geometry"]["R0_m"])
        except KeyError as exc:  # pragma: no cover - config shape is stable
            raise KeyError(
                f"FDTD LUT config at {path} missing required key: {exc}"
            ) from None
        return cls(
            r_m=r_m,
            neff=neff,
            alpha_rt=alpha_rt,
            t1=t1,
            t2=t2,
            detune_mode=detune_mode,
        )


@dataclass
class PCNNBankTopology:
    """Static per-bank topology.

    Built once from (n_weights, lambda0_m, span_nm, AddDropMRRPhysics).
    Provides the wavelength grid consumed by `pcnn_bank_forward`.
    """

    n_weights: int
    physics: AddDropMRRPhysics
    lambda_grid_m: torch.Tensor  # (n_weights,), meters

    @property
    def n_params(self) -> int:
        return self.n_weights


def build_pcnn_bank_topology(
    n_weights: int,
    *,
    lambda0_m: float = 1550e-9,
    span_nm: float = 2.0,
    physics: AddDropMRRPhysics | None = None,
    device: torch.device | None = None,
) -> PCNNBankTopology:
    if physics is None:
        physics = AddDropMRRPhysics()
    if device is None:
        device = torch.device("cpu")
    if n_weights == 1:
        lam = torch.tensor([lambda0_m], dtype=torch.float32, device=device)
    else:
        lam = torch.linspace(
            lambda0_m - 0.5 * span_nm * 1e-9,
            lambda0_m + 0.5 * span_nm * 1e-9,
            steps=n_weights,
            dtype=torch.float32,
            device=device,
        )
    return PCNNBankTopology(n_weights=n_weights, physics=physics, lambda_grid_m=lam)


def pcnn_bank_weight_vector(topology: PCNNBankTopology, params: torch.Tensor) -> torch.Tensor:
    """Signed weight vector F ∈ R^{n_weights} from detune latent `params`.

    Differentiable. Matches legacy `AddDropMRRIntensityUnit` +
    `ParallelMRRWeightBank.weight_vector` exactly for `detune_mode="theta"`.
    """
    if params.shape[-1] != topology.n_params:
        raise ValueError(
            f"expected {topology.n_params} detune params for bank, got {params.shape[-1]}"
        )
    phys = topology.physics
    lam = topology.lambda_grid_m
    theta0 = 4.0 * (math.pi ** 2) * phys.neff * phys.r_m / lam
    if phys.detune_mode == "theta":
        theta = theta0 + params
    else:  # "dneff"
        theta = 4.0 * (math.pi ** 2) * (phys.neff + params) * phys.r_m / lam
    c = torch.cos(theta)
    t1 = phys.t1
    t2 = phys.t2
    alpha = phys.alpha_rt
    denom = 1.0 - 2.0 * t1 * t2 * alpha * c + (t1 * t2 * alpha) ** 2
    Tdrop = ((1.0 - t1 ** 2) * (1.0 - t2 ** 2) * alpha) / (denom + 1e-12)
    Tthrough = (t2 ** 2 * alpha ** 2 - 2.0 * t1 * t2 * alpha * c + t1 ** 2) / (denom + 1e-12)
    return Tdrop - Tthrough


def pcnn_bank_forward(
    topology: PCNNBankTopology,
    params: torch.Tensor,
    x_power: torch.Tensor,
) -> torch.Tensor:
    """Per-patch bank output y = x · w where w = pcnn_bank_weight_vector(z).

    `x_power` has shape (n_weights,) or (batch, n_weights). Returns a
    scalar or (batch,) tensor. Signed because F is signed.
    """
    w = pcnn_bank_weight_vector(topology, params)
    if x_power.dim() == 1:
        return (x_power * w).sum()
    return (x_power * w.unsqueeze(0)).sum(dim=1)


# --------------------------------------------------------------------------
# Conv-layer primitive (Huang 2023 §3): Cout parallel kernel banks tiled
# over input patches via im2col. One photonic conv layer = Cout banks ×
# (Cin·K·K) MRRs per bank, sharing the wavelength grid.
# --------------------------------------------------------------------------


@dataclass
class PCNNConvTopology:
    """Static topology for one photonic conv layer.

    Cout kernel banks × Cin·K·K MRRs per bank, sharing a single wavelength
    grid across banks (each MRR in a bank sits at a distinct λ, one λ per
    weight-slot of the convolution kernel). Consumed by
    `pcnn_conv_forward`. Calibration latent is a flat detune vector of
    length `out_channels · in_channels · kernel_size²`.
    """

    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    physics: AddDropMRRPhysics
    lambda_grid_m: torch.Tensor  # (n_weights_per_kernel,), meters

    @property
    def n_weights_per_kernel(self) -> int:
        return self.in_channels * self.kernel_size * self.kernel_size

    @property
    def n_params(self) -> int:
        return self.out_channels * self.n_weights_per_kernel


def build_pcnn_conv_topology(
    *,
    in_channels: int,
    out_channels: int = 64,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    lambda0_m: float = 1550e-9,
    span_nm: float = 2.0,
    physics: AddDropMRRPhysics | None = None,
    device: torch.device | None = None,
) -> PCNNConvTopology:
    """Build a PCNN conv topology with default Huang-2023 geometry.

    Defaults (K=3, pad=1, Cout=64) match Huang §3: N=9 MRRs per bank
    (Cin=1 × 3 × 3), span 2 nm around 1550 nm, radius 6 µm, neff 2.4.
    """
    if physics is None:
        physics = AddDropMRRPhysics()
    if device is None:
        device = torch.device("cpu")
    n_weights = in_channels * kernel_size * kernel_size
    if n_weights == 1:
        lam = torch.tensor([lambda0_m], dtype=torch.float32, device=device)
    else:
        lam = torch.linspace(
            lambda0_m - 0.5 * span_nm * 1e-9,
            lambda0_m + 0.5 * span_nm * 1e-9,
            steps=n_weights,
            dtype=torch.float32,
            device=device,
        )
    return PCNNConvTopology(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        physics=physics,
        lambda_grid_m=lam,
    )


def pcnn_conv_weight_matrix(
    topology: PCNNConvTopology, params: torch.Tensor
) -> torch.Tensor:
    """Signed weight matrix W ∈ R^{Cout × N} from a flat detune vector.

    `params` has shape (Cout·N,), reshaped internally to (Cout, N) with
    N = Cin·K·K. Vectorized — no Python loop over banks or units.
    Matches `pcnn_bank_weight_vector` per-row exactly when detune_mode
    is "theta".
    """
    if params.shape[-1] != topology.n_params:
        raise ValueError(
            f"expected {topology.n_params} detune params for conv topology, "
            f"got {params.shape[-1]}"
        )
    Cout = topology.out_channels
    N = topology.n_weights_per_kernel
    params_2d = params.reshape(Cout, N)
    phys = topology.physics
    lam = topology.lambda_grid_m  # (N,)
    theta0 = 4.0 * (math.pi ** 2) * phys.neff * phys.r_m / lam  # (N,)
    if phys.detune_mode == "theta":
        theta = theta0.unsqueeze(0) + params_2d  # (Cout, N)
    else:  # "dneff"
        theta = 4.0 * (math.pi ** 2) * (phys.neff + params_2d) * phys.r_m / lam.unsqueeze(0)
    c = torch.cos(theta)
    t1 = phys.t1
    t2 = phys.t2
    alpha = phys.alpha_rt
    denom = 1.0 - 2.0 * t1 * t2 * alpha * c + (t1 * t2 * alpha) ** 2
    Tdrop = ((1.0 - t1 ** 2) * (1.0 - t2 ** 2) * alpha) / (denom + 1e-12)
    Tthrough = (t2 ** 2 * alpha ** 2 - 2.0 * t1 * t2 * alpha * c + t1 ** 2) / (denom + 1e-12)
    return Tdrop - Tthrough  # (Cout, N), signed


def pcnn_conv_forward(
    topology: PCNNConvTopology,
    params: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Photonic conv forward: (B, Cin, H, W) → (B, Cout, OH, OW).

    Implementation: im2col (F.unfold) + batched matmul against the signed
    weight matrix W ∈ R^{Cout × N}. Input is clamped to ≥ 0 to match the
    optical-power interpretation of the modulated signal. Output is
    signed (because F = T_drop − T_through is signed).
    """
    if x.dim() != 4:
        raise ValueError(f"expected 4D (B,Cin,H,W) input, got dim={x.dim()}")
    B, Cin, H, W_img = x.shape
    if Cin != topology.in_channels:
        raise ValueError(
            f"expected Cin={topology.in_channels}, got {Cin}"
        )
    x = torch.clamp(x, min=0.0)
    patches = F.unfold(
        x,
        kernel_size=topology.kernel_size,
        stride=topology.stride,
        padding=topology.padding,
    )  # (B, N, L)
    weight_mat = pcnn_conv_weight_matrix(topology, params)  # (Cout, N)
    y = weight_mat @ patches  # (B, Cout, L) via broadcasting
    OH = (H + 2 * topology.padding - topology.kernel_size) // topology.stride + 1
    OW = (W_img + 2 * topology.padding - topology.kernel_size) // topology.stride + 1
    return y.reshape(B, topology.out_channels, OH, OW)


@dataclass
class PCNNKernelCalibrator(BayesianCalibrator):
    """Bayesian calibrator for a single PCNN MRR weight-bank kernel.

    Pilot-level observation model: the calibrator sees per-ring eye-basis
    probes, so `obs.intensity_mean` is the signed weight F_i observed at
    wavelength i under a one-hot probe. This matches the natural probe
    structure described in `src/tasks/utils/probe.py` (eye-basis probe,
    migrated in follow-up).

    A broadcast-input variant that observes weighted-sum outputs for a
    richer probe pattern is a straightforward extension; for migration
    we preserve the simplest and most identifiable eye-basis default.
    """

    topology: PCNNBankTopology
    noise: NoiseModel
    prior_mean_fab: torch.Tensor
    prior_std_fab: torch.Tensor

    def physics_prior(self, mode: PriorMode) -> PriorSpec:
        return build_prior_spec(self.prior_std_fab, mode=mode, mean=self.prior_mean_fab)

    def likelihood(self, params: torch.Tensor, obs: JointObservation) -> Distribution:
        if obs.probe_powers is not None and obs.probe_mean is not None:
            pred = pcnn_bank_forward(self.topology, params, obs.probe_powers)
            observed_var = obs.probe_var
            observed_mean = obs.probe_mean
        elif obs.intensity_mean is not None:
            pred = pcnn_bank_weight_vector(self.topology, params)
            observed_var = obs.intensity_var
            observed_mean = obs.intensity_mean
        else:
            raise ValueError(
                "PCNNKernelCalibrator requires either probe_powers+probe_mean "
                "or intensity_mean (eye-basis F samples)."
            )
        if observed_var is not None:
            sigma = observed_var.sqrt().clamp_min(1e-12)
        else:
            read_var = self.noise.intensity_sigma.pow(2).expand(pred.shape)
            if self.noise.shot_coeff is None:
                sigma = read_var.sqrt().clamp_min(1e-12)
            else:
                # F / weighted-sum outputs can be negative; use |obs| in shot term.
                shot_var = self.noise.shot_coeff * observed_mean.abs()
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
                    pred_probe = pcnn_bank_forward(self.topology, z, obs.probe_powers)
                    pred_intensity = None
                else:
                    pred_probe = None
                    pred_intensity = pcnn_bank_weight_vector(self.topology, z)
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


__all__ = [
    "AddDropMRRPhysics",
    "PCNNBankTopology",
    "PCNNConvTopology",
    "PCNNKernelCalibrator",
    "build_pcnn_bank_topology",
    "build_pcnn_conv_topology",
    "pcnn_bank_forward",
    "pcnn_bank_weight_vector",
    "pcnn_conv_forward",
    "pcnn_conv_weight_matrix",
]

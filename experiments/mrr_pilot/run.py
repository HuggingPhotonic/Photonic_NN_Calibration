"""§2.4.min — MRR-bank 10-window calibration small-scale test.

Per seed, per prior_mode in {fabrication_scale, weak_gaussian, no_prior}:
  1. Rebuild the pre-trained PureMRRBankClassifier from checkpoint →
     z_ref = ideal_params (the design operating point).
  2. Build the MRR fabrication prior (fab_mean, fab_std) via the n_eff.py
     MC pushforward. Prior mean for calibration is
         prior_mean = z_ref + broadcast(μ_fab)   (μ_fab ≈ 0 post-R0 correction)
     so FAB prior is centred on the pretrained design, not on absolute θ=0.
     prior_std comes from build_prior_spec(mode, fab_std).
  3. Sample a Brownian drift trajectory over n_windows and a control-step
     noise trajectory (fixed seeds per seed id).
  4. For each window w:
     - z_uncal[w] = z_ref + cum_drift[w] + ctrl_noise[w]   (no controller)
     - z_true[w]  = z_uncal[w] + cum_control_applied       (closed-loop hw)
     - Probe observation: probe_powers = eye(cols);
       probe_mean = mrr_bank_forward(topo, z_true, probes) + N(0, σ_obs).
     - Fit MRRBankCalibrator VI posterior under FROZEN transition
       (prior = (z_ref + μ_fab, build_prior_spec(mode, fab_std))).
     - Controller: shrinkage_correction(z_true, z_ref, ẑ, σ_post, σ_prior).
     - Safety floor: if val_acc(z_cal) < val_acc(z_true), commit nothing
       (cum_control_applied += 0), fall back to z_cal := z_true.
     - Evaluate MNIST test acc with oracle = z_ref, uncal = z_true, cal = z_cal.
  5. Write seed_NNN.json with per-window records.

FROZEN transition (prior recentred at z_ref every window) is the cleanest
test of the STATIC prior mode's effect. PHYSICS_RELAY / posterior relay
would conflate within-window prior choice with cross-window information
propagation; that can be a follow-up experiment.

Usage:
    PYTHONPATH=. python -m experiments.mrr_pilot.run \
        --config experiments/mrr_pilot/config_mrr_pure_n16.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from src.calibrator import (
    ELBOTolerance,
    JointObservation,
    MRRBankCalibrator,
    MRRPhysicsConfig,
    SignedMRRBankCalibrator,
    build_mrr_bank_topology,
    mrr_bank_forward,
)
from src.calibrator.base import Posterior, VIConvergenceReport
from src.calibrator.posterior.linearized_kalman import LinearizedKalman
from src.likelihood.joint import NoiseModel
from src.priors import (
    PriorMode,
    PriorSpec,
    TransitionMode,
    build_mrr_fabrication_prior,
    build_prior_spec,
)
from src.tasks.mnist_classification import (
    HybridMRRBankClassifier,
    HybridSignedMRRClassifier,
    PureMRRBankClassifier,
    evaluate_accuracy,
    load_mnist_test_val_split,
    shrinkage_correction,
)
from src.tasks.mnist_reconstruction import HybridSignedMRRReconstructor


def _config_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _physics_from_dict(d: dict[str, Any]) -> MRRPhysicsConfig:
    return MRRPhysicsConfig(**(d or {}))


def sample_brownian_drift(
    step_std: float, n_params: int, n_windows: int, rng: torch.Generator
) -> torch.Tensor:
    """Random walk: cum[w] = Σ_{k≤w} step_std · ε_k. Returns (n_windows, n_params)."""
    traj = torch.empty(n_windows, n_params)
    cum = torch.zeros(n_params)
    for w in range(n_windows):
        eps = torch.randn(n_params, generator=rng)
        cum = cum + step_std * eps
        traj[w] = cum
    return traj


def sample_control_noise(
    std: float, n_params: int, n_windows: int, rng: torch.Generator
) -> torch.Tensor:
    traj = torch.empty(n_windows, n_params)
    for w in range(n_windows):
        traj[w] = std * torch.randn(n_params, generator=rng)
    return traj


def build_mrr_priors(
    cfg: dict[str, Any], n_params: int, z_ref: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Build (prior_mean_fab, prior_std_fab) for the MRRBankCalibrator.

    prior_mean_fab = z_ref + broadcast(μ_fab). With the R0-corrected MC,
    μ_fab ≈ 0 so this is effectively z_ref, but keep the term explicit
    to surface any residual systematic bias in the artifact.
    """
    fab_cfg = cfg["prior"]["fabrication"]
    fab_mean, fab_std = build_mrr_fabrication_prior(
        n_params,
        Path(fab_cfg["samples_path"]),
        detuning_scale_nm=float(fab_cfg["detuning_scale_nm"]),
        lambda_c_nm=float(fab_cfg["lambda_c_nm"]),
        n_g=float(fab_cfg["n_g"]),
        radius_nominal_m=float(fab_cfg["radius_nominal_m"]),
        saturation_warn_threshold=float(fab_cfg.get("saturation_warn_threshold", 1.0)),
    )
    # fab_mean is broadcast (every entry = μ_fab); shift to be centred on z_ref.
    prior_mean = z_ref.detach().clone() + fab_mean
    prior_std = fab_std.detach().clone()
    provenance = {
        "samples_path": str(fab_cfg["samples_path"]),
        "mu_fab_broadcast": float(fab_mean[0].item()),
        "sigma_fab_broadcast": float(fab_std[0].item()),
        "detuning_scale_nm": float(fab_cfg["detuning_scale_nm"]),
        "radius_nominal_m": float(fab_cfg["radius_nominal_m"]),
    }
    return prior_mean, prior_std, provenance


def build_probe_bank(
    spec: dict[str, Any], cols: int, rng: torch.Generator
) -> torch.Tensor:
    """Build one (count, cols) probe bank of the named type.

    Types:
      - "eye":           torch.eye(cols) — the baseline one-hot set.
      - "orthonormal":   rows of Q from QR(randn) — signed orthonormal mix.
                         Not directly physically realizable without coherent
                         balanced detection; included as the info-theoretic
                         upper bound on multi-probe rank lift.
      - "random_nonneg": entries ~U(0,1), i.i.d. — physically realizable
                         via multi-channel laser input; less orthogonal
                         than QR but strictly non-negative.
      - "hadamard_like": entries ±1/√cols, i.i.d. signs — orthogonal on
                         average, requires balanced detection like
                         "orthonormal".

    `count` defaults to `cols` (match the identity bank's probe count so
    banks stack uniformly).
    """
    kind = str(spec.get("type", "eye"))
    count = int(spec.get("count", cols))
    if kind == "eye":
        return torch.eye(cols, dtype=torch.float32)
    if kind == "orthonormal":
        A = torch.randn(cols, cols, generator=rng)
        Q, _ = torch.linalg.qr(A)
        return Q[:count].contiguous().to(torch.float32)
    if kind == "random_nonneg":
        return torch.rand(count, cols, generator=rng, dtype=torch.float32)
    if kind == "hadamard_like":
        signs = torch.randint(
            0, 2, (count, cols), generator=rng, dtype=torch.int64
        ).float() * 2.0 - 1.0
        return signs / float(cols) ** 0.5
    raise ValueError(f"Unknown probe bank type {kind!r}")


def build_probe_stack(
    cfg: dict[str, Any], cols: int, probe_prime: int
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Concatenate all cfg['probe']['banks'] into a single (n_probes, cols).

    Backward compatible: if 'probe' section is missing or empty, returns
    a single `eye(cols)` bank — preserves pre-amendment behavior.

    Each bank spec gets a deterministic sub-seed derived from `probe_prime`
    and its index, unless the spec itself names a `seed`. This keeps the
    stacked bank reproducible across runs with the same config.
    """
    probe_cfg = cfg.get("probe") or {}
    banks_cfg = probe_cfg.get("banks") or [{"type": "eye"}]
    stacks: list[torch.Tensor] = []
    provenance: list[dict[str, Any]] = []
    for i, spec in enumerate(banks_cfg):
        seed = int(spec.get("seed", probe_prime + i * 101))
        g = torch.Generator().manual_seed(seed)
        bank = build_probe_bank(spec, cols, g)
        stacks.append(bank)
        provenance.append({
            "type": str(spec.get("type", "eye")),
            "count": int(bank.shape[0]),
            "seed": seed,
        })
    return torch.cat(stacks, dim=0), provenance


def jacobian_eff_rank(
    J: torch.Tensor, energy_frac: float = 0.9
) -> tuple[int, float, float, float]:
    """Return (eff_rank@frac, kappa, s_max, s_min_pos) for a (n_obs, n_params) J.

    eff_rank counts the minimum number of singular directions needed to
    accumulate `energy_frac` of sum(s²) — the same criterion used in
    jacobian_diagnostics.json ("eff-rank 106/1024 @ 90% energy").
    kappa is s_max/s_min over all singular values ≥ 1e-14 · s_max.
    """
    s = torch.linalg.svdvals(J.detach())
    total = s.pow(2).sum().clamp_min(1e-30)
    cum = s.pow(2).cumsum(0) / total
    eff_rank = int((cum < energy_frac).sum().item()) + 1
    s_max = float(s.max().item())
    thr = 1e-14 * max(s_max, 1e-30)
    s_pos = s[s > thr]
    s_min_pos = float(s_pos.min().item()) if s_pos.numel() > 0 else 0.0
    kappa = s_max / s_min_pos if s_min_pos > 0 else float("inf")
    return eff_rank, kappa, s_max, s_min_pos


def compute_fisher_diag(
    ctx: "CalibrationContext",
    z_ref_cal: torch.Tensor,
    probe_powers: torch.Tensor,
    obs_sigma: float,
) -> torch.Tensor:
    """Diagonal of the Gaussian-likelihood Fisher at z_ref (per calibrated dim).

    For probe observations modelled as
        obs_j | z  ~  N(pred_j(z), σ_obs²)   (iid across j)
    the score is s_k = Σ_j (obs_j − pred_j) · (∂pred_j/∂z_k) / σ_obs², so
        F_kk = E_obs[ s_k² ] = Σ_j (∂pred_j/∂z_k)² / σ_obs².

    This is the natural "information per coordinate" drop-in for the
    shrinkage weight denominator: replacing σ_post² (which mean-field
    VI underestimates in Fisher-poor directions — see
    jacobian_diagnostics.json eff-rank 106/1024 for signed Hybrid) with
    σ_lik² = 1/F_kk restores the canonical Kalman gain
        w_k = σ_prior_k² / (σ_prior_k² + σ_lik_k²)
    that the original shrinkage derivation assumed.

    Evaluated at z_ref once per experiment (pre-seed-loop): the probe
    Jacobian does not drift within a single pilot, and this matches the
    static prior mode's "operating point = z_ref" convention.
    """
    J = compute_obs_jacobian(ctx, z_ref_cal, probe_powers)
    F_diag = J.pow(2).sum(dim=0) / float(obs_sigma) ** 2
    return F_diag.detach()


def compute_obs_jacobian(
    ctx: "CalibrationContext",
    z_ref_cal: torch.Tensor,
    probe_powers: torch.Tensor,
) -> torch.Tensor:
    """Return the (n_obs, n_params) Jacobian of `ctx.predict_obs_mean` at z_ref.

    Factored from `compute_fisher_diag` so diagnostics (eff-rank, κ) can
    inspect the same Jacobian without re-solving.
    """
    z = z_ref_cal.detach().clone()
    J = torch.autograd.functional.jacobian(
        lambda zz: ctx.predict_obs_mean(zz, probe_powers),
        z,
        vectorize=False,
        create_graph=False,
    )
    if J.dim() != 2:
        raise RuntimeError(
            f"Obs Jacobian expects 2-D (n_obs, n_params); got {tuple(J.shape)}"
        )
    return J.detach()


def _prior_mode_enum(name: str) -> PriorMode:
    return {
        "fabrication_scale": PriorMode.FABRICATION_SCALE,
        "weak_gaussian": PriorMode.WEAK_GAUSSIAN,
        "no_prior": PriorMode.NO_PRIOR,
    }[name]


def _transition_mode_enum(name: str) -> TransitionMode:
    return {
        "frozen": TransitionMode.FROZEN,
        "posterior_relay": TransitionMode.POSTERIOR_RELAY,
        "physics_relay": TransitionMode.PHYSICS_RELAY,
    }[name]


@dataclass(frozen=True)
class CalibrationContext:
    """Architecture-specific hooks for the §2.3 per-window loop.

    `n_params_cal` is the dimensionality of the *calibrated slice* of the
    model state — equal to `topology_cal.n_params` for the single-bank
    architectures (Pure / Hybrid) and to `2 · topology_cal.n_params` for
    the signed dual-bank architecture (where we calibrate pos+neg jointly
    for a single photonic layer).

    `build_calibrator(prior_mean_fab, prior_std_fab)` instantiates the
    right BayesianCalibrator subclass for the architecture.

    `observe_probes(z_cal, probe_powers, obs_sigma, rng)` returns a
    `JointObservation` — either (cols, rows) for single-bank or
    (2, cols, rows) for signed dual-bank.

    `full_state(z_cal)` reassembles the full `ideal_params` vector
    consumed by the classifier's forward pass. For Pure/Hybrid this is
    identity; for signed hybrid it concatenates the calibrated fc1 slice
    with the frozen fc2 slice from the pretrained checkpoint.

    `predict_obs_mean(z_cal, probe_powers)` returns the *noise-free*
    probe response at `z_cal` as a flat tensor, in the same ordering
    that `observe_probes` stacks its `probe_mean`. Used by the
    Fisher-shrinkage controller to compute a diagonal Fisher of the
    observation model at z_ref (shape (n_obs_flat,) → Jacobian w.r.t.
    n_params_cal gives a (n_obs, n_params) matrix whose columnwise
    squared norms, divided by σ_obs², are F_kk).
    """

    topology_cal: Any
    n_params_cal: int
    build_calibrator: Any
    observe_probes: Any
    full_state: Any
    predict_obs_mean: Any
    # Optional composite-labels hook for architecture-agnostic consumers
    # (IEKF). VI path uses label_forward_fn through build_calibrator; IEKF
    # path consumes these directly via a pseudo-observation on softmax.
    label_forward_fn: Any = None   # Callable[[z], logits (batch, n_classes)]
    label_targets: Any = None      # y_batch (batch,) int64
    # Optional composite-pixels hook (recon analogue of label channel,
    # 2026-04-25 amendment). pixel_forward_fn(z) returns the model's
    # pixel reconstruction for a held val batch, flattened. The per-
    # window TARGET is the chip's own output at z_true — captured in
    # observe_probes() and stashed in obs.extras['pixel_target']. This
    # makes the residual at z_cal=z_true exactly zero regardless of the
    # architecture's pretrain ceiling (~0.137 RMSE), so the IEKF only
    # corrects DRIFT, not the architectural reconstruction error.
    pixel_forward_fn: Any = None   # Callable[[z], (B·H·W,) flat reconstruction]


def _make_single_bank_context(
    model: PureMRRBankClassifier | HybridMRRBankClassifier,
    obs_sigma: float,
    noise_model: NoiseModel,
    *,
    theta_offset_rad: float = 0.0,
) -> CalibrationContext:
    topology = model.topology
    # Sign-breaking bias: shifts θ by a constant before the Lorentzian so
    # the operating point sits on a steep flank of T(θ) where dT/dθ ≠ 0
    # and odd in θ. Removes the cos-symmetry ±θ ambiguity that cripples
    # MRR identification at the resonance crest. 0.0 = legacy behaviour.
    theta_offset = float(theta_offset_rad)

    def _build(prior_mean_fab: torch.Tensor, prior_std_fab: torch.Tensor):
        return MRRBankCalibrator(
            topology=topology,
            input_intensity=torch.ones(topology.cols, dtype=torch.float32),
            noise=noise_model,
            prior_mean_fab=prior_mean_fab,
            prior_std_fab=prior_std_fab,
        )

    def _observe(z_cal: torch.Tensor, probe_powers: torch.Tensor,
                 sigma: float, rng: torch.Generator) -> JointObservation:
        with torch.no_grad():
            z_eff = z_cal + theta_offset if theta_offset != 0.0 else z_cal
            clean = mrr_bank_forward(topology, z_eff, probe_powers)
            probe_noise = sigma * torch.randn(clean.shape, generator=rng)
            probe_mean = clean + probe_noise
        return JointObservation(probe_powers=probe_powers, probe_mean=probe_mean)

    def _full(z_cal: torch.Tensor) -> torch.Tensor:
        return z_cal

    def _predict(z_cal: torch.Tensor, probe_powers: torch.Tensor) -> torch.Tensor:
        z_eff = z_cal + theta_offset if theta_offset != 0.0 else z_cal
        return mrr_bank_forward(topology, z_eff, probe_powers).reshape(-1)

    return CalibrationContext(
        topology_cal=topology,
        n_params_cal=topology.n_params,
        build_calibrator=_build,
        observe_probes=_observe,
        full_state=_full,
        predict_obs_mean=_predict,
    )


def _make_signed_hybrid_context(
    model: HybridSignedMRRClassifier | HybridSignedMRRReconstructor,
    obs_sigma: float,
    noise_model: NoiseModel,
    z_ref_full: torch.Tensor,
    *,
    label_batch: tuple[torch.Tensor, torch.Tensor] | None = None,
    pixel_batch: torch.Tensor | None = None,
    theta_offset_rad: float = 0.0,
) -> CalibrationContext:
    topology_a = model.topology_a
    n_a = int(model.topology_a.n_params)
    # Sign-breaking bias for both pos/neg banks (see _make_single_bank_context).
    theta_offset = float(theta_offset_rad)
    # fc2 slice (frozen hardware) comes from z_ref_full[2*n_a:].
    z_ref_fc2 = z_ref_full[2 * n_a :].detach().clone()

    # Composite-labels channel. When `label_batch` is provided, the calibrator
    # additionally observes the classifier's categorical label log-lik on a
    # held (x_batch, y_batch) from the val split, evaluated through the full
    # model.forward at the reassembled state [z, z_ref_fc2]. This lifts the
    # probe-Jacobian's information bottleneck (eff-rank 106/1024 at z_ref —
    # see jacobian_diagnostics.json) by adding a label-residual signal that
    # the probe channel cannot resolve.
    use_labels = label_batch is not None
    # Recon ckpts with an aux classifier head expose forward_logits(); the
    # main model.forward() returns pixels (wrong shape for the label channel).
    # Classifier ckpts don't have forward_logits — model() already returns
    # logits. Route accordingly.
    has_aux_logits = (
        getattr(model, "classifier_head", None) is not None
        and hasattr(model, "forward_logits")
    )
    if use_labels:
        x_batch, y_batch = label_batch
        x_batch = x_batch.detach()
        y_batch = y_batch.detach()

        if has_aux_logits:
            def label_forward_fn(z: torch.Tensor) -> torch.Tensor:
                params_full = torch.cat([z, z_ref_fc2], dim=0)
                return model.forward_logits(x_batch, params=params_full)
        else:
            def label_forward_fn(z: torch.Tensor) -> torch.Tensor:
                params_full = torch.cat([z, z_ref_fc2], dim=0)
                return model(x_batch, params=params_full)
    else:
        x_batch = None
        y_batch = None
        label_forward_fn = None

    # Composite-pixels channel (recon §2.3 amendment). Forward returns
    # the flat reconstruction for the held val batch, evaluated through
    # model.forward at the reassembled state [z, z_ref_fc2] (z_ref_fc2
    # is empty for HybridSignedMRRReconstructor, so this is just z).
    # The per-window pixel TARGET is captured inside _observe() at z_true
    # and stashed in obs.extras['pixel_target'] — see comment on
    # CalibrationContext.pixel_forward_fn for why target = chip-output(z_true)
    # is the right reference, not GT pixels.
    use_pixels = pixel_batch is not None
    if use_pixels:
        x_pix_batch = pixel_batch.detach()

        def pixel_forward_fn(z: torch.Tensor) -> torch.Tensor:
            params_full = torch.cat([z, z_ref_fc2], dim=0)
            return model(x_pix_batch, params=params_full).reshape(-1)
    else:
        x_pix_batch = None
        pixel_forward_fn = None

    def _build(prior_mean_fab: torch.Tensor, prior_std_fab: torch.Tensor):
        return SignedMRRBankCalibrator(
            topology=topology_a,
            input_intensity=torch.ones(topology_a.cols, dtype=torch.float32),
            noise=noise_model,
            prior_mean_fab=prior_mean_fab,
            prior_std_fab=prior_std_fab,
            label_forward_fn=label_forward_fn,
        )

    def _observe(z_cal: torch.Tensor, probe_powers: torch.Tensor,
                 sigma: float, rng: torch.Generator) -> JointObservation:
        # z_cal = [θ_a_pos, θ_a_neg] with shape (2·n_a,).
        # NB. `z_cal` here is z_TRUE (drifted chip state). Confusing name
        # inherited from upstream callsite; pixel_target is recorded at
        # this state.
        theta_pos = z_cal[:n_a]
        theta_neg = z_cal[n_a:]
        with torch.no_grad():
            if theta_offset != 0.0:
                theta_pos_eff = theta_pos + theta_offset
                theta_neg_eff = theta_neg + theta_offset
            else:
                theta_pos_eff = theta_pos
                theta_neg_eff = theta_neg
            clean_pos = mrr_bank_forward(topology_a, theta_pos_eff, probe_powers)
            clean_neg = mrr_bank_forward(topology_a, theta_neg_eff, probe_powers)
            # Shared detector chain ⇒ same σ but independent noise draws.
            noise_pos = sigma * torch.randn(clean_pos.shape, generator=rng)
            noise_neg = sigma * torch.randn(clean_neg.shape, generator=rng)
            probe_mean = torch.stack(
                [clean_pos + noise_pos, clean_neg + noise_neg], dim=0
            )
        extras: dict[str, Any] = {}
        if use_pixels:
            with torch.no_grad():
                params_full_at_true = torch.cat([z_cal, z_ref_fc2], dim=0)
                pix_target = model(x_pix_batch, params=params_full_at_true).reshape(-1)
            extras["pixel_target"] = pix_target.detach()
        return JointObservation(
            probe_powers=probe_powers,
            probe_mean=probe_mean,
            labels=(y_batch if use_labels else None),
            extras=extras,
        )

    def _full(z_cal: torch.Tensor) -> torch.Tensor:
        return torch.cat([z_cal, z_ref_fc2], dim=0)

    def _predict(z_cal: torch.Tensor, probe_powers: torch.Tensor) -> torch.Tensor:
        theta_pos = z_cal[:n_a]
        theta_neg = z_cal[n_a:]
        if theta_offset != 0.0:
            theta_pos = theta_pos + theta_offset
            theta_neg = theta_neg + theta_offset
        clean_pos = mrr_bank_forward(topology_a, theta_pos, probe_powers)
        clean_neg = mrr_bank_forward(topology_a, theta_neg, probe_powers)
        # Ordering matches observe_probes' stack layout (2, cols, rows).
        return torch.stack([clean_pos, clean_neg], dim=0).reshape(-1)

    return CalibrationContext(
        topology_cal=topology_a,
        n_params_cal=2 * n_a,
        build_calibrator=_build,
        observe_probes=_observe,
        full_state=_full,
        predict_obs_mean=_predict,
        label_forward_fn=(label_forward_fn if use_labels else None),
        label_targets=(y_batch if use_labels else None),
        pixel_forward_fn=(pixel_forward_fn if use_pixels else None),
    )


def run_seed(
    cfg: dict[str, Any],
    seed: int,
    model: PureMRRBankClassifier | HybridMRRBankClassifier | HybridSignedMRRClassifier | HybridSignedMRRReconstructor,
    z_ref_full: torch.Tensor,
    prior_mean_fab: torch.Tensor,
    prior_std_fab: torch.Tensor,
    test_data,
    val_data,
    ctx: CalibrationContext,
    *,
    sigma_lik_fisher: torch.Tensor | None = None,
    probe_powers: torch.Tensor | None = None,
    controller: str = "shrinkage",
    obs_sigma: float | None = None,
    composite_sigma_label: float = 0.0,
    composite_sigma_pixel: float = 0.0,
) -> dict[str, Any]:
    """Run one seed across all prior modes, n_windows × len(prior_modes) calibrations.

    `z_ref_full` is the full pretrained parameter vector consumed by the
    classifier's forward pass. `ctx.full_state(z_cal)` reassembles the
    calibrated slice back into the full state for accuracy evaluation.
    For Pure/Hybrid this is identity; for signed hybrid z_ref_full holds
    both fc1+fc2 and only the fc1 (2·n_a) slice is calibrated.
    """
    topology = ctx.topology_cal
    n_params = ctx.n_params_cal
    # z_ref for the calibrated slice (what drift/prior are expressed around).
    z_ref_cal = z_ref_full[:n_params].detach().clone()

    n_windows = int(cfg["drift"]["n_windows"])
    theta_step_std = float(cfg["drift"]["theta_step_std_rad"])
    control_std = float(cfg["control"]["theta_std_rad"])
    obs_sigma = float(cfg["noise"]["intensity_sigma"])

    rng_cfg = cfg["rng"]
    drift_prime = int(rng_cfg.get("drift_prime", 4242))
    obs_prime = int(rng_cfg.get("obs_prime", 1000))
    ctrl_prime = int(rng_cfg.get("control_prime", 7919))
    vi_offset = int(rng_cfg.get("vi_prime_offset", 10_000_000))
    vi_seed_base = int(rng_cfg.get("vi_prime_seed", 10_000))

    g_drift = torch.Generator().manual_seed(drift_prime + seed)
    g_ctrl = torch.Generator().manual_seed(ctrl_prime + seed)

    cum_drift = sample_brownian_drift(
        theta_step_std, n_params, n_windows, g_drift
    )
    ctrl_noise = sample_control_noise(control_std, n_params, n_windows, g_ctrl)

    # Probe bank: (n_probes, cols) stack from cfg['probe']['banks']. Default
    # is a single `eye(cols)` bank (backward-compatible with pre-amendment
    # runs). Multi-probe rotation passes in a stacked bank — rank(J) ceiling
    # becomes min(n_probes · rows · 2, n_params_cal) for signed-hybrid.
    if probe_powers is None:
        probe_powers = torch.eye(topology.cols, dtype=torch.float32)

    vi_cfg = cfg["vi"]
    tolerance = ELBOTolerance(
        rel_tol=float(vi_cfg["rel_tol"]),
        patience_steps=int(vi_cfg["patience_steps"]),
        min_steps=int(vi_cfg["min_steps"]),
        max_steps=int(vi_cfg["max_steps"]),
        smoothing=int(vi_cfg["smoothing"]),
    )
    vi_lr = float(vi_cfg["lr"])
    vi_nmc = int(vi_cfg["n_mc"])

    # Inference dispatch: "vi" (default, mean-field reparam ELBO) or "iekf"
    # (closed-form linearized Gaussian via src.calibrator.posterior.linearized_kalman).
    # IEKF avoids the VI 100×-off-CRLB algorithmic gap and reuses across-window
    # information through PHYSICS_RELAY's predicted prior mean/std. Linearization
    # restart point is the prior mean (= z_ref under FROZEN, = relay_mean under
    # PHYSICS_RELAY); 3 iterations is sufficient for the MRR Lorentzian forward
    # in the small-drift regime.
    inference_cfg = cfg.get("inference", {}) or {}
    inference_method = str(inference_cfg.get("method", "vi"))
    iekf_iterations = int(inference_cfg.get("iekf_iterations", 3))
    iekf_damping = float(inference_cfg.get("iekf_damping", 1e-8))
    # Truncated-SVD null-space projection (post-IEKF). When enabled, the
    # IEKF posterior mean delta (mu_post - linearization_point) is projected
    # onto the top-k right singular vectors of the stacked Jacobian
    # (probe + label + pixel) at mu_post, with k chosen by cumulative
    # energy ≥ svd_energy_thresh. Null-space directions retain the
    # linearization_point value (i.e. the prior / relay anchor), preventing
    # IEKF random walk from accumulating in unobservable directions.
    project_to_jacobian = bool(inference_cfg.get("project_to_jacobian", False))
    svd_energy_thresh = float(inference_cfg.get("svd_energy_thresh", 0.9))
    if inference_method not in ("vi", "iekf"):
        raise ValueError(
            f"Unknown inference.method {inference_method!r}; expected 'vi' or 'iekf'."
        )

    prior_modes = list(cfg["prior"]["prior_modes"])
    transition_name = str(cfg["prior"].get("transition", "frozen"))
    transition = _transition_mode_enum(transition_name)

    # Raw-drift baseline: classifier accuracy at z_uncal = z_ref + cum_drift[w]
    # + ctrl_noise[w] with NO commit chain applied. Mode-invariant because drift
    # and ctrl_noise streams are shared across prior modes. Provides the "no
    # calibration at all" reference curve that `acc_true` (commit-chain state)
    # does NOT give — `acc_true` subtracts cum_control_applied, which tracks
    # drift under PHY and thus masks the underlying hardware degradation.
    acc_raw_per_window: list[float] = []
    for w in range(n_windows):
        z_raw_cal = z_ref_cal + cum_drift[w] + ctrl_noise[w]
        z_raw_full = ctx.full_state(z_raw_cal)
        acc_raw_per_window.append(
            float(evaluate_accuracy(model, test_data, z_raw_full))
        )

    record: dict[str, Any] = {
        "seed": seed,
        "n_windows": n_windows,
        "n_params": n_params,
        "oracle_acc": float(evaluate_accuracy(model, test_data, z_ref_full)),
        "acc_raw_per_window": acc_raw_per_window,
        "prior_modes": prior_modes,
        "transition": transition_name,
        "theta_step_std_rad": theta_step_std,
        "control_std_rad": control_std,
        "obs_sigma": obs_sigma,
        "fab_sigma_broadcast": float(prior_std_fab[0].item()),
        "prior_mu_fab_broadcast": float(
            (prior_mean_fab - z_ref_cal).mean().item()
        ),
    }

    # Run each prior mode in its own closed-loop trajectory. Each mode
    # builds its own cum_control_applied because safety-floor / committed
    # corrections differ across modes. Drift + control-noise trajectories
    # are shared (same g_drift, g_ctrl), so the comparison is paired:
    # same underlying hardware trajectory, different calibration priors.
    for mode_name in prior_modes:
        mode = _prior_mode_enum(mode_name)
        cum_control_applied = torch.zeros(n_params)
        mode_windows: list[dict[str, Any]] = []
        # Relay state for POSTERIOR_RELAY / PHYSICS_RELAY. Reset at the start
        # of each prior_mode trajectory: window 0 always sees (z_ref + μ_fab,
        # fab_std). Chains do not cross mode boundaries — each mode gets its
        # own closed-loop stream, which is what the prior-mode comparison
        # requires. FROZEN ignores these two tensors entirely.
        relay_mean = prior_mean_fab.detach().clone()
        relay_std = prior_std_fab.detach().clone()

        for w in range(n_windows):
            z_true_cal = (
                z_ref_cal + cum_drift[w] + ctrl_noise[w] + cum_control_applied
            )
            z_true_full = ctx.full_state(z_true_cal)
            # Re-observe per mode per window — closed-loop hardware differs
            # across modes because control commits differ. Deterministic
            # observation seed per (seed, w) so modes that happen to land
            # on identical z_true see identical noise draws.
            obs_seed = obs_prime + seed * 997 + w
            g_obs_wm = torch.Generator().manual_seed(obs_seed)
            obs = ctx.observe_probes(z_true_cal, probe_powers, obs_sigma, g_obs_wm)

            # Transition dispatch. MRR uses Brownian (ρ=1) drift, so we do
            # NOT use kalman_ar1_predict (whose innovation variance term
            # (1-ρ²)·σ_drift² vanishes at ρ=1 — that's the stationary AR(1)
            # limit, not the Brownian one-step prediction). For Brownian:
            #     μ_pred = relay_mean            (no mean reversion)
            #     σ²_pred = relay_std² + σ_step² + σ_control²
            # Window 0 is identical across all transitions (no history).
            is_first_window = (w == 0)
            if transition is TransitionMode.FROZEN or is_first_window:
                effective_prior_mean = prior_mean_fab
                effective_prior_std = prior_std_fab
            elif transition is TransitionMode.POSTERIOR_RELAY:
                # Carry mean forward, keep fab-scale std (adversarial prior
                # for the Brownian drift — under-covers).
                effective_prior_mean = relay_mean
                effective_prior_std = prior_std_fab
            elif transition is TransitionMode.PHYSICS_RELAY:
                # Kalman predict for Brownian (ρ=1) + iid control innovation.
                effective_prior_mean = relay_mean
                innov_var = (
                    theta_step_std ** 2 + control_std ** 2
                )
                effective_prior_std = torch.sqrt(
                    relay_std.pow(2) + innov_var
                )
            else:
                raise ValueError(f"Unknown TransitionMode: {transition}")

            # build_prior_spec shapes the std per prior_mode:
            #   FAB  → effective_prior_std as-is.
            #   WEAK → RMS(effective_prior_std) broadcast.
            #   NO_PRIOR → max(4·RMS, 0.25) broadcast.
            prior_spec = build_prior_spec(
                effective_prior_std, mode=mode, mean=effective_prior_mean
            )

            # Inference: VI (mean-field reparam) vs IEKF (closed-form
            # linearized Gaussian). VI uses the architecture-specific
            # calibrator; IEKF wraps ctx.predict_obs_mean as a flat forward
            # closure and is architecture-agnostic. Both consume the same
            # `prior_spec` (which already encodes the per-window FROZEN /
            # POSTERIOR_RELAY / PHYSICS_RELAY prior choice).
            # Diagnostic placeholders for the SVD null-space projection
            # (populated only on the IEKF branch when project_to_jacobian).
            proj_rank: int | None = None
            proj_delta_norm: float | None = None

            if inference_method == "iekf":
                obs_vec = obs.probe_mean.detach().reshape(-1)
                n_probe = int(obs_vec.numel())

                # Composite-labels pseudo-observation for IEKF. The VI path
                # consumes obs.labels via SignedMRRBankCalibrator.label_forward_fn
                # inside fit_window; IEKF bypasses that calibrator. We attach
                # the same label channel here as a Gauss-Newton pseudo-obs:
                #     forward_label(z)  = softmax(logits(z)).reshape(-1)
                #     obs_label         = one_hot(y).reshape(-1)
                #     sigma_label       = composite_sigma_label  (config knob)
                # For a perfectly-confident classifier this residual = 0; in
                # general its column-norms in J add rank to the stacked
                # information matrix. σ_label sets the relative weight vs
                # the probe likelihood — 0.3 gives label strength ≈ probe
                # (obs_sigma=0.01, but softmax derivatives are ~10× weaker).
                use_composite_label = (
                    ctx.label_forward_fn is not None
                    and ctx.label_targets is not None
                    and composite_sigma_label > 0.0
                )
                pix_target_obs = (
                    obs.extras.get("pixel_target")
                    if (obs.extras is not None) else None
                )
                use_composite_pixel = (
                    ctx.pixel_forward_fn is not None
                    and pix_target_obs is not None
                    and composite_sigma_pixel > 0.0
                )

                # Stack pseudo-observations: probes always, plus any active
                # composite channel. The recon-pixel channel adds B·H·W rich
                # task-space residuals to break the σ_lik bottleneck.
                y_components: list[torch.Tensor] = [obs_vec]
                sigma_segments: list[tuple[int, float]] = [(n_probe, float(obs_sigma))]

                if use_composite_label:
                    y_batch = ctx.label_targets.detach()
                    n_classes_cfg = int(cfg["task"]["n_classes"])
                    onehot_flat = (
                        F.one_hot(y_batch, n_classes_cfg)
                        .to(obs_vec.dtype)
                        .reshape(-1)
                        .detach()
                    )
                    y_components.append(onehot_flat)
                    sigma_segments.append(
                        (int(onehot_flat.numel()), float(composite_sigma_label))
                    )

                if use_composite_pixel:
                    pix_target = pix_target_obs.detach().to(obs_vec.dtype)
                    y_components.append(pix_target)
                    sigma_segments.append(
                        (int(pix_target.numel()), float(composite_sigma_pixel))
                    )

                y_iekf = torch.cat(y_components, dim=0)

                def _forward_for_iekf(z: torch.Tensor) -> torch.Tensor:
                    parts = [ctx.predict_obs_mean(z, probe_powers).reshape(-1)]
                    if use_composite_label:
                        logits = ctx.label_forward_fn(z)
                        parts.append(F.softmax(logits, dim=-1).reshape(-1))
                    if use_composite_pixel:
                        parts.append(ctx.pixel_forward_fn(z))
                    return torch.cat(parts, dim=0)

                def _obs_noise_for_iekf(pred: torch.Tensor) -> torch.Tensor:
                    noise = torch.empty_like(pred)
                    offset = 0
                    for n, sig in sigma_segments:
                        noise[offset : offset + n] = sig
                        offset += n
                    return noise

                iekf = LinearizedKalman(
                    forward_model=_forward_for_iekf,
                    prior_mean=prior_spec.mean.detach().clone(),
                    prior_std=prior_spec.std.detach().clone(),
                    obs_noise_fn=_obs_noise_for_iekf,
                    iterations=iekf_iterations,
                    damping=iekf_damping,
                )
                # Linearize at the prior mean; for FROZEN this is z_ref +
                # μ_fab, for PHYSICS_RELAY it is relay_mean (last commit).
                lk_result = iekf.fit(
                    y_iekf,
                    linearization_point=prior_spec.mean.detach().clone(),
                    return_full_covariance=False,
                    record_nll=False,
                )
                z_hat_iekf = lk_result.mu_post.detach()
                std_iekf = lk_result.std_post_diag.detach()

                # Truncated-SVD null-space projection. Compute J at the
                # converged z_hat_iekf and project the IEKF delta onto the
                # top-k right singular vectors (k chosen by cumulative
                # energy >= svd_energy_thresh). Null-space components of
                # the delta are zeroed → IEKF's update lives entirely in
                # the observable subspace. Diagnostic: projection rank k
                # and projected delta norm are saved on the window record.
                z_hat_post_proj = z_hat_iekf
                if project_to_jacobian:
                    with torch.no_grad():
                        J_full = LinearizedKalman._jacobian(
                            _forward_for_iekf, z_hat_iekf
                        )
                        # Per-row inverse-variance weighting so the SVD
                        # ranks directions by Fisher information, not by
                        # raw column norms.
                        with torch.no_grad():
                            pred_at_hat = _forward_for_iekf(z_hat_iekf)
                        sigma_r_hat = (
                            _obs_noise_for_iekf(pred_at_hat).clamp_min(1e-12)
                        )
                        J_weighted = J_full / sigma_r_hat.unsqueeze(1)
                        _, S, Vh = torch.linalg.svd(
                            J_weighted, full_matrices=False
                        )
                        energy = S.pow(2)
                        total_energy = float(energy.sum().item())
                        if total_energy > 0:
                            cum = energy.cumsum(0) / energy.sum()
                            mask = cum >= svd_energy_thresh
                            k = int(mask.nonzero(as_tuple=True)[0][0].item()) + 1 \
                                if mask.any() else int(energy.numel())
                        else:
                            k = 0
                        if k > 0:
                            V_k = Vh[:k]
                            anchor = prior_spec.mean.detach()
                            delta = z_hat_iekf - anchor
                            coef = V_k @ delta
                            delta_proj = V_k.t() @ coef
                            z_hat_post_proj = (anchor + delta_proj).detach()
                            proj_rank = k
                            proj_delta_norm = float(
                                delta_proj.pow(2).mean().sqrt().item()
                            )

                posterior = Posterior(
                    mean=z_hat_post_proj,
                    std=std_iekf,
                    prior=prior_spec,
                    convergence=VIConvergenceReport(
                        converged=True,
                        steps_taken=int(lk_result.n_iters),
                        final_elbo=float("nan"),
                        elbo_trace=[],
                        reason=f"iekf_n={int(lk_result.n_iters)}",
                    ),
                )
            else:
                # Calibrator is stateless; instantiate per-window.
                calibrator = ctx.build_calibrator(prior_mean_fab, prior_std_fab)
                vi_gen = torch.Generator().manual_seed(
                    vi_offset + vi_seed_base + seed * 1_000 + w
                )
                posterior = calibrator.fit_window(
                    obs, prior_spec, tolerance, lr=vi_lr, n_mc=vi_nmc,
                    vi_generator=vi_gen,
                )

            z_hat = posterior.mean.detach()
            # Effective σ for the shrinkage Kalman gain. Three variants:
            #   "shrinkage"        — VI mean-field posterior.std (pre-amendment).
            #   "shrinkage_fisher" — σ_lik = 1/√F at z_ref (static, set pre-loop).
            #   "shrinkage_hybrid" — per-window max(posterior.std, σ_lik at z_hat).
            #                        Rationale (2026-04-23 diagnostic): evaluating
            #                        Fisher at z_ref is a worst-case degenerate
            #                        point (eff-rank 106, σ_lik rms 0.50); Fisher
            #                        at z_hat ≈ z_true gives eff-rank ~200 and
            #                        σ_lik rms ~0.17. VI mean-field is ~right in
            #                        well-informed dims but under-covers rank-
            #                        deficit dims — elementwise max recovers
            #                        canonical Kalman gain in both regimes.
            if controller == "shrinkage_fisher":
                effective_post_std = sigma_lik_fisher
            elif controller == "shrinkage_hybrid":
                F_at_hat = compute_obs_jacobian(
                    ctx, z_hat, probe_powers
                ).pow(2).sum(dim=0) / float(obs_sigma) ** 2
                sigma_lik_local = 1.0 / (F_at_hat + 1e-12).sqrt()
                effective_post_std = torch.maximum(
                    posterior.std.detach(), sigma_lik_local.detach()
                )
            else:  # "shrinkage" — VI mean-field canonical path
                effective_post_std = posterior.std.detach()
            z_cal_cand, w_shrink = shrinkage_correction(
                z_true=z_true_cal,
                z_ref=z_ref_cal,
                z_hat=z_hat,
                post_std=effective_post_std,
                effective_prior_std=prior_spec.std,
            )
            z_cal_cand_full = ctx.full_state(z_cal_cand)
            acc_true_now = float(evaluate_accuracy(model, test_data, z_true_full))
            val_acc_true = float(evaluate_accuracy(model, val_data, z_true_full))
            val_acc_cand = float(evaluate_accuracy(model, val_data, z_cal_cand_full))

            # k-line-search over commit magnitude. When the binary floor
            # (val_acc_cand vs val_acc_true) gate was too coarse: a
            # full-shrinkage step often overshoots because VI z_hat has
            # non-trivial noise (≈0.14 rad RMS at w=0 for signed hybrid).
            # We evaluate a small grid of dampening factors and pick the
            # k that maximises val acc. k=0 is do-nothing (floor fallback).
            k_grid_cfg = cfg.get("control", {}).get("commit_k_grid", None)
            if k_grid_cfg:
                k_candidates = [float(k) for k in k_grid_cfg]
                best_k = 0.0
                best_val = val_acc_true
                best_z = z_true_cal.clone()
                for k in k_candidates:
                    if k <= 0:
                        continue
                    z_k = z_true_cal + k * (z_cal_cand - z_true_cal)
                    val_k = float(
                        evaluate_accuracy(model, val_data, ctx.full_state(z_k))
                    )
                    if val_k > best_val:
                        best_val = val_k
                        best_k = k
                        best_z = z_k
                floor_fired = best_k == 0.0
                z_committed_cal = best_z
                committed = best_z - z_true_cal
                val_acc_cand = best_val  # report best-of-k for diagnostics
            else:
                floor_fired = val_acc_cand < val_acc_true
                if floor_fired:
                    z_committed_cal = z_true_cal.clone()
                    committed = torch.zeros(n_params)
                    best_k = 0.0
                else:
                    z_committed_cal = z_cal_cand
                    committed = z_cal_cand - z_true_cal
                    best_k = 1.0
            cum_control_applied = cum_control_applied + committed
            acc_cal = float(
                evaluate_accuracy(model, test_data, ctx.full_state(z_committed_cal))
            )

            # Optional θ-dump for viz (enabled via env var DUMP_Z_DIR).
            # Saves z_frozen (z_true_cal) and z_cal (z_committed_cal) per
            # window for producing [frozen | cal | oracle] recon strips.
            _dump_dir = os.environ.get("DUMP_Z_DIR")
            if _dump_dir:
                _p = Path(_dump_dir)
                _p.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "z_frozen_full": ctx.full_state(z_true_cal).detach().cpu(),
                        "z_cal_full": ctx.full_state(z_committed_cal).detach().cpu(),
                        "z_ref_full": z_ref_full.detach().cpu(),
                        "w": int(w),
                        "mode": str(mode_name),
                        "seed": int(seed),
                        "floor_fired": bool(floor_fired),
                    },
                    _p / f"seed{seed:03d}_{mode_name}_w{w:02d}.pt",
                )

            # Relay-state update — consumed at window w+1. Ordering matters:
            # this happens AFTER the commit decision so the predicted next-
            # window mean reflects the actuated control. Under closed-loop
            # the next-window latent is (posterior.mean + committed) plus
            # zero-mean innovations, so the correct Kalman predict mean is
            # posterior.mean + committed. When the safety floor fires,
            # committed = 0 and this reduces to posterior.mean.
            # POSTERIOR_RELAY only needs the mean. PHYSICS_RELAY also
            # carries the posterior std forward so the predict step can
            # inflate it by the Brownian + control innovation variance.
            if transition in (
                TransitionMode.POSTERIOR_RELAY,
                TransitionMode.PHYSICS_RELAY,
            ):
                relay_mean = (posterior.mean.detach() + committed).clone()
            if transition is TransitionMode.PHYSICS_RELAY:
                relay_std = posterior.std.detach().clone()

            mode_windows.append({
                "w": w,
                "acc_true": acc_true_now,
                "acc_cal": acc_cal,
                "acc_oracle": record["oracle_acc"],
                "val_acc_true": val_acc_true,
                "val_acc_cand": val_acc_cand,
                "floor_fired": bool(floor_fired),
                "commit_k": float(best_k),
                "z_hat_rms_resid": float((z_hat - z_true_cal).pow(2).mean().sqrt().item()),
                "w_shrink_mean": float(w_shrink.mean().item()),
                "post_std_rms": float(posterior.std.pow(2).mean().sqrt().item()),
                "effective_post_std_rms": float(effective_post_std.pow(2).mean().sqrt().item()),
                "hybrid_lik_dominates_frac": (
                    float(
                        (effective_post_std.detach() > posterior.std.detach())
                        .float().mean().item()
                    )
                    if controller == "shrinkage_hybrid"
                    else None
                ),
                "prior_std_rms": float(prior_spec.std.pow(2).mean().sqrt().item()),
                "elbo_final": float(posterior.convergence.final_elbo),
                "elbo_steps": int(posterior.convergence.steps_taken),
                "converged": bool(posterior.convergence.converged),
                "proj_rank": (proj_rank if inference_method == "iekf" else None),
                "proj_delta_norm_rms": (
                    proj_delta_norm if inference_method == "iekf" else None
                ),
            })

        record_key = f"mode_{mode_name}"
        record[record_key] = mode_windows

    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--seed-end", type=int, default=None)
    parser.add_argument(
        "--ckpt-path", type=Path, default=None,
        help="Override cfg['pretrain_output']",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    ckpt_path = (
        args.ckpt_path if args.ckpt_path is not None
        else Path(cfg["pretrain_output"])
    )
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"pretrain checkpoint {ckpt_path} not found — "
            f"run experiments.mrr_pilot.pretrain_pure first."
        )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    physics = _physics_from_dict(ckpt.get("physics", {}))
    architecture = str(ckpt.get("architecture", "PureMRRBankClassifier"))
    # Reconstructor checkpoints carry no n_classes (head is image_size²).
    n_classes = int(ckpt.get("n_classes", 0))

    obs_sigma = float(cfg["noise"]["intensity_sigma"])
    shot_coeff = float(cfg["noise"].get("shot_coeff", 0.0))
    noise_model = NoiseModel(
        intensity_sigma=torch.tensor(obs_sigma, dtype=torch.float32),
        probe_sigma=torch.tensor(obs_sigma, dtype=torch.float32),
        shot_coeff=(
            torch.tensor(shot_coeff, dtype=torch.float32) if shot_coeff > 0 else None
        ),
    )

    # Sign-breaking probe bias (rad). Pulls the operating point off the
    # MRR Lorentzian crest where dT/dθ ≈ 0 and the cos-symmetry creates a
    # ±θ ambiguity (the cause of the first-30-window cal ≈ uncal failure
    # observed at σ=0.018). Restricted to inference.method = "iekf" — the
    # VI calibrator's likelihood does not see the offset, so applying it
    # under VI would introduce a systematic obs/forward mismatch. Default
    # 0.0 preserves legacy behavior bit-for-bit.
    inference_cfg = cfg.get("inference", {}) or {}
    inference_method = str(inference_cfg.get("method", "vi"))
    theta_offset_rad = float(inference_cfg.get("theta_offset_rad", 0.0))
    if inference_method != "iekf" and theta_offset_rad != 0.0:
        print(
            f"  [inference] theta_offset_rad={theta_offset_rad} ignored "
            f"(only active under method='iekf'; current method={inference_method!r})"
        )
        theta_offset_eff = 0.0
    else:
        theta_offset_eff = theta_offset_rad
    if theta_offset_eff != 0.0:
        print(
            f"  [inference] sign-breaking theta_offset_rad={theta_offset_eff:.4f} "
            f"(method=iekf)"
        )

    if architecture == "HybridSignedMRRClassifier":
        rows_a = int(ckpt["rows_a"])
        cols_a = int(ckpt["cols_a"])
        rows_b = int(ckpt["rows_b"])
        cols_b = int(ckpt["cols_b"])
        mrr_in_dim = int(ckpt["mrr_in_dim"])
        dct_k_side = int(ckpt["dct_k_side"])
        power_floor = float(ckpt.get("power_floor", 0.01))
        topo_gen_a = torch.Generator().manual_seed(int(ckpt["pretrain_seed"]))
        topo_gen_b = torch.Generator().manual_seed(int(ckpt["pretrain_seed"]) + 1)
        topology_a = build_mrr_bank_topology(
            rows=rows_a, cols=cols_a, physics=physics, generator=topo_gen_a
        )
        topology_b = build_mrr_bank_topology(
            rows=rows_b, cols=cols_b, physics=physics, generator=topo_gen_b
        )
        model = HybridSignedMRRClassifier(
            topology_a, topology_b,
            n_classes=n_classes, mrr_in_dim=mrr_in_dim,
            dct_k_side=dct_k_side, power_floor=power_floor,
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        # Freeze all Parameters. The composite-labels channel calls
        # model.forward with a variational-sample `params=params_full`; the
        # resulting autograd graph touches encoder_linear / bias_a / bias_b
        # / ideal_params. `fit_vi` only optimises (q_mean, q_log_std) via its
        # own Adam, but leaving these Parameters with requires_grad=True
        # wastes backprop work and accumulates stale .grad on the classifier.
        for p in model.parameters():
            p.requires_grad_(False)
        z_ref_full = model.ideal_params.detach().clone()
        ctx = _make_signed_hybrid_context(
            model, obs_sigma, noise_model, z_ref_full, label_batch=None,
            theta_offset_rad=theta_offset_eff,
        )
        # Canonical rows/cols for provenance: the calibrated layer's topology.
        rows_prov = rows_a
        cols_prov = cols_a
    elif architecture == "HybridSignedMRRReconstructor":
        # §2.3 regression analogue — fc1-only signed MRR + Linear(rows_a,
        # image_size²) head. Calibration state is bit-identical to the
        # Signed Hybrid Classifier (fc1: 2·rows_a·cols_a = 1024 θ), so
        # _make_signed_hybrid_context works unchanged — z_ref_full ==
        # model.ideal_params has shape (2·n_a,), which makes the fc2
        # slice (z_ref_full[2*n_a:]) an empty tensor that concatenates
        # trivially in full_state().
        rows_a = int(ckpt["rows_a"])
        cols_a = int(ckpt["cols_a"])
        image_size = int(ckpt.get("image_size", 28))
        mrr_in_dim = int(ckpt["mrr_in_dim"])
        dct_k_side = int(ckpt["dct_k_side"])
        power_floor = float(ckpt.get("power_floor", 0.01))
        topo_gen_a = torch.Generator().manual_seed(int(ckpt["pretrain_seed"]))
        topology_a = build_mrr_bank_topology(
            rows=rows_a, cols=cols_a, physics=physics, generator=topo_gen_a
        )
        aux_n_classes = int(ckpt.get("aux_n_classes", 0))
        model = HybridSignedMRRReconstructor(
            topology_a,
            image_size=image_size,
            mrr_in_dim=mrr_in_dim,
            dct_k_side=dct_k_side,
            power_floor=power_floor,
            aux_n_classes=aux_n_classes,
        )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        # Freeze all Parameters. The composite-labels channel calls
        # model.forward with a variational-sample `params=params_full`; the
        # resulting autograd graph touches encoder_linear / bias_a / bias_b
        # / ideal_params. `fit_vi` only optimises (q_mean, q_log_std) via its
        # own Adam, but leaving these Parameters with requires_grad=True
        # wastes backprop work and accumulates stale .grad on the classifier.
        for p in model.parameters():
            p.requires_grad_(False)
        z_ref_full = model.ideal_params.detach().clone()
        ctx = _make_signed_hybrid_context(
            model, obs_sigma, noise_model, z_ref_full, label_batch=None,
            theta_offset_rad=theta_offset_eff,
        )
        # Canonical rows/cols for provenance: the calibrated layer's topology.
        rows_prov = rows_a
        cols_prov = cols_a
    else:
        rows = int(ckpt["rows"])
        cols = int(ckpt["cols"])
        topo_gen = torch.Generator().manual_seed(int(ckpt["pretrain_seed"]))
        topology = build_mrr_bank_topology(
            rows=rows, cols=cols, physics=physics, generator=topo_gen
        )
        if architecture == "HybridMRRBankClassifier":
            model = HybridMRRBankClassifier(topology, n_classes=n_classes)
        elif architecture == "PureMRRBankClassifier":
            logit_gain = float(ckpt.get("logit_gain", 20.0))
            model = PureMRRBankClassifier(
                topology, n_classes=n_classes, logit_gain=logit_gain
            )
        else:
            raise ValueError(
                f"Unknown architecture in ckpt: {architecture!r}. "
                f"Expected PureMRRBankClassifier / HybridMRRBankClassifier / "
                f"HybridSignedMRRClassifier / HybridSignedMRRReconstructor."
            )
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        z_ref_full = model.ideal_params.detach().clone()
        ctx = _make_single_bank_context(
            model, obs_sigma, noise_model,
            theta_offset_rad=theta_offset_eff,
        )
        rows_prov = rows
        cols_prov = cols

    n_params = ctx.n_params_cal
    # Priors are built over the CALIBRATED slice only (fc1 for signed hybrid,
    # the full state for single-bank) and centred on z_ref_full's first
    # n_params entries.
    prior_mean_fab, prior_std_fab, prior_provenance = build_mrr_priors(
        cfg, n_params, z_ref_full[:n_params].detach().clone()
    )

    task_cfg = cfg["task"]
    test_data, val_data = load_mnist_test_val_split(
        task_cfg["dataset_root"],
        test_n=int(task_cfg["test_n"]),
        val_n=int(task_cfg["val_n"]),
        seed=int(cfg["rng"]["pretrain_prime"]),
        dataset_kind=str(task_cfg.get("dataset", "mnist")),
    )

    seed_cfg = cfg["seeds"]
    seed_start = (
        args.seed_start if args.seed_start is not None
        else int(seed_cfg["start"])
    )
    seed_end = (
        args.seed_end if args.seed_end is not None
        else int(seed_cfg["end"])
    )
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Composite-labels channel (§2.3 amendment, 2026-04-23). When enabled,
    # the calibrator observes obs.labels on a held val subset in addition to
    # the probe set. Only wired for HybridSignedMRRClassifier — single-bank
    # architectures get None, which is a no-op through the calibrator.
    composite_cfg = cfg.get("composite", {}) or {}
    composite_batch_size = int(composite_cfg.get("label_batch_size", 0))
    # sigma_label sets the pseudo-obs noise on softmax-residuals for the
    # IEKF path. VI path ignores this (it uses the proper Categorical
    # log-likelihood inside SignedMRRBankCalibrator.fit_window). 0.0 (and
    # the default when the key is missing) disables the label channel even
    # under IEKF — used to compare IEKF-probe-only vs IEKF-probe+label.
    composite_sigma_label = float(composite_cfg.get("sigma_label", 0.0))
    # Enable composite_label channel for:
    #   - HybridSignedMRRClassifier (legacy: forward returns logits)
    #   - HybridSignedMRRReconstructor with aux_n_classes>0 (new: forward_logits)
    ckpt_aux_n_classes = int(ckpt.get("aux_n_classes", 0))
    composite_enabled = (
        composite_batch_size > 0
        and (
            architecture == "HybridSignedMRRClassifier"
            or (
                architecture == "HybridSignedMRRReconstructor"
                and ckpt_aux_n_classes > 0
            )
        )
    )
    label_prime = int(cfg["rng"].get("label_prime", 88888))

    # Composite-pixels channel — recon analogue (2026-04-25). When enabled,
    # IEKF observes (target - reconstruction) on a held val batch as a
    # B·H·W-dim pseudo-observation. Designed to break the σ_lik regime
    # mismatch (σ_lik ≫ σ_step) on §2.3 recon, where probe-only cal
    # over-shoots in θ-space and triggers floor_fired at early windows.
    composite_pixel_batch_size = int(composite_cfg.get("pixel_batch_size", 0))
    composite_sigma_pixel = float(composite_cfg.get("sigma_pixel", 0.0))
    composite_pixel_enabled = (
        composite_pixel_batch_size > 0
        and architecture == "HybridSignedMRRReconstructor"
    )
    pixel_prime = int(cfg["rng"].get("pixel_prime", 77777))

    def build_seed_label_batch(seed: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not composite_enabled:
            return None
        n_val = int(val_data.x.shape[0])
        size = min(composite_batch_size, n_val)
        g_label = torch.Generator().manual_seed(label_prime + seed * 997)
        idx = torch.randperm(n_val, generator=g_label)[:size]
        return (val_data.x[idx].detach().clone(), val_data.y[idx].detach().clone())

    def build_seed_pixel_batch(seed: int) -> torch.Tensor | None:
        if not composite_pixel_enabled:
            return None
        n_val = int(val_data.x.shape[0])
        size = min(composite_pixel_batch_size, n_val)
        g_pix = torch.Generator().manual_seed(pixel_prime + seed * 991)
        idx = torch.randperm(n_val, generator=g_pix)[:size]
        return val_data.x[idx].detach().clone()

    # Probe stack. Built once per experiment (pre-seed-loop) so every seed
    # and every window sees the same probe bank — apples-to-apples against
    # the one-hot baseline. Fisher diag + run_seed both consume this stack.
    probe_prime = int(cfg["rng"].get("probe_prime", 20260424))
    probe_powers, probe_provenance = build_probe_stack(
        cfg, ctx.topology_cal.cols, probe_prime
    )
    print(
        f"Probe stack: {int(probe_powers.shape[0])} probes "
        f"(cols={int(probe_powers.shape[1])}); banks={probe_provenance}"
    )

    # Diagnose the stacked Jacobian at z_ref. eff-rank at 90% energy is the
    # same criterion as jacobian_diagnostics.json (signed hybrid baseline =
    # 106/1024 with eye(16)). Multi-probe rotation aims to lift this.
    z_ref_cal_for_fisher = z_ref_full[:n_params].detach().clone()
    J_at_ref = compute_obs_jacobian(ctx, z_ref_cal_for_fisher, probe_powers)
    eff_rank_90, kappa, s_max, s_min_pos = jacobian_eff_rank(
        J_at_ref, energy_frac=0.9
    )
    jacobian_summary = {
        "n_obs": int(J_at_ref.shape[0]),
        "n_params": int(J_at_ref.shape[1]),
        "eff_rank_90": eff_rank_90,
        "kappa": kappa,
        "s_max": s_max,
        "s_min_pos": s_min_pos,
    }
    print(
        f"  Jacobian: ({jacobian_summary['n_obs']}, {jacobian_summary['n_params']})  "
        f"eff-rank@90%={eff_rank_90}  κ={kappa:.2e}  "
        f"s_max={s_max:.3e}  s_min+={s_min_pos:.3e}"
    )

    # Controller dispatch. "shrinkage" → VI mean-field posterior.std (default,
    # pre-amendment path). "shrinkage_fisher" → replace posterior.std with
    # Fisher-likelihood std σ_lik = 1/√F_kk computed from the probe-observation
    # Jacobian at z_ref. Fisher restores the canonical Kalman gain; mean-field
    # VI was under-covering rank-deficit dims (see jacobian_diagnostics.json
    # eff-rank 106/1024 for signed Hybrid).
    controller = str(task_cfg.get("controller", "shrinkage"))
    sigma_lik_fisher: torch.Tensor | None = None
    fisher_summary: dict[str, Any] | None = None
    if controller == "shrinkage_fisher":
        print(f"Computing Fisher diag at z_ref (controller={controller})...")
        F_diag = J_at_ref.pow(2).sum(dim=0) / float(obs_sigma) ** 2
        sigma_lik_fisher = 1.0 / (F_diag + 1e-12).sqrt()
        torch.save(
            {
                "F_diag": F_diag,
                "sigma_lik": sigma_lik_fisher,
                "obs_sigma": obs_sigma,
                "z_ref_cal": z_ref_cal_for_fisher,
                "probe_powers": probe_powers,
            },
            output_dir / "fisher_diag.pt",
        )
        fisher_summary = {
            "F_diag_min": float(F_diag.min().item()),
            "F_diag_median": float(F_diag.median().item()),
            "F_diag_max": float(F_diag.max().item()),
            "sigma_lik_rms": float(sigma_lik_fisher.pow(2).mean().sqrt().item()),
            "sigma_lik_min": float(sigma_lik_fisher.min().item()),
            "sigma_lik_max": float(sigma_lik_fisher.max().item()),
        }
        print(
            f"  F_diag min/med/max = "
            f"{fisher_summary['F_diag_min']:.3e} / "
            f"{fisher_summary['F_diag_median']:.3e} / "
            f"{fisher_summary['F_diag_max']:.3e}"
        )
        print(
            f"  σ_lik rms={fisher_summary['sigma_lik_rms']:.3e}  "
            f"min={fisher_summary['sigma_lik_min']:.3e}  "
            f"max={fisher_summary['sigma_lik_max']:.3e}"
        )
    elif controller == "shrinkage_hybrid":
        # σ_eff = max(posterior.std, σ_lik at z_hat) computed per-window inside
        # run_seed — no pre-loop F_diag. The diagnostic artifact at z_ref is
        # still informative though; keep the printed summary untouched.
        print(
            f"Controller={controller}: σ_eff will be evaluated per-window at "
            f"z_hat (posterior.mean); no pre-loop Fisher computation."
        )
    elif controller != "shrinkage":
        raise ValueError(
            f"Unknown controller {controller!r}; expected "
            f"'shrinkage', 'shrinkage_fisher', or 'shrinkage_hybrid'."
        )

    # Write a provenance record up front.
    provenance = {
        "config_path": str(args.config),
        "config_sha256": _config_sha256(args.config),
        "ckpt_path": str(ckpt_path),
        "ckpt_architecture": architecture,
        "ckpt_pretrain_seed": int(ckpt["pretrain_seed"]),
        # Classifier ckpt → "accuracy_ideal"; Reconstructor ckpt → "val_rmse_ideal".
        # Provenance just records whichever exists (NaN if neither does).
        "ckpt_accuracy_ideal": float(
            ckpt.get("accuracy_ideal", ckpt.get("val_rmse_ideal", float("nan")))
        ),
        "ckpt_epochs_used": int(ckpt["epochs_used"]),
        "rows": rows_prov,
        "cols": cols_prov,
        "n_params": n_params,
        "n_params_cal": ctx.n_params_cal,
        "n_classes": n_classes,
        "photonic_trainable": int(ckpt["photonic_trainable"]),
        "electronic_trainable": int(ckpt["electronic_trainable"]),
        "prior_provenance": prior_provenance,
        "seeds": {"start": seed_start, "end": seed_end},
        "composite": {
            "enabled": bool(composite_enabled),
            "label_batch_size": composite_batch_size,
            "label_prime": label_prime,
            "sigma_label": composite_sigma_label,
            "used_in_iekf": bool(
                composite_enabled
                and inference_method == "iekf"
                and composite_sigma_label > 0.0
            ),
            "pixel_enabled": bool(composite_pixel_enabled),
            "pixel_batch_size": composite_pixel_batch_size,
            "pixel_prime": pixel_prime,
            "sigma_pixel": composite_sigma_pixel,
            "pixel_used_in_iekf": bool(
                composite_pixel_enabled
                and inference_method == "iekf"
                and composite_sigma_pixel > 0.0
            ),
        },
        "controller": controller,
        "fisher_summary": fisher_summary,
        "probe_stack": {
            "n_probes": int(probe_powers.shape[0]),
            "cols": int(probe_powers.shape[1]),
            "banks": probe_provenance,
            "probe_prime": probe_prime,
        },
        "jacobian_summary": jacobian_summary,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
    }
    with open(output_dir / "run_provenance.json", "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    for seed in range(seed_start, seed_end):
        print(f"\n=== seed {seed} ===")
        if composite_enabled or composite_pixel_enabled:
            label_batch = build_seed_label_batch(seed)
            pixel_batch = build_seed_pixel_batch(seed)
            seed_ctx = _make_signed_hybrid_context(
                model, obs_sigma, noise_model, z_ref_full,
                label_batch=label_batch,
                pixel_batch=pixel_batch,
                theta_offset_rad=theta_offset_eff,
            )
        else:
            seed_ctx = ctx
        record = run_seed(
            cfg, seed, model, z_ref_full, prior_mean_fab, prior_std_fab,
            test_data, val_data, seed_ctx,
            sigma_lik_fisher=sigma_lik_fisher,
            probe_powers=probe_powers,
            controller=controller,
            obs_sigma=obs_sigma,
            composite_sigma_label=composite_sigma_label,
            composite_sigma_pixel=composite_sigma_pixel,
        )
        out_path = output_dir / f"seed_{seed:03d}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        # Compact summary to stdout.
        for mode_name in record["prior_modes"]:
            rows_m = record[f"mode_{mode_name}"]
            acc_true_last = rows_m[-1]["acc_true"]
            acc_cal_last = rows_m[-1]["acc_cal"]
            acc_mean_true = sum(r["acc_true"] for r in rows_m) / len(rows_m)
            acc_mean_cal = sum(r["acc_cal"] for r in rows_m) / len(rows_m)
            floor_fired_n = sum(1 for r in rows_m if r["floor_fired"])
            print(
                f"  [{mode_name:>18s}]  "
                f"mean(acc_true)={acc_mean_true:.3f}  "
                f"mean(acc_cal)={acc_mean_cal:.3f}  "
                f"Δ={acc_mean_cal - acc_mean_true:+.3f}  "
                f"final(cal)={acc_cal_last:.3f}  "
                f"floor_fired={floor_fired_n}/{len(rows_m)}"
            )
        print(f"  oracle={record['oracle_acc']:.3f}")
        print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()

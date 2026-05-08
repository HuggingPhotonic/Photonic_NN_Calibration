"""§2.3 task-recovery deployment run — per-window cal/uncal/oracle eval.

Pipeline per seed:
    1. Load pre-trained classifier (state_dict + ideal_params = z_ref).
    2. Build fabrication std from LUT; sample a drift + control trajectory.
       Drift is Brownian (random walk) so that Var[z_w] accumulates in w —
       only then does uncal accuracy decay, giving §2.3 its recovery story.
    3. For w in 0..N-1:
         z_uncal[w] = z_ref + cum_drift[w] + ctrl_noise[w]
           counterfactual: what the hardware WOULD look like if no
           controller had ever run. Used as the acc_uncal baseline so
           "uncal vs cal" is a proper no-controller-vs-active-controller
           comparison, not a "stay put vs move" one.
         z_true[w]  = z_uncal[w] + control_cumulative
           ACTUAL deployed state — what the calibrator's probes see.
           control_cumulative = Σ_{k<w} control_increment[k] is the
           physically applied correction inherited from prior windows —
           i.e. the loop is CLOSED at the hardware level, not report-only.
         Generate identity-basis probe intensity: I_obs = |U(z_true)|² + noise
         Fit ClementsCalibrator VI posterior with FABRICATION_SCALE prior,
             PHYSICS_RELAY transition (carries posterior_mean + Kalman-predict std).
         z_hat[w] = posterior.mean
         Apply task-level calibration controller (config: task.controller):
           - shrinkage (default): per-coord James-Stein weights
             w_i = σ_prior_i² / (σ_prior_i² + σ_post_i²)
             z_cal[w] = z_true[w] + w ⊙ (z_ref - z_hat[w])
             Zero hyperparameters. θ/φ blocks get independent weights.
           - gain_search (ablation): scalar g* selected against val accuracy
             from `task.gain_grid`; z_cal = z_true + g* · (z_ref - z_hat).
         Safety floor: if val_acc(z_cal) < val_acc(z_true), fall back to
         z_cal = z_true AND control_increment = 0 (nothing committed to
         hardware). Guarantees cal ≥ uncal on held-out data.
         control_cumulative += (z_cal - z_true) — survives into next window.
         Evaluate classifier on MNIST test with three phase vectors:
             oracle = z_ref
             uncal  = z_true[w]
             cal    = z_cal[w]
       Log (acc_*, controller diagnostics, safety_floor_used, rms_residual).
    4. Write seed_NNN.json to `output_dir`.

The shrinkage controller is the first-principles Bayesian answer under
the Gaussian-Gaussian approximation that VI already commits to: the
posterior mean under a Gaussian prior + Gaussian likelihood is linear
shrinkage. It uses the posterior FULLY (mean + std), decouples θ from
φ by construction, and has no tunable knobs — so it cannot be accused
of "tuning to the deployment set", unlike val-task gradient descent.

Usage:
    python -m experiments.task_recovery_pilot.run \
        --config experiments/task_recovery_pilot/config_clements_mnist_hybrid.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.calibrator import (
    ClementsCalibrator,
    ELBOTolerance,
    JointObservation,
    ReckCalibrator,
    build_clements_mesh,
    build_reck_mesh,
    clements_unitary,
    intensity_from_unitary,
    reck_unitary,
)
from src.calibrator.clements import ClementsMesh
from src.calibrator.reck import ReckMesh
from src.likelihood.joint import NoiseModel
from src.priors.fabrication import fabrication_monte_carlo, load_coupler_lut
from src.priors.modes import PriorMode, TransitionMode, kalman_ar1_predict
from src.tasks.mnist_classification import (
    HybridClementsClassifier,
    HybridReckClassifier,
    PureClementsClassifier,
    PureReckClassifier,
    basis_aware_shrinkage_correction,
    evaluate_accuracy,
    gain_search,
    load_mnist_test_val_split,
    shrinkage_correction,
)


# Topology dispatch — maps an architecture string recorded in the pretrain
# ckpt to (mesh builder, unitary function, calibrator class, classifier
# class). Keeps the §2.3 deployment pipeline architecture-agnostic:
# everything downstream of dispatch uses the returned callables, so Reck
# and Clements follow the same control / evaluation / diagnostics paths.
_TOPOLOGY_REGISTRY: dict[str, dict] = {
    "HybridClementsClassifier": {
        "mesh_builder": build_clements_mesh,
        "unitary_fn": clements_unitary,
        "calibrator_cls": ClementsCalibrator,
        "classifier_cls": HybridClementsClassifier,
    },
    "PureClementsClassifier": {
        "mesh_builder": build_clements_mesh,
        "unitary_fn": clements_unitary,
        "calibrator_cls": ClementsCalibrator,
        "classifier_cls": PureClementsClassifier,
    },
    "HybridReckClassifier": {
        "mesh_builder": build_reck_mesh,
        "unitary_fn": reck_unitary,
        "calibrator_cls": ReckCalibrator,
        "classifier_cls": HybridReckClassifier,
    },
    "PureReckClassifier": {
        "mesh_builder": build_reck_mesh,
        "unitary_fn": reck_unitary,
        "calibrator_cls": ReckCalibrator,
        "classifier_cls": PureReckClassifier,
    },
}


def _git_sha(cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            check=True,
            timeout=5,
            text=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _config_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unitary_fidelity(U_a: torch.Tensor, U_b: torch.Tensor) -> float:
    """Normalized operator fidelity F = |tr(U_a† U_b)|² / N², in [0, 1]."""
    n = U_a.shape[0]
    tr = torch.einsum("ij,ij->", U_a.conj(), U_b).abs().pow(2)
    return float(tr.item() / (n * n))


def _op_distance(U_a: torch.Tensor, U_b: torch.Tensor) -> float:
    """Frobenius operator distance ‖U_a − U_b‖_F / √(2N), in [0, 1] for unitary pair."""
    n = U_a.shape[0]
    diff = (U_a - U_b).reshape(-1)
    return float((diff.conj() @ diff).real.sqrt().item() / math.sqrt(2.0 * n))


def build_input_field(n_modes: int, bank: str) -> torch.Tensor:
    """Return probe bank as (n_modes, n_probes) complex64 — columns = probe fields.

    'identity'     : N standard basis probes (legacy §2.3 default).
    'anchor_46'    : Proposition 1 phase-diverse set
                      {e_j} ∪ {(e_1+e_j)/√2} ∪ {(e_1+i·e_j)/√2}, j=2..N → 3N−2.
                      Closes the output-diag gauge — principled choice.
    'adjacent_46'  : Adjacent-pair analogue: {e_j} ∪ {(e_i+e_{i+1})/√2} ∪
                      {(e_i+i·e_{i+1})/√2}. Same budget, different structure.
                      Ablation vs anchor_46 isolates anchor-choice effect.
    'identity_46'  : N repeated 2.875× (46 intensity probes but only N DOF).
                      Ablation vs anchor_46 isolates phase-diversity from budget.
    'random_46'    : 46 random unit-norm complex probes. Tests whether ANY
                      diversity works or structural design matters.
    """
    if bank == "identity":
        return torch.eye(n_modes, dtype=torch.complex64)
    if bank == "anchor_46":
        sqrt2 = math.sqrt(2.0)
        cols: list[torch.Tensor] = [torch.eye(n_modes, dtype=torch.complex64)]
        e1 = torch.zeros(n_modes, dtype=torch.complex64)
        e1[0] = 1.0
        for j in range(1, n_modes):
            ej = torch.zeros(n_modes, dtype=torch.complex64)
            ej[j] = 1.0
            cols.append(((e1 + ej) / sqrt2).unsqueeze(1))
            cols.append(((e1 + 1j * ej) / sqrt2).unsqueeze(1))
        return torch.cat(cols, dim=1)
    if bank == "adjacent_46":
        sqrt2 = math.sqrt(2.0)
        cols = [torch.eye(n_modes, dtype=torch.complex64)]
        for i in range(n_modes - 1):
            ei = torch.zeros(n_modes, dtype=torch.complex64); ei[i] = 1.0
            ej = torch.zeros(n_modes, dtype=torch.complex64); ej[i + 1] = 1.0
            cols.append(((ei + ej) / sqrt2).unsqueeze(1))
            cols.append(((ei + 1j * ej) / sqrt2).unsqueeze(1))
        return torch.cat(cols, dim=1)
    if bank == "identity_46":
        # 46 intensity channels but every probe is still an e_j — zero phase
        # diversity. Matches anchor_46 budget; should recover identity-16's ρ.
        I = torch.eye(n_modes, dtype=torch.complex64)
        reps = [I]
        remaining = 46 - n_modes
        # Cycle through identity cols to pad to 46.
        for j in range(remaining):
            reps.append(I[:, j % n_modes].unsqueeze(1))
        return torch.cat(reps, dim=1)
    if bank == "random_46":
        gen = torch.Generator().manual_seed(20260421)  # fixed: reproducibility.
        real = torch.randn(n_modes, 46, generator=gen)
        imag = torch.randn(n_modes, 46, generator=gen)
        probes = (real + 1j * imag).to(torch.complex64)
        # Normalise column-wise to unit L2 — matches anchor_46's unit-norm cols.
        norms = probes.abs().pow(2).sum(dim=0, keepdim=True).sqrt()
        return probes / norms
    # Truncated anchor banks for the EKF probe-budget sweep (Sprint 2 follow-up).
    # bank == "anchor_K{K}" with K in {5, 10, 20} returns a structured subset of
    # anchor_46 so the small-K runs share the same phase-diversity recipe as the
    # canonical K=46 reference. Each subset rotates through the
    # [identity, (e1+ej)/√2, (e1+i*ej)/√2] structure to keep phase coverage.
    if bank.startswith("anchor_K"):
        K = int(bank[len("anchor_K"):])
        if K < 1 or K > 46:
            raise ValueError(f"anchor_K{K}: K must be in [1, 46]")
        full = build_input_field(n_modes, "anchor_46")  # (n_modes, 46)
        # Greedy stride to keep mix of identity, real-pair, imag-pair columns.
        # anchor_46 columns: [0..15]=identity, [16,18,...,44]=real pairs,
        # [17,19,...,45]=imag pairs. Use evenly-spaced indices over [0,46).
        stride = max(1, 46 // K)
        idx = list(range(0, 46, stride))[:K]
        if len(idx) < K:
            # Fill any remaining with the last few columns (rarely hit).
            extra = [j for j in range(46) if j not in idx][: K - len(idx)]
            idx = sorted(idx + extra)
        return full[:, idx].contiguous()
    raise ValueError(
        f"unknown probe bank {bank!r}; "
        "expected identity | anchor_46 | adjacent_46 | identity_46 | random_46"
        " | anchor_K{K} for K in [1,46]"
    )


def build_fab_std(
    mesh: ClementsMesh | ReckMesh, prior_cfg: dict
) -> tuple[torch.Tensor, dict]:
    """Same LUT-pushforward fab_std as experiments.clements_pilot.run.

    Copied verbatim (minus synthetic fallback) so that §2.3 shares a
    physics-derived prior with §2.2. Intentional duplication — the two
    pilots are meant to be independently auditable.
    """
    fab_cfg = prior_cfg["fabrication"]
    lut_path = Path(fab_cfg["coupler_lut_path"]).resolve()
    matrix_key = fab_cfg["coupler_matrix_key"]
    luts = load_coupler_lut(lut_path, matrix_keys=(matrix_key,))

    value_clamp = fab_cfg.get("theta_value_clamp")
    rng = np.random.default_rng(fab_cfg.get("mc_seed", 42))
    result = fabrication_monte_carlo(
        luts=luts,
        nominal_geometry=fab_cfg["nominal_geometry"],
        sigma_geometry=fab_cfg["std_geometry"],
        n_samples=fab_cfg.get("n_mc_samples", 30_000),
        rng=rng,
        clip_to_lut_domain=fab_cfg.get("clip_to_lut_domain", True),
        value_clamps={matrix_key: tuple(value_clamp)} if value_clamp else None,
    )
    theta_std = float(result.sample_std[matrix_key])
    theta_mean = float(result.sample_mean[matrix_key])
    phi_std = float(fab_cfg["phi_std_rad"])

    fab_std = torch.empty(mesh.n_params, dtype=torch.float32)
    fab_std[: mesh.n_mzi] = theta_std
    fab_std[mesh.n_mzi :] = phi_std

    provenance = {
        "source": "lumerical_mc",
        "lut_path": str(lut_path),
        "coupler_matrix_key": matrix_key,
        "theta_block": {"sample_std": theta_std, "sample_mean": theta_mean},
        "phi_block": {"std_rad": phi_std},
    }
    return fab_std, provenance


def build_block_std(
    mesh: ClementsMesh | ReckMesh, block_cfg: dict
) -> torch.Tensor:
    std = torch.empty(mesh.n_params, dtype=torch.float32)
    std[: mesh.n_mzi] = float(block_cfg["theta_std_rad"])
    std[mesh.n_mzi :] = float(block_cfg["phi_std_rad"])
    return std


def sample_drift_trajectory(
    drift_std: torch.Tensor,
    n_windows: int,
    corr_length: float,
    rng: torch.Generator,
) -> torch.Tensor:
    """Stationary AR(1) drift. Var[traj_w] = drift_std² for all w."""
    n_params = drift_std.shape[0]
    rho = math.exp(-1.0 / max(corr_length, 1e-9))
    innov_scale = math.sqrt(max(1.0 - rho * rho, 1e-12))
    traj = torch.empty(n_windows, n_params)
    prev = torch.zeros(n_params)
    for w in range(n_windows):
        eps = torch.randn(n_params, generator=rng)
        prev = rho * prev + innov_scale * eps
        traj[w] = drift_std * prev
    return traj


def _ekf_window_update(
    mesh,
    input_field_window: torch.Tensor,
    z_prior_mean: torch.Tensor,
    z_prior_std: torch.Tensor,
    I_obs: torch.Tensor,
    sigma_obs_grid: torch.Tensor,
    unitary_fn,
):
    """Single-step closed-form EKF posterior update at one window.

    Linearises the photonic forward map h(z, x) at the prior mean and
    applies a Kalman gain. Returns (mean, std) of the diagonal Gaussian
    posterior approximation.
    """
    z_lin = z_prior_mean.detach().clone()
    # Forward-mode Jacobian via torch.func.jacrev for efficiency
    from torch.func import jacrev
    def _fwd(z):
        U = unitary_fn(mesh, z)
        return intensity_from_unitary(U, input_field_window).flatten()
    J = jacrev(_fwd)(z_lin)                      # (n_obs, n_z)
    h_pred = _fwd(z_lin).detach()                # (n_obs,)
    n_z = z_lin.numel()
    P_diag = (z_prior_std.detach() ** 2)         # (n_z,)
    R_diag = (sigma_obs_grid.detach().flatten() ** 2)  # (n_obs,)
    # Innovation covariance S = J P J^T + R, scalar form via diag P/R
    JP = J * P_diag.unsqueeze(0)                 # (n_obs, n_z)
    S = JP @ J.T + torch.diag(R_diag)            # (n_obs, n_obs)
    innovation = (I_obs.flatten() - h_pred)      # (n_obs,)
    # Solve S a = innovation, then K = P J^T S^{-1}, but compute K @ innovation directly
    a = torch.linalg.solve(S, innovation)        # (n_obs,)
    z_post_mean = z_lin + (J.T @ a) * P_diag     # P J^T a, P diagonal
    # Posterior covariance P_post = P - P J^T S^{-1} J P
    PJt = (P_diag.unsqueeze(1) * J.T)            # (n_z, n_obs); same as P @ J.T
    M = torch.linalg.solve(S, J)                 # (n_obs, n_z)
    P_post = torch.diag(P_diag) - PJt @ M
    # Diagonal posterior std (clamp for numerical positivity)
    std_post = torch.sqrt(torch.clamp(torch.diag(P_post), min=1e-12))
    return z_post_mean.detach(), std_post.detach()


def sample_brownian_drift(
    step_std: torch.Tensor,
    n_windows: int,
    rng: torch.Generator,
    distribution: str = "gaussian",
) -> torch.Tensor:
    """Random walk: z[w] = z[w-1] + step_std·eps[w].

    Non-stationary — Var[z_w] = (w+1) · step_std², so the trajectory
    accumulates magnitude over windows. Used by §2.3 to make uncal
    accuracy decay over time (task-recovery narrative).

    Sprint 2: optional `distribution="student_t3"` swaps the torch.randn
    innovation for a df=3 t-distributed innovation, rescaled to unit
    variance, modelling heavy-tailed drift events.
    """
    n_params = step_std.shape[0]
    traj = torch.empty(n_windows, n_params)
    cum = torch.zeros(n_params)
    if distribution == "gaussian":
        for w in range(n_windows):
            eps = torch.randn(n_params, generator=rng)
            cum = cum + step_std * eps
            traj[w] = cum
    elif distribution == "student_t3":
        df = 3.0
        scale = 1.0 / math.sqrt(df / (df - 2))  # rescale to unit variance
        for w in range(n_windows):
            num = torch.randn(n_params, generator=rng)
            chi2 = torch.zeros(n_params)
            for _ in range(int(df)):
                g = torch.randn(n_params, generator=rng)
                chi2 = chi2 + g * g
            eps = (num / torch.sqrt(chi2 / df)) * scale
            cum = cum + step_std * eps
            traj[w] = cum
    else:
        raise ValueError(f"Unknown drift distribution: {distribution}")
    return traj


def sample_control_trajectory(
    control_std: torch.Tensor, n_windows: int, rng: torch.Generator
) -> torch.Tensor:
    n_params = control_std.shape[0]
    traj = torch.empty(n_windows, n_params)
    for w in range(n_windows):
        traj[w] = control_std * torch.randn(n_params, generator=rng)
    return traj


def _compute_task_basis(
    model: torch.nn.Module,
    val_data,
    z_lin: torch.Tensor,
    *,
    n_samples: int,
    tau: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute P_T(z_lin) from gradient covariance on a val subsample.

    G_T = (1/N) Σ_i ∇_z L(x_i,y_i; z_lin) ∇_z L(x_i,y_i; z_lin)^⊤

    Top-k eigenvectors are taken so their cumulative energy ≥ τ. Returns
    (P_T, info) where P_T is (n_params, k_task) orthonormal columns and
    info includes eigvals for logging. Matches diag_posterior_decomposition
    conventions (τ=0.95 → k_task=16 on anchor_46 DR).
    """
    xs = val_data.x[:n_samples]
    ys = val_data.y[:n_samples]
    n_params = int(z_lin.numel())
    G = torch.zeros(n_params, n_params, dtype=torch.float64)
    for j in range(xs.size(0)):
        z = z_lin.detach().clone().to(torch.float32).requires_grad_(True)
        logits = model(xs[j : j + 1], params=z)
        loss = F.cross_entropy(logits, ys[j : j + 1])
        (g,) = torch.autograd.grad(loss, z)
        g64 = g.detach().to(torch.float64).view(-1, 1)
        G += g64 @ g64.T
    G = G / max(int(xs.size(0)), 1)
    eigvals, eigvecs = torch.linalg.eigh(G)
    order = torch.argsort(eigvals, descending=True)
    eigvals_desc = eigvals[order].clamp_min(0.0)
    eigvecs_desc = eigvecs[:, order]
    total = float(eigvals_desc.sum().item())
    if total <= 0.0:
        k = 1
    else:
        cum = torch.cumsum(eigvals_desc, dim=0) / total
        k = int((cum < tau).sum().item()) + 1
    k = max(k, 1)
    P_T = eigvecs_desc[:, :k].contiguous()
    info = {
        "k_task": int(k),
        "eig_top": eigvals_desc[: min(k, 8)].to(torch.float32).tolist(),
        "total_energy": total,
    }
    return P_T, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--seed-end", type=int, default=None)
    # Diagnostic B: replace VI posterior with the oracle (z_hat=z_true,
    # σ_post→0 so shrinkage weight w→1) ONLY for the controller step.
    # VI still runs and its output is still used for the next-window
    # relay — so this isolates "is the controller/safety-floor pipeline
    # the bottleneck assuming an oracle posterior?" from "is the
    # posterior itself weak?". Expected under bypass: acc_cal ≡ oracle
    # every window, because z_cal_candidate = z_true + 1·(z_ref - z_true)
    # = z_ref. Any window where acc_cal < oracle localises the bug to
    # the controller or safety-floor branch.
    parser.add_argument(
        "--bypass-posterior",
        action="store_true",
        help="Diagnostic B: override z_hat := z_true and σ_post := 1e-6 "
        "in the controller call (VI unchanged). If cal still lags oracle, "
        "controller/safety-floor is the bottleneck.",
    )
    # Warm-start ablation: replace VI's fixed σ_q(0)=0.1 init with a
    # physically-motivated width. `step` = drift-step std (one-window
    # Kalman-predict width assuming previous posterior was exact). `prior`
    # = current effective_prior.std (= fab at w0, Kalman-inflated relay
    # thereafter). `none` (default) keeps the §1/§2.2 fixed-0.1 init —
    # lower init width can starve the exploration, wider init can escape
    # an over-confident prior basin carried from previous windows.
    parser.add_argument(
        "--vi-warm-start",
        choices=["none", "step", "prior"],
        default="none",
        help="VI σ_q(0) init mode: none=fixed 0.1 (default), "
        "step=per-coord drift_std_vec, prior=per-coord prior.std. "
        "w0 uses fab prior for step mode (no μ_{w-1} yet).",
    )
    # ELBO trace tail — write the last N ELBO values per window into the
    # seed JSON record. Used to check whether VI actually converged at
    # max_steps (trace still descending → optimizer-truncation, not model).
    parser.add_argument(
        "--elbo-trace-tail",
        type=int,
        default=0,
        help="If >0, include last N ELBO values per calibrated window in "
        "seed_NNN.json under the 'elbo_tail' key. Default 0 = off.",
    )
    # Posterior-std floor — apply an element-wise lower bound to post.std
    # BEFORE it is consumed by (a) the shrinkage controller and (b) the
    # relay into the next window's effective_prior_std. Implements the
    # covariance-floor prescription from the v2 breakthrough plan (§6.2):
    # prevents the "VI shrinks σ_post → relay_std shrinks → next window's
    # prior pulls VI tight → σ_post shrinks further" feedback loop that
    # makes the posterior overconfident about a biased mean. `step` uses
    # the drift-step std (σ_φ=0.10, σ_θ=0.02) as the floor — the minimum
    # uncertainty that survives the Brownian process noise per window.
    parser.add_argument(
        "--posterior-std-floor",
        choices=["none", "step"],
        default="none",
        help="Element-wise lower bound on post.std. 'step' = clamp each "
        "coord ≥ drift_std_vec (breaks spread-collapse feedback loop). "
        "Does NOT change VI internals — only what downstream consumes.",
    )
    # Basis-aware shrinkage controller (A1). Element-wise shrinkage is
    # blind to the rotation of the task subspace P_T under Brownian drift
    # (α_cross(P_T(w=9), P_T(w=0)) = 0.37 on anchor_46 DR). The basis-
    # aware controller recomputes P_T(z_current) at each window via the
    # gradient-covariance G_T = E[∇L ∇L^⊤], projects the 240-D posterior
    # into the top-k task subspace (dense k×k Σ_r), and does matrix
    # shrinkage there — then lifts back to 240-D. Orthogonal complement
    # is either zeroed (default) or passed through element-wise.
    parser.add_argument(
        "--controller",
        choices=["shrinkage", "gain_search", "basis_aware"],
        default=None,
        help="Controller override. 'basis_aware' = matrix shrinkage in "
        "adaptive task basis P_T(z_current). None (default) = whatever "
        "task.controller says in the yaml.",
    )
    parser.add_argument(
        "--basis-aware-n-val",
        type=int,
        default=200,
        help="Val samples used to estimate G_T for P_T each window. "
        "200 is a good speed/signal trade-off; 500 adds ~2× cost. "
        "Only used when --controller basis_aware.",
    )
    parser.add_argument(
        "--basis-aware-tau",
        type=float,
        default=0.95,
        help="Cumulative-energy threshold τ for task-rank k_task. "
        "Top-k eigvecs of G_T with Σ λ_i ≥ τ Σ λ define P_T.",
    )
    parser.add_argument(
        "--basis-aware-ortho",
        choices=["zero", "diag"],
        default="zero",
        help="How to handle orthogonal complement of P_T. 'zero' = no "
        "correction outside task subspace (default, cleanest). 'diag' = "
        "element-wise shrinkage in ⊥ (additive to task-basis correction).",
    )
    # Safety-floor ablation (D1). Val-set binomial std on acc @ n=2500 is
    # ~0.010, and FLOOR fires 6-8/10 windows on anchor_46 DR seed 0 — if
    # many of those triggers are sub-1σ noise bites, the floor is silently
    # killing real improvements. Options: (a) hard-disable, (b) require a
    # minimum margin before reverting. margin=0.0 reproduces legacy behavior.
    parser.add_argument(
        "--disable-safety-floor",
        action="store_true",
        help="D1: skip the val_acc(z_cal)<val_acc(z_true) comparison and "
        "always commit the controller's candidate. Use to test whether "
        "FLOOR is blocking real-but-subthreshold improvements.",
    )
    parser.add_argument(
        "--safety-floor-margin",
        type=float,
        default=0.0,
        help="Require val_acc_candidate > val_acc_state + margin to commit. "
        "margin=0.01 ≈ 1σ val binomial noise; makes FLOOR robust to "
        "sub-sigma noise bites.",
    )
    # Gain-grid override (D3). lets us force a single gain value via CLI
    # without editing the yaml; e.g. --gain-grid 1.0 tests full blind
    # correction. Takes precedence over task.gain_grid when set.
    parser.add_argument(
        "--gain-grid",
        type=str,
        default=None,
        help="Comma-sep gain grid override for gain_search controller, "
        "e.g. '1.0' or '0.5,1.0,1.5'. Default None = use task.gain_grid.",
    )
    # Output-dir suffix for keeping parallel variants from clobbering
    # each other in root. Appended after all other subdir logic.
    parser.add_argument(
        "--output-suffix",
        type=str,
        default=None,
        help="Append a subdir to output_dir (e.g. 'shrink_baseline'). "
        "Used to keep parallel controller runs separated on disk.",
    )
    parser.add_argument(
        "--n-windows",
        type=int,
        default=None,
        help="Override drift.n_windows from the yaml. Used for long-horizon "
        "closed-loop experiments (e.g. 30 windows to test late-stage recovery).",
    )
    parser.add_argument(
        "--iekf-iterations",
        type=int,
        default=1,
        help="Iterated-EKF outer rounds inside fit_window. 1 = current "
        "single-shot VI. >1 warm-starts VI from the previous round's "
        "posterior (mean, std), which re-linearises the MF-Gaussian "
        "approximation at a better center and consumes the O(|Δz|²) bias "
        "term iteratively. Same prior/likelihood/tolerance.",
    )
    parser.add_argument(
        "--iekf-tol",
        type=float,
        default=1e-3,
        help="Early-stop tolerance on ‖μ_t − μ_{t−1}‖_∞ (rad) for the IEKF "
        "outer loop. Default 1e-3 ≈ 0.057°.",
    )
    # Moving-Horizon Estimation (MHE). Joint MAP over the last K windows'
    # latent states, stitched by a Brownian transition with committed u's.
    # K=1 is bit-identical to the single-window baseline (skips MHE entirely).
    # K>1 buffers past K-1 observation tensors and u's and calls
    # ClementsCalibrator.fit_mhe after warm-up. Only the final-block mean
    # z_w is fed to the controller; intermediate blocks are stored as side
    # info for diagnostics.
    parser.add_argument(
        "--mhe-K",
        type=int,
        default=1,
        help="Moving-horizon window length. 1 (default) = single-window "
        ">=2 = joint MAP over last K windows. Warm-up uses fit_window "
        "until w >= K-1.",
    )
    # Anti-windup Rollback. Before the FLOOR check at window w+1, compare
    # val_acc(z_true_{w+1}) — which includes previously committed u's — to
    # the running best. If it has dropped by more than α·σ_val binomial
    # noise, revert the most recent L commits. α=0 disables (default).
    parser.add_argument(
        "--rollback-sigma",
        type=float,
        default=0.0,
        help="Rollback trigger: revert last L commits if val_acc drops "
        "more than α·σ_val below the running best. 0.0 disables rollback.",
    )
    parser.add_argument(
        "--rollback-length",
        type=int,
        default=1,
        help="Number of most recent commits to undo on a rollback trigger.",
    )
    # Structured VI. Default 'meanfield' reproduces the legacy single-diag-
    # Gaussian posterior bit-for-bit (same VI optimizer call, same KL, same
    # eps stream). 'blockdiag' swaps in one lower-triangular Cholesky per
    # Clements column — capturing within-column θ/φ correlations while
    # leaving between-column dims independent. Targets the MF Tierney–Kadane
    # bias O(σ²·∂²log ℓ/∂z_i∂z_j) on correlated parameters.
    parser.add_argument(
        "--vi-family",
        type=str,
        choices=("meanfield", "blockdiag"),
        default="meanfield",
        help="Variational family: 'meanfield' (default, legacy) or "
        "'blockdiag' (column-block Cholesky). blockdiag exposes full "
        "block covariances via Posterior.block_chol for diagnostics.",
    )
    # Adaptive probe bank. At each calibration window, build a pool of
    # N_pool random unit-norm probes and pick `k` of them (k = width of
    # the yaml-configured bank) that maximise the principal-angle
    # alignment of their intensity-sensitivity Jacobian with the task
    # subspace P_T(z_hat_proxy). z_hat_proxy = μ_{w-1} (previous posterior
    # mean) — the best observable estimate of z_true when the ground
    # truth is hidden. At w=0 we use z_ref as the proxy. This targets
    # the α_cross(P_T(z_true(w=9)), P_T(z_ref)) = 0.37 drift observed on
    # anchor_46 DR: stale P_T basis → stale probe bank → information-
    # starved VI. Default OFF so all existing runs stay bit-identical.
    parser.add_argument(
        "--adaptive-probes",
        action="store_true",
        help="Enable per-window adaptive probe selection from a pool. "
        "Re-computes P_T(z_hat_proxy) each window, picks the top-k probes "
        "whose task-projected sensitivity Jacobian best spans P_T. "
        "Default OFF (static probes.bank from yaml).",
    )
    parser.add_argument(
        "--probe-pool-size",
        type=int,
        default=500,
        help="Size of the random probe pool (complex unit-norm fields). "
        "Only used when --adaptive-probes is set.",
    )
    parser.add_argument(
        "--probe-selector",
        choices=("greedy", "svd"),
        default="greedy",
        help="Pool-to-bank selector: 'greedy' = QR with column pivoting "
        "on the task-projected Jacobian; 'svd' = top-k by Frobenius "
        "energy. greedy is the default (better coverage).",
    )
    parser.add_argument(
        "--probe-pool-seed",
        type=int,
        default=1234,
        help="Seed for the random probe pool. Independent of per-seed "
        "drift/VI RNG so pool contents are shared across seeds.",
    )
    parser.add_argument(
        "--adaptive-probes-n-val",
        type=int,
        default=200,
        help="Val samples used to estimate P_T(z_hat_proxy) each window. "
        "Same cost/signal trade-off as --basis-aware-n-val.",
    )
    parser.add_argument(
        "--adaptive-probes-tau",
        type=float,
        default=0.95,
        help="Cumulative-energy threshold for task-rank k_task when "
        "building P_T for adaptive probe selection.",
    )
    # Deployment-feasibility ablation: compute P_T once at w=0 and freeze
    # it for all subsequent windows. Motivation: per-window P_T recompute
    # needs val labels every window, which is operationally hard in
    # deployment. A factory-calibrated static P_T is cheaper. This flag
    # lets us measure how much (if any) adapt/composite gain is carried
    # by dynamic P_T updates vs a one-shot w=0 basis.
    parser.add_argument(
        "--freeze-task-basis",
        action="store_true",
        help="Compute P_T only at w=0 (for adaptive probes) and freeze for "
        "all subsequent windows. Probe selection still adapts to current "
        "z_hat_proxy, only the task-subspace basis is frozen.",
    )
    # ---------------------------------------------------------------
    # Sprint 2 — model-mismatch / inverse-crime stress tests.
    # Each flag is additive and DEFAULTED OFF so canonical numbers stay
    # bit-identical. Paper §4.6 pre-announces these axes.
    # ---------------------------------------------------------------
    parser.add_argument(
        "--drift-distribution",
        choices=["gaussian", "student_t3"],
        default="gaussian",
        help="Drift innovation distribution. 'gaussian' (default) = canonical "
        "torch.randn; 'student_t3' = df=3 t-distribution (heavy-tailed), "
        "rescaled so the stationary variance matches the canonical case.",
    )
    parser.add_argument(
        "--quantize-bits",
        type=int,
        default=0,
        help="If >0, quantize each control update to a 2^bits grid in [-π, π] "
        "(8-bit DAC = 256 levels). Default 0 = no quantization.",
    )
    parser.add_argument(
        "--readout-corr-length",
        type=float,
        default=0.0,
        help="If >0, observation noise is AR(1)-correlated across windows "
        "with τ = readout-corr-length. Default 0 = iid Gaussian readout. "
        "Stationary noise variance matches the canonical iid case.",
    )
    parser.add_argument(
        "--deployment-lut-bias",
        type=float,
        default=0.0,
        help="If non-zero, the deployment digital twin's z_ref is shifted by "
        "(deployment-lut-bias × fab_std) per coordinate, while the calibrator "
        "prior stays at the canonical z_ref. Emulates the case where the "
        "deployed device's factory state differs from what the prior assumes "
        "(prior LUT vs deployment LUT mismatch). 0.0 (default) = no bias.",
    )
    parser.add_argument(
        "--ekf-baseline",
        action="store_true",
        help="Replace VI fit_window with a single-step closed-form EKF "
        "update at each calibrated window. Tests whether the FAB prior "
        "is necessary on top of state-space inference (reviewer concern #6).",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    if args.seed_start is not None:
        cfg["seeds"]["start"] = int(args.seed_start)
    if args.seed_end is not None:
        cfg["seeds"]["end"] = int(args.seed_end)
    if args.n_windows is not None:
        cfg["drift"]["n_windows"] = int(args.n_windows)

    out_dir = Path(cfg["output_dir"])
    # Diagnostic B runs write under a sibling subdir so they never clobber
    # the production seed_NNN.json and run_provenance.json.
    if args.bypass_posterior:
        out_dir = out_dir / "bypass_posterior"
    if args.vi_warm_start != "none":
        out_dir = out_dir / f"warmstart_{args.vi_warm_start}"
    if args.posterior_std_floor != "none":
        out_dir = out_dir / f"stdfloor_{args.posterior_std_floor}"
    if args.disable_safety_floor:
        out_dir = out_dir / "no_safety_floor"
    elif args.safety_floor_margin != 0.0:
        out_dir = out_dir / f"safety_margin_{args.safety_floor_margin:.3f}"
    if args.gain_grid is not None:
        tag = "_".join(args.gain_grid.replace(".", "p").split(","))
        out_dir = out_dir / f"gaingrid_{tag}"
    if args.iekf_iterations > 1:
        out_dir = out_dir / f"iekf_{int(args.iekf_iterations)}"
    if args.mhe_K > 1:
        out_dir = out_dir / f"mhe{int(args.mhe_K)}"
    if args.rollback_sigma > 0.0:
        out_dir = out_dir / f"rb{float(args.rollback_sigma):.1f}L{int(args.rollback_length)}"
    if args.vi_family != "meanfield":
        out_dir = out_dir / f"vifamily_{args.vi_family}"
    if args.adaptive_probes:
        out_dir = out_dir / (
            f"adapt_probes_P{int(args.probe_pool_size)}_sel-{args.probe_selector}"
        )
    if args.freeze_task_basis:
        out_dir = out_dir / "frozen_task_basis"
    if args.output_suffix is not None:
        out_dir = out_dir / str(args.output_suffix)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load pretrained classifier. Its ideal_params define z_ref for the run.
    ckpt_path = Path(cfg["pretrain_output"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"classifier checkpoint missing: {ckpt_path}. Run pretrain first.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    n_modes = int(cfg["mesh"]["n_modes"])
    if ckpt["mesh_n_modes"] != n_modes:
        raise ValueError(
            f"checkpoint mesh size {ckpt['mesh_n_modes']} != config {n_modes} — retrain first"
        )
    task_cfg = cfg["task"]
    # Dispatch on ckpt-recorded architecture. Legacy ClementsMNISTClassifier
    # (digital-dominated, 1.81% photonic) has been removed — only photonic-
    # majority architectures (Clements or Reck) are supported.
    arch = ckpt.get("architecture")
    if arch is None:
        raise ValueError(
            "checkpoint omits 'architecture' field — legacy ClementsMNISTClassifier "
            "has been removed; re-pretrain with pretrain_hybrid.py / pretrain_pure.py / pretrain_reck.py"
        )
    topo = _TOPOLOGY_REGISTRY.get(arch)
    if topo is None:
        raise ValueError(
            f"unknown architecture in checkpoint: {arch!r}; "
            f"known: {sorted(_TOPOLOGY_REGISTRY)}"
        )
    mesh = topo["mesh_builder"](n_modes)
    unitary_fn = topo["unitary_fn"]
    calibrator_cls = topo["calibrator_cls"]
    classifier_cls = topo["classifier_cls"]
    n_classes = int(task_cfg.get("n_classes", 10))
    model = classifier_cls(mesh, n_classes=n_classes)
    print(f"architecture={arch}")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    z_ref = model.ideal_params.detach().clone()
    acc_ckpt = float(ckpt.get("accuracy_ideal", float("nan")))
    print(f"loaded classifier: ideal acc={acc_ckpt:.3f} (from ckpt); z_ref[0:3]={z_ref[:3].tolist()}")

    # MNIST test + val split. The test subset is identical to what
    # pretrain.py evaluated against (shared shuffle seed), giving the
    # cleanest oracle baseline. The val subset is disjoint and drives the
    # gain-search controller (never seen by classifier training).
    pretrain_seed = int(ckpt["pretrain_seed"])
    dataset_kind = str(task_cfg.get("dataset", "mnist"))
    test_data, val_data = load_mnist_test_val_split(
        task_cfg["dataset_root"],
        test_n=int(task_cfg["test_n"]),
        val_n=int(task_cfg.get("val_n", 200)),
        seed=pretrain_seed,
        dataset_kind=dataset_kind,
    )
    print(f"dataset={dataset_kind}  test_n={len(test_data)}  val_n={len(val_data)}")

    # Fabrication std + drift + control setup.
    fab_std, fab_provenance = build_fab_std(mesh, cfg["prior"])
    with open(out_dir / "fab_std_provenance.json", "w", encoding="utf-8") as f:
        json.dump(fab_provenance, f, indent=2)
    drift_cfg = cfg["drift"]
    drift_mode = drift_cfg.get("mode", "ar1")
    if drift_mode == "brownian":
        # In brownian mode `drift_std_vec` holds the per-window STEP std
        # (process noise). The Kalman predict below also uses these values
        # as process noise, which is the correct semantics for random walk.
        drift_std_vec = torch.empty(mesh.n_params, dtype=torch.float32)
        drift_std_vec[: mesh.n_mzi] = float(drift_cfg["theta_step_std_rad"])
        drift_std_vec[mesh.n_mzi :] = float(drift_cfg["phi_step_std_rad"])
        rho = 1.0  # random walk — no mean reversion
    elif drift_mode == "ar1":
        # Legacy stationary-AR(1) path (kept for backwards-compat).
        drift_std_vec = build_block_std(mesh, drift_cfg)
        rho = math.exp(-1.0 / max(drift_cfg["correlation_length"], 1e-9))
    else:
        raise ValueError(f"unknown drift mode: {drift_mode!r}")
    control_std_vec = build_block_std(mesh, cfg["control"])
    print(
        f"drift_mode={drift_mode}  "
        f"fab θ={float(fab_std[0]):.4f} φ={float(fab_std[-1]):.4f}  "
        f"drift θ={float(drift_std_vec[0]):.4f} φ={float(drift_std_vec[-1]):.4f}  "
        f"ctrl θ={float(control_std_vec[0]):.4f} φ={float(control_std_vec[-1]):.4f}  "
        f"ρ={rho:.3f}"
    )
    controller = args.controller or task_cfg.get("controller", "shrinkage")
    if controller not in ("shrinkage", "gain_search", "basis_aware"):
        raise ValueError(f"unknown controller: {controller!r}")
    if args.controller == "basis_aware":
        out_dir = out_dir / (
            f"basis_aware_nv{args.basis_aware_n_val}_tau{args.basis_aware_tau:.2f}"
            f"_ortho{args.basis_aware_ortho}"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
    if args.gain_grid is not None:
        gain_grid = tuple(float(g.strip()) for g in args.gain_grid.split(","))
    else:
        gain_grid = tuple(
            float(g) for g in task_cfg.get("gain_grid", (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5))
        )
    # Cal-cadence K-scan: calibrate only at windows w where w % K == 0.
    # K=1 → per-window cal (legacy behaviour). Multi-K triggers suffixed
    # output files (seed_NNN_K{K:03d}.json) so a single run sweeps the
    # scheduling axis on a shared drift trajectory (apples-to-apples).
    cal_cadence_list = [int(k) for k in task_cfg.get("cal_cadence_list", [1])]
    if not cal_cadence_list or any(k < 1 for k in cal_cadence_list):
        raise ValueError(f"cal_cadence_list must be positive ints: {cal_cadence_list!r}")
    kscan_mode = len(cal_cadence_list) > 1
    mhe_K = int(args.mhe_K)
    if mhe_K < 1:
        raise ValueError(f"--mhe-K must be >= 1, got {mhe_K}")
    if mhe_K > 1 and cal_cadence_list != [1]:
        raise ValueError(
            "--mhe-K > 1 requires a single cal_cadence_list=[1]; "
            f"got {cal_cadence_list}"
        )
    rollback_sigma = float(args.rollback_sigma)
    rollback_length = int(args.rollback_length)
    if rollback_sigma < 0.0:
        raise ValueError(f"--rollback-sigma must be >= 0, got {rollback_sigma}")
    if rollback_length < 1:
        raise ValueError(
            f"--rollback-length must be >= 1, got {rollback_length}"
        )
    print(f"controller={controller}  cal_cadence_list={cal_cadence_list}")
    print(
        f"mhe_K={mhe_K}  rollback_sigma={rollback_sigma:.2f}  "
        f"rollback_length={rollback_length}"
    )
    print(
        f"vi_warm_start={args.vi_warm_start}  "
        f"elbo_trace_tail={args.elbo_trace_tail}"
    )

    # Provenance.
    prov = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(args.config.parent),
        "config_path": str(args.config),
        "config_sha256": _config_sha256(args.config),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_config_sha256": ckpt.get("config_sha256"),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "resolved_config": cfg,
        "bypass_posterior": bool(args.bypass_posterior),
        "vi_warm_start": str(args.vi_warm_start),
        "elbo_trace_tail": int(args.elbo_trace_tail),
        "posterior_std_floor": str(args.posterior_std_floor),
        "controller_cli": args.controller,
        "basis_aware_n_val": int(args.basis_aware_n_val),
        "basis_aware_tau": float(args.basis_aware_tau),
        "basis_aware_ortho": str(args.basis_aware_ortho),
        "disable_safety_floor": bool(args.disable_safety_floor),
        "safety_floor_margin": float(args.safety_floor_margin),
        "gain_grid_cli": args.gain_grid,
        "iekf_iterations": int(args.iekf_iterations),
        "iekf_tol": float(args.iekf_tol),
        "mhe_K": int(args.mhe_K),
        "rollback_sigma": float(args.rollback_sigma),
        "rollback_length": int(args.rollback_length),
        "vi_family": str(args.vi_family),
        "adaptive_probes": bool(args.adaptive_probes),
        "probe_pool_size": int(args.probe_pool_size),
        "probe_selector": str(args.probe_selector),
        "probe_pool_seed": int(args.probe_pool_seed),
        "adaptive_probes_n_val": int(args.adaptive_probes_n_val),
        "adaptive_probes_tau": float(args.adaptive_probes_tau),
    }
    with open(out_dir / "run_provenance.json", "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)

    prior_mode = PriorMode(cfg["prior"]["mode"])
    transition = TransitionMode(cfg["prior"]["transition"])
    probe_bank = str(cfg.get("probes", {}).get("bank", "identity"))
    input_field = build_input_field(n_modes, probe_bank)
    print(f"probe_bank={probe_bank}  n_probes={input_field.shape[1]}")
    # Adaptive probe pool: built once (independent of per-seed RNG) and
    # re-scored each window against P_T(z_hat_proxy). n_select inherits
    # the static bank width so adaptive vs static use identical per-
    # window measurement budget — only *which* probes we pick changes.
    if args.adaptive_probes:
        from src.probes import build_probe_pool, select_probes
        probe_pool = build_probe_pool(
            n_modes,
            int(args.probe_pool_size),
            seed=int(args.probe_pool_seed),
        )
        probe_n_select = int(input_field.shape[1])
        print(
            f"adaptive probes ON: pool_size={probe_pool.shape[1]}  "
            f"n_select={probe_n_select}  selector={args.probe_selector}  "
            f"pool_seed={int(args.probe_pool_seed)}"
        )
    else:
        probe_pool = None
        probe_n_select = None
    sigma_read = float(cfg["noise"]["intensity_sigma"])
    shot_coeff = float(cfg["noise"]["shot_coeff"])
    vi_cfg = cfg["vi"]

    n_windows = int(cfg["drift"]["n_windows"])
    rng_cfg = cfg.get("rng", {})
    obs_prime = int(rng_cfg.get("obs_prime", 1000))
    control_prime = int(rng_cfg.get("control_prime", 7919))
    vi_prime_offset = int(rng_cfg.get("vi_prime_offset", 10_000_000))
    vi_prime_seed_mult = int(rng_cfg.get("vi_prime_seed", 10_000))

    # Ideal-state operator — precomputed once; used for per-window unitary
    # fidelity / op-distance diagnostics. These are the device-level metrics
    # complementary to the task-level accuracy trio.
    U_ref = unitary_fn(mesh, z_ref)

    for seed in range(cfg["seeds"]["start"], cfg["seeds"]["end"] + 1):
        # Drift + control-noise trajectories are SHARED across K values so
        # that every K sees the same underlying hardware evolution; only the
        # calibration cadence differs. This gives apples-to-apples K-scan.
        gen = torch.Generator().manual_seed(seed)
        if drift_mode == "brownian":
            drift_traj = sample_brownian_drift(
                drift_std_vec, n_windows, gen,
                distribution=args.drift_distribution,
            )
        else:
            drift_traj = sample_drift_trajectory(
                drift_std_vec, n_windows, drift_cfg["correlation_length"], gen
            )
        control_gen = torch.Generator().manual_seed(seed * control_prime)
        control_traj = sample_control_trajectory(control_std_vec, n_windows, control_gen)

        # Sprint 2 — deployment LUT bias: systematic per-coord shift in the
        # deployed device's effective z_ref, in units of fab_std. The calibrator
        # prior remains centered at the canonical z_ref, so this models the
        # case where the deployed device's factory state is not where the
        # prior assumes (prior LUT vs deployment LUT mismatch). Default 0.
        if args.deployment_lut_bias != 0.0:
            deploy_bias_gen = torch.Generator().manual_seed(seed * 6151 + 91)
            deploy_bias_sign = torch.sign(torch.randn(z_ref.shape, generator=deploy_bias_gen))
            deploy_bias = args.deployment_lut_bias * fab_std * deploy_bias_sign
        else:
            deploy_bias = torch.zeros_like(z_ref)

        for K in cal_cadence_list:
            # Per-K state: calibrator relay + closed-loop control accumulator.
            # Each K runs an independent trajectory against the SHARED drift +
            # control-noise series, so only the calibration cadence differs.
            relay_mean = z_ref.clone()
            relay_std = fab_std.clone()
            control_cumulative = torch.zeros_like(z_ref)
            records: list[dict[str, Any]] = []
            # MHE buffers — only used when mhe_K > 1.
            mhe_obs_buffer: list[JointObservation] = []  # past I_obs
            mhe_u_buffer: list[torch.Tensor] = []  # committed u's between buffered windows
            mhe_prior_buffer: list = []  # PriorSpec at each buffered window's cal
            # Rollback tracking — kept even when rollback is off (cheap).
            u_history: list[torch.Tensor] = []  # committed u per window (0 if skipped/floored)
            val_acc_history: list[float] = []  # val_acc at z_true_w AFTER any rollback/commit
            val_acc_best = float("-inf")
            n_val = len(val_data)
            # Frozen-task-basis cache (populated at w=0 when --freeze-task-basis
            # is set; reused for every subsequent window's probe selection).
            P_T_probe_frozen: torch.Tensor | None = None
            PT_probe_info_frozen: dict[str, Any] | None = None

            # Sprint 2 — AR(1) readout-noise state (lazy-init at first window).
            obs_noise_state: torch.Tensor | None = None
            if args.readout_corr_length > 0:
                obs_rho = math.exp(-1.0 / args.readout_corr_length)
                obs_innov_scale = math.sqrt(max(1.0 - obs_rho * obs_rho, 1e-12))
            else:
                obs_rho = 0.0
                obs_innov_scale = 1.0

            out_path = (
                out_dir / f"seed_{seed:03d}_K{K:03d}.json"
                if kscan_mode
                else out_dir / f"seed_{seed:03d}.json"
            )

            for w in range(n_windows):
                cal_this_window = (w % K == 0)
                # Two parallel-world states (common drift + ctrl noise):
                #   z_uncal — counterfactual hardware WITHOUT the controller.
                #   z_true  — ACTUAL deployed hardware: z_uncal plus all
                #             previously committed control_increments (per-K).
                z_uncal = z_ref + deploy_bias + drift_traj[w] + control_traj[w]
                z_true = z_uncal + control_cumulative
                U_uncal = unitary_fn(mesh, z_uncal)
                U_true = unitary_fn(mesh, z_true)

                if cal_this_window:
                    # Adaptive probes: swap `input_field` for this window by
                    # picking n_select from the pool to align with
                    # P_T(z_hat_proxy). z_hat_proxy is the best accessible
                    # estimate of z_true — which in real hardware we cannot
                    # see directly. Convention:
                    #   * w == 0      → proxy = z_ref  (no posterior yet).
                    #   * w >  0      → proxy = relay_mean (≈ μ_{w-1} +
                    #                   accumulated control; = μ_{w-1}
                    #                   pre-Kalman inflation).
                    # The selector's `info` dict is captured per window and
                    # surfaced in the seed JSON for post-hoc inspection.
                    adaptive_probe_info: dict[str, Any] = {}
                    if args.adaptive_probes:
                        z_hat_proxy = z_ref.detach().clone() if w == 0 else relay_mean.detach().clone()
                        if args.freeze_task_basis and P_T_probe_frozen is not None:
                            # Reuse w=0's task basis for all subsequent windows.
                            # Probe selection still adapts via current z_hat_proxy
                            # (Jacobian is recomputed there), only the subspace
                            # we project into is frozen.
                            P_T_probe = P_T_probe_frozen
                            PT_probe_info = dict(PT_probe_info_frozen or {})
                        else:
                            P_T_probe, PT_probe_info = _compute_task_basis(
                                model,
                                val_data,
                                z_hat_proxy,
                                n_samples=int(args.adaptive_probes_n_val),
                                tau=float(args.adaptive_probes_tau),
                            )
                            if args.freeze_task_basis:
                                # First (w=0) computation — cache for reuse.
                                P_T_probe_frozen = P_T_probe.clone()
                                PT_probe_info_frozen = dict(PT_probe_info)
                        sel_fields, sel_idx, sel_info = select_probes(
                            probe_pool,
                            z_hat_proxy,
                            mesh,
                            P_T_probe,
                            n_select=int(probe_n_select),
                            method=str(args.probe_selector),
                            unitary_fn=unitary_fn,
                        )
                        input_field_window = sel_fields.to(torch.complex64)
                        adaptive_probe_info = {
                            "k_task_proxy": int(PT_probe_info["k_task"]),
                            "alpha_cross_selected": float(
                                sel_info["alpha_cross_selected"]
                            ),
                            "alpha_cross_pool": float(sel_info["alpha_cross_pool"]),
                            "score_mean_selected": float(
                                sel_info["score_mean_selected"]
                            ),
                            "score_mean_pool": float(sel_info["score_mean_pool"]),
                            "selected_indices": sel_idx.tolist(),
                            "method": str(sel_info["method"]),
                            "n_pool": int(sel_info["n_pool"]),
                            "n_select": int(sel_info["n_select"]),
                        }
                        print(
                            f"  [adapt-probes] w={w:2d} proxy={'z_ref' if w == 0 else 'μ_{w-1}'} "
                            f"k_task={PT_probe_info['k_task']:2d} "
                            f"α_sel={sel_info['alpha_cross_selected']:.3f} "
                            f"α_pool={sel_info['alpha_cross_pool']:.3f} "
                            f"score_sel={sel_info['score_mean_selected']:.3f} "
                            f"score_pool={sel_info['score_mean_pool']:.3f}",
                            flush=True,
                        )
                    else:
                        input_field_window = input_field

                    # Generate the probe observation (identity basis → full |U|²).
                    I_clean = intensity_from_unitary(U_true, input_field_window)
                    shot_var = shot_coeff * I_clean.clamp_min(0.0)
                    sigma_obs = torch.sqrt(sigma_read * sigma_read + shot_var)
                    obs_gen = torch.Generator().manual_seed(seed * obs_prime + w)
                    fresh_eps = torch.randn(I_clean.shape, generator=obs_gen)
                    if args.readout_corr_length > 0:
                        # Sprint 2 AR(1) readout: lazy-init state buffer, then
                        # advance ε_w = ρ·ε_{w-1} + σ_innov·fresh. Stationary
                        # variance = 1; sigma_obs scales it just like iid case.
                        if obs_noise_state is None or obs_noise_state.shape != fresh_eps.shape:
                            obs_noise_state = torch.zeros_like(fresh_eps)
                        obs_noise_state = obs_rho * obs_noise_state + obs_innov_scale * fresh_eps
                        eps_w = obs_noise_state
                    else:
                        eps_w = fresh_eps
                    I_obs = I_clean + sigma_obs * eps_w

                    # Prior-propagation logic matches clements_pilot.run exactly.
                    if transition is TransitionMode.FROZEN or w == 0:
                        effective_prior_mean = z_ref
                        effective_prior_std = fab_std
                    elif transition is TransitionMode.POSTERIOR_RELAY:
                        effective_prior_mean = relay_mean
                        effective_prior_std = fab_std
                    elif transition is TransitionMode.PHYSICS_RELAY:
                        if drift_mode == "brownian":
                            effective_prior_mean = relay_mean
                            effective_prior_std = torch.sqrt(
                                relay_std * relay_std
                                + drift_std_vec * drift_std_vec
                                + control_std_vec * control_std_vec
                            )
                        else:
                            effective_prior_mean, effective_prior_std = kalman_ar1_predict(
                                relay_mean=relay_mean,
                                relay_std=relay_std,
                                z_ref=z_ref,
                                drift_std=drift_std_vec,
                                control_std=control_std_vec,
                                rho=rho,
                            )
                    else:
                        raise ValueError(f"Unknown TransitionMode: {transition}")

                    cal = calibrator_cls(
                        mesh=mesh,
                        input_field=input_field_window,
                        noise=NoiseModel(
                            intensity_sigma=torch.tensor(sigma_read, dtype=torch.float32),
                            shot_coeff=torch.tensor(shot_coeff, dtype=torch.float32),
                        ),
                        prior_mean_fab=effective_prior_mean.clone(),
                        prior_std_fab=effective_prior_std,
                    )
                    prior = cal.physics_prior(prior_mode)
                    tol = ELBOTolerance(
                        rel_tol=vi_cfg["rel_tol"],
                        patience_steps=vi_cfg["patience_steps"],
                        min_steps=vi_cfg["min_steps"],
                        max_steps=vi_cfg["max_steps"],
                        smoothing=vi_cfg["smoothing"],
                    )
                    vi_seed = vi_prime_offset + seed * vi_prime_seed_mult + w
                    vi_gen = torch.Generator().manual_seed(vi_seed)
                    # Warm-start policy: override the default 0.1 fixed VI
                    # init. `step` uses drift-step width (Kalman-predict
                    # init assuming last posterior mean was exact); `prior`
                    # uses the current effective prior std (= fab at w0,
                    # Kalman-inflated relay at w>0). `none` → no override.
                    if args.vi_warm_start == "step":
                        # Fall back to fab prior at w0 since no μ_{w-1} exists.
                        init_std_override = (
                            effective_prior_std.clone() if w == 0
                            else drift_std_vec.clone()
                        )
                    elif args.vi_warm_start == "prior":
                        init_std_override = effective_prior_std.clone()
                    else:
                        init_std_override = None
                    if args.ekf_baseline:
                        ekf_mean, ekf_std = _ekf_window_update(
                            mesh, input_field_window,
                            effective_prior_mean, effective_prior_std,
                            I_obs,
                            sigma_obs,
                            clements_unitary,
                        )
                        from types import SimpleNamespace
                        post = SimpleNamespace(
                            mean=ekf_mean, std=ekf_std,
                            convergence=SimpleNamespace(
                                converged=True, steps_taken=1, final_elbo=0.0,
                            ),
                        )
                    else:
                        post = cal.fit_window(
                        JointObservation(intensity_mean=I_obs),
                        prior,
                        tol,
                        lr=vi_cfg["lr"],
                        n_mc=vi_cfg["n_mc"],
                        vi_generator=vi_gen,
                        init_std_override=init_std_override,
                        n_iekf=int(args.iekf_iterations),
                        iekf_tol=float(args.iekf_tol),
                        vi_family=str(args.vi_family),
                    )
                    z_hat = post.mean.detach()
                    mhe_info: dict[str, Any] = {"K_used": 1}
                    # MHE: if buffer has K-1 past observations plus the
                    # current one, joint-MAP over the last K windows.
                    if mhe_K > 1 and len(mhe_obs_buffer) >= mhe_K - 1:
                        # Use last K-1 buffered (oldest→newest) plus current.
                        obs_window = list(mhe_obs_buffer[-(mhe_K - 1):]) + [
                            JointObservation(intensity_mean=I_obs)
                        ]
                        u_window = list(mhe_u_buffer[-(mhe_K - 1):])
                        prior_start = mhe_prior_buffer[-(mhe_K - 1)]
                        mhe_tol = ELBOTolerance(
                            rel_tol=vi_cfg["rel_tol"],
                            patience_steps=vi_cfg["patience_steps"],
                            min_steps=vi_cfg["min_steps"],
                            max_steps=vi_cfg["max_steps"],
                            smoothing=vi_cfg["smoothing"],
                        )
                        # Warm-start MHE from the current VI posterior for z_w
                        # and Kalman-propagated z_{k} = z_{k-1}+u_{k-1} for k<K-1.
                        # Initialise oldest block at prior_start.mean.
                        init_block_means = [prior_start.mean.detach().clone()]
                        for uk in u_window:
                            init_block_means.append(
                                init_block_means[-1] + uk.detach()
                            )
                        # Overwrite last block with the current single-window μ.
                        init_block_means[-1] = z_hat.detach().clone()
                        z_w_mhe, mhe_info = cal.fit_mhe(
                            obs_list=obs_window,
                            u_list=u_window,
                            prior_start=prior_start,
                            drift_std=drift_std_vec,
                            control_std=control_std_vec,
                            tolerance=mhe_tol,
                            lr=vi_cfg["lr"],
                            init_means=init_block_means,
                        )
                        mhe_info["K_used"] = int(mhe_K)
                        mhe_info.pop("z_blocks", None)
                        # Swap the VI mean for the MHE-refined mean; keep VI
                        # std as per-coord posterior uncertainty proxy (MAP
                        # only does not produce one).
                        z_hat = z_w_mhe.detach()
                    residual = z_hat - z_true
                    rms_residual = float(torch.sqrt(torch.mean(residual.pow(2))).item())

                    # Apply posterior-std floor (if requested) BEFORE the
                    # controller reads it and BEFORE it's used to relay
                    # into next window's prior. The floor replaces post.std
                    # only where post.std has collapsed below the drift-
                    # step scale — keeping the VI output intact when it
                    # already respects that physical bound.
                    post_std_raw = post.std.detach()
                    if args.posterior_std_floor == "step":
                        post_std_effective = torch.maximum(post_std_raw, drift_std_vec)
                    else:
                        post_std_effective = post_std_raw

                    if args.bypass_posterior:
                        z_hat_ctrl = z_true.detach().clone()
                        post_std_ctrl = torch.full_like(post_std_effective, 1e-6)
                    else:
                        z_hat_ctrl = z_hat
                        post_std_ctrl = post_std_effective

                    # Anti-windup Rollback — BEFORE the FLOOR check on the
                    # new candidate. Compare val_acc(z_true_w) (which already
                    # includes previous commits) to running best; if it's
                    # dropped by more than α·σ_val binomial noise, revert
                    # the L most recent commits. α=0 ⇒ disabled.
                    rollback_triggered = False
                    rollback_n_undone = 0
                    if rollback_sigma > 0.0 and val_acc_best > float("-inf"):
                        # Binomial std at p=val_acc_best, n=n_val.
                        p_best = float(max(min(val_acc_best, 1.0 - 1e-9), 1e-9))
                        sigma_val = math.sqrt(p_best * (1.0 - p_best) / max(n_val, 1))
                        val_acc_at_state_precheck = float(
                            evaluate_accuracy(model, val_data, z_true)
                        )
                        threshold = val_acc_best - rollback_sigma * sigma_val
                        if val_acc_at_state_precheck < threshold:
                            L_eff = min(rollback_length, len(u_history))
                            if L_eff > 0:
                                revert = torch.zeros_like(control_cumulative)
                                for uk in u_history[-L_eff:]:
                                    revert = revert + uk
                                control_cumulative = control_cumulative - revert
                                # Zero out reverted commits in history so
                                # future rollbacks don't double-revert.
                                for j in range(L_eff):
                                    u_history[-(j + 1)] = torch.zeros_like(revert)
                                # Clear MHE buffer: past u's no longer
                                # match actual hardware transitions.
                                mhe_obs_buffer.clear()
                                mhe_u_buffer.clear()
                                mhe_prior_buffer.clear()
                                rollback_triggered = True
                                rollback_n_undone = int(L_eff)
                                # Re-compute state after reverting commits.
                                z_true = z_uncal + control_cumulative
                                U_true = unitary_fn(mesh, z_true)

                    controller_info: dict[str, Any] = {}
                    if controller == "shrinkage":
                        z_cal_candidate, shrink_w = shrinkage_correction(
                            z_true=z_true,
                            z_ref=z_ref,
                            z_hat=z_hat_ctrl,
                            post_std=post_std_ctrl,
                            effective_prior_std=effective_prior_std,
                        )
                        controller_info = {
                            "w_mean": float(shrink_w.mean().item()),
                            "w_theta_mean": float(shrink_w[: mesh.n_mzi].mean().item()),
                            "w_phi_mean": float(shrink_w[mesh.n_mzi :].mean().item()),
                        }
                    elif controller == "basis_aware":
                        # Re-linearise P_T at the current hardware state
                        # z_true (the observation point for this window).
                        # α_cross(P_T(z_true(w)), P_T(z_ref)) drops to 0.37
                        # by w=9 under brownian drift — a stale P_T(z_ref)
                        # would misdirect the correction. We pay ~n_val
                        # grad evaluations per window for the fresh basis.
                        P_T, PT_info = _compute_task_basis(
                            model,
                            val_data,
                            z_true,
                            n_samples=args.basis_aware_n_val,
                            tau=args.basis_aware_tau,
                        )
                        z_cal_candidate, ba_info = basis_aware_shrinkage_correction(
                            z_true=z_true,
                            z_ref=z_ref,
                            z_hat=z_hat_ctrl,
                            post_std=post_std_ctrl,
                            effective_prior_std=effective_prior_std,
                            P_T=P_T,
                            ortho_mode=args.basis_aware_ortho,
                        )
                        controller_info = {
                            "k_task": int(PT_info["k_task"]),
                            "frac_energy_in_T": float(ba_info["frac_energy_in_T"]),
                            "eig_top_PT": list(PT_info["eig_top"]),
                            "u_r_norm": float(ba_info["u_r"].norm().item()),
                            "u_T_norm": float(ba_info["u_T"].norm().item()),
                            "u_ortho_norm": float(ba_info["u_ortho"].norm().item()),
                            "ortho_mode": str(args.basis_aware_ortho),
                        }
                    else:  # gain_search
                        g_star, g_trace = gain_search(
                            model, val_data, z_true, z_ref, z_hat_ctrl, grid=gain_grid
                        )
                        z_cal_candidate = z_true + g_star * (z_ref - z_hat_ctrl)
                        controller_info = {"gain_star": g_star, "gain_trace": g_trace}

                    control_increment_candidate = z_cal_candidate - z_true

                    # Safety floor: compare "stay put at z_true" vs commit.
                    val_acc_at_state = evaluate_accuracy(model, val_data, z_true)
                    val_acc_at_candidate = evaluate_accuracy(
                        model, val_data, z_cal_candidate
                    )
                    if args.disable_safety_floor:
                        safety_floor_used = False
                    else:
                        safety_floor_used = val_acc_at_candidate < (
                            val_acc_at_state + float(args.safety_floor_margin)
                        )
                    if safety_floor_used:
                        z_cal = z_true
                        control_increment = torch.zeros_like(control_increment_candidate)
                    else:
                        z_cal = z_cal_candidate
                        control_increment = control_increment_candidate

                    # Sprint 2 — 8-bit DAC quantization on the committed control
                    # increment. Symmetric grid with 0 as exact level (avoids
                    # off-center rounding bias). Default 0 = off.
                    if args.quantize_bits > 0:
                        q_step = 2.0 * math.pi / (2 ** args.quantize_bits)
                        control_increment = (
                            torch.round(control_increment / q_step) * q_step
                        ).clamp(-math.pi, math.pi)
                        z_cal = z_true + control_increment  # reflect quantized control

                    # Close the loop: accumulate applied control + advance relay.
                    control_cumulative = control_cumulative + control_increment
                    if transition in (
                        TransitionMode.POSTERIOR_RELAY,
                        TransitionMode.PHYSICS_RELAY,
                    ):
                        relay_mean = z_hat + control_increment
                    if transition is TransitionMode.PHYSICS_RELAY:
                        # Relay the floored std so the collapse feedback
                        # loop is also broken at the Kalman-predict step
                        # of the next window. If floor=none, this is
                        # exactly post.std.detach() as before.
                        relay_std = post_std_effective

                    # MHE buffer update: store current window's observation,
                    # prior at this window, and the committed u (which will
                    # bridge this window to the next). Only consulted when
                    # mhe_K>1.
                    if mhe_K > 1:
                        mhe_obs_buffer.append(JointObservation(intensity_mean=I_obs))
                        mhe_prior_buffer.append(prior)
                        mhe_u_buffer.append(control_increment.detach().clone())
                        # Trim to last mhe_K entries — we only need the
                        # horizon for future joint fits.
                        if len(mhe_obs_buffer) > mhe_K:
                            mhe_obs_buffer.pop(0)
                            mhe_prior_buffer.pop(0)
                            mhe_u_buffer.pop(0)

                    # Rollback bookkeeping: record committed u for this
                    # window and the post-commit val_acc at z_cal. These
                    # drive the next window's rollback trigger. Only
                    # tracked when rollback is enabled, to keep the
                    # --rollback-sigma=0 (default) path bit-identical to
                    # the pre-rollback baseline (no extra val_data eval).
                    if rollback_sigma > 0.0:
                        u_history.append(control_increment.detach().clone())
                        val_acc_after_commit = float(
                            evaluate_accuracy(model, val_data, z_cal)
                        )
                        val_acc_history.append(val_acc_after_commit)
                        if val_acc_after_commit > val_acc_best:
                            val_acc_best = val_acc_after_commit

                    posterior_mean_list = z_hat.tolist()
                    posterior_std_list = post_std_effective.tolist()
                    posterior_std_raw_list = post_std_raw.tolist()
                    converged_flag: Any = bool(post.convergence.converged)
                    steps_taken: Any = int(post.convergence.steps_taken)
                    final_elbo_val: Any = float(post.convergence.final_elbo)
                    # Tail of the ELBO trace — reveals whether VI really
                    # plateaued or was cut off at max_steps. Stored per
                    # window only when --elbo-trace-tail > 0.
                    elbo_tail: list[float] | None = None
                    if args.elbo_trace_tail > 0 and post.convergence.elbo_trace:
                        elbo_tail = [
                            float(v)
                            for v in post.convergence.elbo_trace[-args.elbo_trace_tail :]
                        ]
                    # Record the init σ_q actually used (helps disambiguate
                    # warm-start effect from default behaviour).
                    if init_std_override is not None:
                        init_std_theta_rms = float(
                            torch.sqrt(
                                torch.mean(init_std_override[: mesh.n_mzi].pow(2))
                            ).item()
                        )
                        init_std_phi_rms = float(
                            torch.sqrt(
                                torch.mean(init_std_override[mesh.n_mzi :].pow(2))
                            ).item()
                        )
                    else:
                        init_std_theta_rms = 0.1
                        init_std_phi_rms = 0.1
                    control_increment_rms = float(
                        torch.sqrt(torch.mean(control_increment.pow(2))).item()
                    )
                else:
                    # Skip cal: freeze control_cumulative and relay state.
                    # z_cal ≡ z_true (no new correction committed).
                    z_cal = z_true.clone()
                    control_increment = torch.zeros_like(z_ref)
                    safety_floor_used = False
                    rollback_triggered = False
                    rollback_n_undone = 0
                    mhe_info = {"K_used": 1}
                    controller_info = {}
                    adaptive_probe_info = {}
                    rms_residual = float("nan")
                    posterior_mean_list = None
                    posterior_std_list = None
                    posterior_std_raw_list = None
                    converged_flag = None
                    steps_taken = None
                    final_elbo_val = None
                    elbo_tail = None
                    init_std_theta_rms = 0.0
                    init_std_phi_rms = 0.0
                    control_increment_rms = 0.0
                    val_acc_at_state = float(
                        evaluate_accuracy(model, val_data, z_true)
                    )
                    val_acc_at_candidate = val_acc_at_state
                    # Keep u_history aligned with the window index even when
                    # cal is skipped (non-cal windows contribute zero u so a
                    # rollback length L counts windows, not commits). Only
                    # tracked when rollback is enabled.
                    if rollback_sigma > 0.0:
                        u_history.append(torch.zeros_like(z_ref))
                        val_acc_history.append(val_acc_at_state)
                        if val_acc_at_state > val_acc_best:
                            val_acc_best = val_acc_at_state

                # Device-level metrics (always computed, per-window).
                U_cal = unitary_fn(mesh, z_cal)
                fid_cal = _unitary_fidelity(U_cal, U_ref)
                fid_uncal = _unitary_fidelity(U_uncal, U_ref)
                op_dist_cal = _op_distance(U_cal, U_ref)
                op_dist_uncal = _op_distance(U_uncal, U_ref)

                # Task accuracies.
                acc_oracle = evaluate_accuracy(model, test_data, z_ref)
                acc_uncal = evaluate_accuracy(model, test_data, z_uncal)
                acc_cal = evaluate_accuracy(model, test_data, z_cal)
                val_acc_uncal = evaluate_accuracy(model, val_data, z_uncal)
                val_acc_cal = evaluate_accuracy(model, val_data, z_cal)

                gap = acc_oracle - acc_uncal
                recovery = (
                    float("nan") if gap < 0.02 else (acc_cal - acc_uncal) / gap
                )

                rec: dict[str, Any] = {
                    "seed": seed,
                    "window": w,
                    "cal_cadence_K": K,
                    "cal_applied": bool(cal_this_window),
                    "mode": prior_mode.value,
                    "transition": transition.value,
                    "drift_mode": drift_mode,
                    "controller": controller,
                    "acc_oracle": acc_oracle,
                    "acc_uncal": acc_uncal,
                    "acc_cal": acc_cal,
                    "val_acc_uncal": val_acc_uncal,
                    "val_acc_cal": val_acc_cal,
                    "safety_floor_used": bool(safety_floor_used),
                    **controller_info,
                    "recovery_ratio": recovery,
                    "rms_residual": rms_residual,
                    "fid_cal": fid_cal,
                    "fid_uncal": fid_uncal,
                    "op_dist_cal": op_dist_cal,
                    "op_dist_uncal": op_dist_uncal,
                    "control_increment_rms": control_increment_rms,
                    "control_cumulative_rms": float(
                        torch.sqrt(torch.mean(control_cumulative.pow(2))).item()
                    ),
                    "converged": converged_flag,
                    "steps": steps_taken,
                    "final_elbo": final_elbo_val,
                    "elbo_tail": elbo_tail,
                    "vi_init_std_theta_rms": init_std_theta_rms,
                    "vi_init_std_phi_rms": init_std_phi_rms,
                    "val_acc_at_state": val_acc_at_state,
                    "val_acc_at_candidate": val_acc_at_candidate,
                    "z_ref": z_ref.tolist(),
                    "z_uncal": z_uncal.tolist(),
                    "z_true": z_true.tolist(),
                    "z_cal": z_cal.tolist(),
                    "posterior_mean": posterior_mean_list,
                    "posterior_std": posterior_std_list,
                    "posterior_std_raw": posterior_std_raw_list,
                    "control_cumulative": control_cumulative.tolist(),
                }
                # Only emit MHE / rollback diagnostic fields when those
                # features are active, to keep --mhe-K 1 without rollback
                # bit-identical to the original seed_NNN.json.
                if mhe_K > 1:
                    rec["mhe_K_used"] = int(mhe_info.get("K_used", 1))
                    rec["mhe_converged"] = mhe_info.get("converged")
                    rec["mhe_steps"] = mhe_info.get("steps")
                    rec["mhe_final_loss"] = mhe_info.get("final_loss")
                if rollback_sigma > 0.0:
                    rec["rollback_triggered"] = bool(rollback_triggered)
                    rec["rollback_n_undone"] = int(rollback_n_undone)
                    rec["val_acc_best"] = (
                        float(val_acc_best)
                        if val_acc_best > float("-inf") else None
                    )
                # Only emit adaptive-probe fields when --adaptive-probes is on,
                # so baseline runs without the flag stay bit-identical.
                if args.adaptive_probes and adaptive_probe_info:
                    rec["adaptive_probe"] = adaptive_probe_info
                records.append(rec)

                # Incremental save: overwrite JSON after each completed window
                # so SLURM SIGTERM on 2h timeout preserves partial trajectory.
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(records, f, indent=2)

                rec_str = "   nan" if math.isnan(recovery) else f"{recovery:+.3f}"
                if not cal_this_window:
                    ctrl_str = "SKIP"
                elif controller == "shrinkage":
                    ctrl_str = (
                        f"w̄={controller_info['w_mean']:.2f} "
                        f"(θ={controller_info['w_theta_mean']:.2f},"
                        f"φ={controller_info['w_phi_mean']:.2f})"
                    )
                elif controller == "basis_aware":
                    ctrl_str = (
                        f"k={controller_info['k_task']:2d} "
                        f"fE={controller_info['frac_energy_in_T']:.2f} "
                        f"|u_T|={controller_info['u_T_norm']:.2f}"
                    )
                else:
                    ctrl_str = f"g*={controller_info['gain_star']:.2f}"
                floor_str = " FLOOR" if safety_floor_used else ""
                rb_str = (
                    f" RB{rollback_n_undone}"
                    if rollback_sigma > 0.0 and rollback_triggered
                    else ""
                )
                mhe_str = (
                    f" MHE{int(mhe_info.get('K_used', 1))}"
                    if mhe_K > 1 and mhe_info.get("K_used", 1) > 1
                    else ""
                )
                rms_str = (
                    "   nan" if math.isnan(rms_residual) else f"{rms_residual:.4f}"
                )
                print(
                    f"seed={seed} K={K:2d} w={w:2d}  "
                    f"oracle={acc_oracle:.3f} uncal={acc_uncal:.3f} "
                    f"cal={acc_cal:.3f}  "
                    f"{ctrl_str}{floor_str}{rb_str}{mhe_str}  recov={rec_str}  rms={rms_str}  "
                    f"fid_cal={fid_cal:.3f} fid_uncal={fid_uncal:.3f}  "
                    f"|ΣU|={rec['control_cumulative_rms']:.3f}",
                    flush=True,
                )

            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
            print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

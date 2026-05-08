"""Stage 1b v2 Kalman — §11.9 multi-window trajectory-precision ablation.

Pre-registered in PREREGISTRATION.md §11.9 (filed 2026-04-24). Tier-2 secondary
ablation for §2.5. Does NOT modify §11.8 primary acceptance.

Design: W ∈ {1, 2, 5} × ε ∈ {5, 20} × seeds [10835..10839] = 30 runs. For each
seed × ε × W:
  1. Sample AR(1) drift chain z_1, z_2, ..., z_W from z_ref. z_1 is the FIRST
     AR(1) step (drifted), so W=1 reproduces §11.8 single-window semantics.
  2. For w = 1 ... W:
     - Generate observation y_w = f(x_probe,w, z_w) + σ_obs ε
     - Prior: w=1 → FABRICATION_SCALE; w ≥ 2 → kalman_ar1_predict(posterior_{w-1})
     - VI fit → posterior_w
  3. At window W: record d_eff_proxy (P5) + evaluate pred_gain (P2) on
     held-out probes (vs z_W, the final drifted state).

Per-seed npz dump: z_chain, all posterior (μ, σ) per window, final-window
tensors. JSON ladder mirrors §11.8's structure with a W axis added.

Honest disclosure: uses PHYSICS_RELAY (per-window VI + AR(1) Kalman predict),
a lower-variance approximation to the full 11088-dim block-tridiag solve.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

import os
_env_worktree = os.environ.get("CLEAN_METHODOLOGY_ROOT")
if _env_worktree:
    WORKTREE = Path(_env_worktree).expanduser()
else:
    # Walk up from this file to the repo root (contains `src/` and `experiments/`).
    _here = Path(__file__).resolve()
    _candidate = _here.parent.parent.parent  # .../experiments/pin_motion_pilot/x.py → repo root
    WORKTREE = _candidate if (_candidate / "src").is_dir() else Path(
        "/Users/fans/code/.claude/worktrees/clean-methodology"
    )
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from src.calibrator.base import ELBOTolerance  # noqa: E402
from src.priors.modes import PriorMode, PriorSpec, kalman_ar1_predict  # noqa: E402
from src.tasks.generation.pin_motion_calibrator import (  # noqa: E402
    MotionObservation,
    PINMotionCalibrator,
    PoseNoiseModel,
)
from src.tasks.generation.pin_motion_forward import (  # noqa: E402
    build_pin_motion_spec,
    load_yan_motion_model,
    pin_motion_flat_forward,
    pin_motion_pack,
)

from stage1b_single_window import (  # noqa: E402
    load_probe_batch,
    load_motion_aligned_probe_batch,
    _paired_stats,
)
from stage1b_v2_full_metrics import (  # noqa: E402
    run_refinement_and_eval, _output_match_mpjpe,
)
# §11.13 alignment with §2.3 PIN reconstruction (same MZI mesh, regression
# task with task-aware basis). Uses basis_aware_shrinkage_correction in
# task gradient subspace P_T, mirroring src/tasks/pin_reconstruction.py +
# experiments/pin_pilot/smoke_10w_recon.py. Simple per-coord shrinkage
# (PCNN/PIN MNIST kalman config) was empirically catastrophic for both
# PIN MNIST classification and PIN motion — basis-aware is the regression
# winning recipe.
from src.tasks.mnist_classification import (  # noqa: E402
    shrinkage_correction,
    basis_aware_shrinkage_correction,
)
from src.tasks.generation.pin_motion_calibrator import (  # noqa: E402
    compute_pin_motion_task_basis,
)


# ---------------------------------------------------------------------------
# AR(1) multi-window drift chain
# ---------------------------------------------------------------------------


def sample_ar1_chain(
    z_ref: torch.Tensor,
    *,
    W: int,
    n_mzi: int,
    sigma_drift_mzi: float,
    sigma_drift_nl: float,
    rho_mzi: float,
    rho_nl: float,
    eps_scale: float,
    rng: np.random.Generator,
) -> list[torch.Tensor]:
    """Stationary AR(1) around z_ref: z[w+1]-z_ref = ρ·(z[w]-z_ref) + σ·ε.

    Per-block (ρ, σ); eps_scale multiplies the innovation std (matches §11.8
    sample_ar1_one_step). chain[0] is the FIRST AR(1) step from z_ref so
    W=1 reproduces §11.8 single-window semantics (§11.9(c) calls W=1
    "the §11.8 ladder result verbatim").
    """
    innov_std = np.empty(z_ref.numel(), dtype=np.float64)
    innov_std[:n_mzi] = eps_scale * math.sqrt(1.0 - rho_mzi ** 2) * sigma_drift_mzi
    innov_std[n_mzi:] = eps_scale * math.sqrt(1.0 - rho_nl ** 2) * sigma_drift_nl
    rho_vec = np.empty(z_ref.numel(), dtype=np.float64)
    rho_vec[:n_mzi] = rho_mzi
    rho_vec[n_mzi:] = rho_nl

    z_ref_np = z_ref.detach().cpu().numpy().astype(np.float64)
    chain_np: list[np.ndarray] = []
    prev = z_ref_np
    for _ in range(W):
        eps = rng.standard_normal(z_ref.numel())
        innov = innov_std * eps
        nxt = z_ref_np + rho_vec * (prev - z_ref_np) + innov
        chain_np.append(nxt)
        prev = nxt

    return [
        torch.from_numpy(z).to(z_ref.dtype).to(z_ref.device) for z in chain_np
    ]


def build_rho_tensor(
    z_ref: torch.Tensor, n_mzi: int, rho_mzi: float, rho_nl: float
) -> torch.Tensor:
    rho = torch.empty(z_ref.numel(), dtype=z_ref.dtype, device=z_ref.device)
    rho[:n_mzi] = rho_mzi
    rho[n_mzi:] = rho_nl
    return rho


def build_drift_std_tensor(
    z_ref: torch.Tensor,
    n_mzi: int,
    sigma_drift_mzi: float,
    sigma_drift_nl: float,
    eps_scale: float,
) -> torch.Tensor:
    sd = torch.empty(z_ref.numel(), dtype=z_ref.dtype, device=z_ref.device)
    sd[:n_mzi] = eps_scale * sigma_drift_mzi
    sd[n_mzi:] = eps_scale * sigma_drift_nl
    return sd


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def output_prediction_mse(
    model, spec, z_belief, z_drifted, x_test: torch.Tensor,
) -> float:
    with torch.no_grad():
        y_belief = pin_motion_flat_forward(model, z_belief, x_test, spec)
        y_hw = pin_motion_flat_forward(model, z_drifted, x_test, spec)
    return float((y_belief - y_hw).pow(2).mean().item())


def d_eff_proxy(posterior_std: torch.Tensor, prior_std: torch.Tensor) -> float:
    """P5: Σ_i (1 - σ_post_i² / σ_prior_i²). Direct analogue of d_eff without
    Jacobian re-assembly; approaches d_eff under the AR(1) + mean-field
    Gaussian used here.
    """
    ratio = (posterior_std / prior_std.clamp_min(1e-30)).pow(2)
    return float((1.0 - ratio).sum().item())


def mle_warm_init(
    *, model, spec, z_init: torch.Tensor,
    pose_input: torch.Tensor, pose_target: torch.Tensor,
    sigma_obs: float, n_steps: int = 200, lr: float = 1e-3,
    max_dz_norm: float = 5.0,
) -> tuple[torch.Tensor, dict]:
    """Adam minimisation of MSE(pred, target) starting from z_init.

    Approximates the Gauss-Newton / IEKF iterations the panel proposed for w=0
    warm start — drives z toward the likelihood MLE without the prior KL term
    that drags VI back to z_ref. Loss is normalised per-element to avoid
    Adam's first-step overshoot in high-output-dim models. We track the best
    iterate (early-stop in spirit) and abort if dz norm exceeds `max_dz_norm`.

    Returns (z_warm, diag) where diag contains the loss trajectory, the dz
    norm achieved, and the step at which `best_loss` was reached.
    """
    z = z_init.detach().clone().to(torch.float64).requires_grad_(True)
    pose_target_d = pose_target.detach().to(torch.float64)
    pose_input_d = pose_input.detach()
    opt = torch.optim.Adam([z], lr=lr)
    z_init_ref = z_init.detach().to(torch.float64)

    init_loss = None
    best_loss = float("inf")
    best_z = z.detach().clone()
    best_step = 0
    diverged = False
    for step in range(n_steps):
        opt.zero_grad()
        pred = pin_motion_flat_forward(
            model, z, pose_input_d, spec
        ).to(torch.float64)
        # Per-element MSE — keeps gradient magnitude O(1) regardless of probe_batch
        loss = (pred - pose_target_d).pow(2).mean()
        loss.backward()
        if init_loss is None:
            init_loss = float(loss.item())
        cur_loss = float(loss.item())
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_z = z.detach().clone()
            best_step = step
        # Trust-region: abort if step has wandered too far in parameter space
        cur_dz = float((z.detach() - z_init_ref).norm().item())
        if cur_dz > max_dz_norm:
            diverged = True
            break
        opt.step()

    final_loss = float(loss.item())
    final_dz_norm = float((z.detach() - z_init_ref).norm().item())
    grad_norm = float(z.grad.detach().norm().item()) if z.grad is not None else float("nan")
    # Use best iterate (early-stop) — guards against Adam late-stage drift
    z_warm = best_z.to(z_init.dtype)
    diag = {
        "warm_init_loss_mse": init_loss,
        "warm_best_loss_mse": best_loss,
        "warm_final_loss_mse": final_loss,
        "warm_n_steps": int(min(step + 1, n_steps)),
        "warm_best_step": int(best_step),
        "warm_grad_norm": grad_norm,
        "warm_dz_norm_best": float((best_z - z_init_ref).norm().item()),
        "warm_dz_norm_final": final_dz_norm,
        "warm_diverged": bool(diverged),
        "warm_lr": float(lr),
    }
    return z_warm, diag


# ---------------------------------------------------------------------------
# One (seed, eps, W) run
# ---------------------------------------------------------------------------


def run_one_condition(
    *,
    model, spec, z_ref,
    seed: int, action_num: int,
    W: int,
    probe_batch: int, test_batch: int,
    drift_sigma_mzi: float, drift_sigma_nl: float,
    rho_mzi: float, rho_nl: float,
    eps_scale: float, obs_noise_sigma: float,
    vi_steps: int, lr: float,
    refine_iter: int, refine_length: int, refine_frames: int,
    save_dir: Path | None, device: str,
    w0_init_mode: str = "prior",
    w0_warm_steps: int = 200,
    w0_warm_lr: float = 5e-2,
    probe_source: str = "pose_dataset",
    probe_noise_sigma: float = 0.1,
    shrinkage_mode: str = "basis_zero",
    shrinkage_sigma_q_tight: float = 0.005,
    online_revert_threshold: float = 3.0,
    mu_finder: str = "vi",
    iekf_K: int = 10,
    iekf_cg_iters: int = 30,
    iekf_lm: bool = False,
    iekf_lm_mu_init: float = 1e-3,
    cl_K: int = 50,
    cl_lr: float = 1e-3,
    cl_lambda_motion: float = 1.0,
    cl_sigma_motion: float = 0.05,
    cl_refine_length: int = 50,
    cl_refine_iter: int = 1,
    cl_bma_n: int = 1,
) -> dict:
    rng = np.random.default_rng(seed)
    n_mzi = spec.n_mzi

    # 1) Drift chain z_1, z_2, ..., z_W (each entry is a drifted state;
    # post-bugfix 2026-04-25, no z_ref anchor at index 0).
    z_chain = sample_ar1_chain(
        z_ref, W=W, n_mzi=n_mzi,
        sigma_drift_mzi=drift_sigma_mzi, sigma_drift_nl=drift_sigma_nl,
        rho_mzi=rho_mzi, rho_nl=rho_nl, eps_scale=eps_scale, rng=rng,
    )

    # 2) Build per-window objects.
    noise_model = PoseNoiseModel(
        sigma_j=torch.full((20,), obs_noise_sigma, dtype=torch.float64)
    )
    # Fabrication prior σ uses the calibrator's physics-aligned default
    # (σ_θ = 0.0953 rad from Clements/Reck FDTD MC pushforward). Crucially,
    # this is SEPARATE from drift_sigma_mzi/_nl which parameterise the AR(1)
    # one-step innovation in `sample_ar1_chain`. Earlier code conflated the
    # two by passing `sigma_mzi=drift_sigma_mzi`; that aliased a fab-prior
    # decision to a drift-dynamics decision and was fixed 2026-04-25.
    cal = PINMotionCalibrator(
        model=model, spec=spec, noise=noise_model, z_ref=z_ref,
        init_log_std_offset=-1.0,
    )
    rho_vec = build_rho_tensor(z_ref, n_mzi, rho_mzi, rho_nl)
    drift_std_vec = build_drift_std_tensor(
        z_ref, n_mzi, drift_sigma_mzi, drift_sigma_nl, eps_scale
    )
    control_std_zero = torch.zeros_like(drift_std_vec)

    # 3) Per-window loop with PER-WINDOW motion evaluation (§11.13.1 update).
    # Pre-compute oracle motion ONCE (z_ref doesn't change across windows).
    print(f"  pre-computing oracle motion at z_ref ...", flush=True)
    ev_oracle = run_refinement_and_eval(
        model, z_ref, spec, action_num=action_num,
        iter_=refine_iter, length=refine_length, frames=refine_frames,
        seed=seed, device=device,
    )
    mpjpe_oracle = ev_oracle["mpjpe_vs_gt"]
    fid_oracle = ev_oracle["fid"]
    kid_oracle = ev_oracle["kid_mean"]
    div_oracle = ev_oracle["diversity"]
    oracle_generated = ev_oracle["generated"]  # (length, 20, 3)

    per_window: list[dict] = []
    per_window_uncal_gen: list = []  # save for animation later
    per_window_cal_gen: list = []
    posterior = None
    prior = None
    mu_w = None  # tracked across windows for both VI and IEKF μ-finders
    std_w = None
    t0 = time.time()
    for w in range(W):
        # 3a) Observation at z_w. Probe source controlled by `probe_source`:
        #   pose_dataset    — original Pose(action_num) random samples
        #   motion_aligned  — drawn from the s10_e01 sequence motion gen actually
        #                     uses, with iter-1-matched 0.1-σ noise. This forces
        #                     J_probe ≈ J_motion and tests the panel hypothesis
        #                     that probe/task subspace mismatch is the bottleneck.
        if probe_source == "motion_aligned":
            pose_input = load_motion_aligned_probe_batch(
                action_num, probe_batch, seed=seed + 1 + w,
                frames=refine_frames, noise_sigma=probe_noise_sigma,
            ).to(device)
        else:
            pose_input = load_probe_batch(
                action_num, probe_batch, seed=seed + 1 + w
            ).to(device)
        with torch.no_grad():
            y_clean = pin_motion_flat_forward(model, z_chain[w], pose_input, spec)
        pose_target = (y_clean + obs_noise_sigma * torch.randn_like(y_clean)).detach()
        obs = MotionObservation(pose_input=pose_input, pose_target=pose_target).as_joint()

        # 3b) Prior.
        warm_diag = None
        if w == 0:
            prior = cal.physics_prior(PriorMode.FABRICATION_SCALE)
            if w0_init_mode == "mle_warm":
                # Panel-prescribed IEKF-style init: pre-optimise z by Adam on
                # neg-log-lik (no prior KL), then use that as q.mean init via
                # `prior.mean` override. VI then does its normal job; this
                # diagnostic isolates "VI got stuck because init was prior.mean".
                z_warm, warm_diag = mle_warm_init(
                    model=model, spec=spec, z_init=prior.mean,
                    pose_input=pose_input, pose_target=pose_target,
                    sigma_obs=obs_noise_sigma,
                    n_steps=w0_warm_steps, lr=w0_warm_lr,
                )
                prior = PriorSpec(mode=prior.mode, mean=z_warm, std=prior.std)
                print(
                    f"  [w=0 mle_warm] dz_best={warm_diag['warm_dz_norm_best']:.4f} "
                    f"mse {warm_diag['warm_init_loss_mse']:.4g} → "
                    f"{warm_diag['warm_best_loss_mse']:.4g} "
                    f"@step{warm_diag['warm_best_step']}/{warm_diag['warm_n_steps']} "
                    f"diverged={warm_diag['warm_diverged']}",
                    flush=True,
                )
        else:
            # Use last window's μ/σ as Kalman relay (works for both VI and IEKF modes)
            assert mu_w is not None and std_w is not None
            pred_mean, pred_std = kalman_ar1_predict(
                relay_mean=mu_w.detach(),
                relay_std=std_w.detach(),
                z_ref=z_ref,
                drift_std=drift_std_vec,
                control_std=control_std_zero,
                rho=rho_vec,
            )
            prior = PriorSpec(
                mode=PriorMode.FABRICATION_SCALE,
                mean=pred_mean, std=pred_std,
            )

        # 3c) μ-finder fit at this window. Two modes:
        #   vi    — mean-field VI (legacy default)
        #   iekf  — Hessian-free Gauss-Newton (PASS_T1 with identity_W
        #           shrinkage at canonical ε=20, panel finding 2026-04-26).
        #           Walks K small CG-solved steps from prior.mean; stays close
        #           to gradient direction so V_motion-component of μ is
        #           preserved even if the iterate lands at a probe-likelihood
        #           alias (cos/sin periodicity).
        cl_z_samples = None  # set only by closed_loop μ-finder; gates BMA eval below
        tol = ELBOTolerance(
            rel_tol=1e-4, patience_steps=20,
            min_steps=max(vi_steps // 4, 100), max_steps=vi_steps, smoothing=10,
        )
        t_vi = time.time()
        if mu_finder == "vi":
            posterior = cal.fit_window(obs, prior, tol, lr=lr, n_mc=1, verbose_every=0)
            mu_w = posterior.mean.detach()
            std_w = posterior.std.detach()
            vi_converged_flag = bool(posterior.convergence.converged)
            vi_steps_taken = int(posterior.convergence.steps_taken)
            vi_final_elbo = float(posterior.convergence.final_elbo)
        elif mu_finder == "iekf":
            from experiments.pin_motion_pilot.iekf_mu_test import gauss_newton_iekf
            mu_w, iekf_hist = gauss_newton_iekf(
                model=model, spec=spec, z_init=prior.mean,
                x_probe=pose_input, y_target=pose_target,
                sigma_obs=obs_noise_sigma,
                sigma_prior_per_dim=prior.std,
                K=iekf_K, n_cg_iters=iekf_cg_iters, verbose=False,
                lm=iekf_lm, lm_mu_init=iekf_lm_mu_init,
            )
            mu_w = mu_w.detach().to(prior.mean.dtype)
            std_w = (prior.std * 0.8).clone()
            vi_converged_flag = True  # IEKF deterministic, K-step
            vi_steps_taken = iekf_K
            vi_final_elbo = float(-iekf_hist[-1]["mse"]) if iekf_hist else float("nan")
            posterior = None
        elif mu_finder == "closed_loop":
            # 2026-04-27 closed-loop sensor fusion μ-finder.
            # Probe likelihood + motion-task likelihood (cf. AO focal-plane
            # sharpening, ORBIT QOC, ILC output projection).
            # Cost: each Adam step backprops through `cl_refine_length` ×
            # `cl_refine_iter` motion forward passes.
            from experiments.pin_motion_pilot.closed_loop_mu_finder import (
                differentiable_refinement_short, closed_loop_mu_finder,
            )
            # Pre-compute the deployed device's motion observation
            with torch.no_grad():
                y_motion_obs = differentiable_refinement_short(
                    model, z_chain[w], spec, action_num=action_num,
                    refine_length=cl_refine_length,
                    refine_iter=cl_refine_iter,
                    refine_frames=refine_frames,
                    seed=seed, device=device,
                )
            mu_w_final, cl_hist, z_traj = closed_loop_mu_finder(
                model=model, spec=spec, z_init=prior.mean,
                x_probe=pose_input, y_probe=pose_target,
                y_motion_obs=y_motion_obs.detach(),
                sigma_obs=obs_noise_sigma, sigma_motion=cl_sigma_motion,
                sigma_prior_per_dim=prior.std,
                action_num=action_num,
                motion_seed=seed,
                refine_length=cl_refine_length,
                refine_iter=cl_refine_iter,
                refine_frames=refine_frames,
                lambda_motion=cl_lambda_motion,
                K=cl_K, lr=cl_lr,
                verbose=True,
            )
            # SWA-Gaussian crude posterior approximation: use last cl_bma_n
            # iterates as q(z|D) samples. cl_bma_n=1 reduces to plug-in mode.
            swa_n = max(1, min(cl_bma_n, len(z_traj)))
            cl_z_samples = [z_b.to(prior.mean.dtype) for z_b in z_traj[-swa_n:]]
            mu_w = torch.stack(cl_z_samples).mean(0)
            std_w = (prior.std * 0.8).clone()
            vi_converged_flag = True
            vi_steps_taken = cl_K
            vi_final_elbo = float(-cl_hist[-1]["L_probe"]) if cl_hist else float("nan")
            posterior = None
        else:
            raise ValueError(f"mu_finder must be 'vi' or 'iekf', got {mu_finder!r}")
        t_vi = time.time() - t_vi

        # 3d) Active correction at this window: basis-aware shrinkage.
        with torch.no_grad():
            val_target_w = pin_motion_flat_forward(model, z_ref, pose_input, spec).detach()
        # Use full probe batch for P_T (was limited to 8). More samples → smoother
        # task-gradient covariance → less stochastic basis. Cost: linear in n_samples.
        P_T_w, _ = compute_pin_motion_task_basis(
            model=model, spec=spec, z_lin=mu_w,
            val_x=pose_input, val_target=val_target_w,
            n_samples=int(pose_input.shape[0]), tau=0.95,
        )
        if shrinkage_mode == "basis_zero":
            z_cal_w, _ = basis_aware_shrinkage_correction(
                z_true=z_chain[w], z_ref=z_ref, z_hat=mu_w,
                post_std=std_w, effective_prior_std=prior.std,
                P_T=P_T_w, ortho_mode="zero",
            )
        elif shrinkage_mode == "basis_diag":
            z_cal_w, _ = basis_aware_shrinkage_correction(
                z_true=z_chain[w], z_ref=z_ref, z_hat=mu_w,
                post_std=std_w, effective_prior_std=prior.std,
                P_T=P_T_w, ortho_mode="diag",
            )
        elif shrinkage_mode == "identity_W":
            # 2026-04-26 oracle-μ ablation finding: basis_aware with
            # ortho_mode="zero" leaves 95-99% of drift uncorrected (P_T captures
            # only V_probe-projected part, which is 5% at canonical ε=20). The
            # diag/identity_W shrinkage uses the full e=z_ref-μ vector with
            # diagonal W=σ_pri²/(σ_pri²+σ_post²) per-dim weighting. With oracle μ,
            # this recovers rec_frac=+0.67 at ε=20 (vs -0.45 with basis_zero).
            w_diag = (prior.std.pow(2) /
                      (prior.std.pow(2) + std_w.pow(2)).clamp_min(1e-30))
            z_cal_w = (z_chain[w] + (w_diag * (z_ref - mu_w))).to(z_chain[w].dtype)
        elif shrinkage_mode == "identity_W_tight":
            # 2026-04-27 Tier 1 mechanism fix: under the W=σ_p²/(σ_p²+σ_q²)
            # formula, the legacy std_w ≈ 0.8·σ_p produces W ≈ 0.61 — z_cal
            # gets stuck 39% short of z_ref even with oracle μ. Override σ_q
            # with a TIGHT scalar (default 0.005 << σ_p=0.0953) to push W → 1
            # and let z_cal nearly fully revert toward z_ref. Caveat: any
            # μ-noise propagates ~1×, so multi-seed variance may grow.
            sigma_q_scalar = float(shrinkage_sigma_q_tight)
            sigma_q_vec = torch.full_like(prior.std, sigma_q_scalar,
                                            dtype=prior.std.dtype)
            w_diag = (prior.std.pow(2) /
                      (prior.std.pow(2) + sigma_q_vec.pow(2)).clamp_min(1e-30))
            z_cal_w = (z_chain[w] + (w_diag * (z_ref - mu_w))).to(z_chain[w].dtype)
        elif shrinkage_mode == "identity_full":
            # 2026-04-27 Tier 0 trivial baseline: z_cal := z_ref directly.
            # Should give rec_frac → 1.0 by construction (motion at z_ref =
            # oracle motion). Tests whether the calibrator's "active correction"
            # mechanism actually beats just resetting the device to factory
            # parameters. If yes, the calibrator framework is justified;
            # if no, the experimental setup has no role for the calibrator.
            z_cal_w = z_ref.detach().clone().to(z_chain[w].dtype)
        elif shrinkage_mode == "online_revert":
            # 2026-04-27 detection-based online calibration: use probes to
            # DETECT drift magnitude (not direction), then full revert when
            # drift exceeds tolerance. Calibrator's role becomes a binary
            # trigger informed by observations, sidestepping the V_motion
            # direction non-identifiability that prevents direction-based
            # correction from preserving high-amplitude motion content (e.g.,
            # the "high arm wave" gesture in action 1).
            with torch.no_grad():
                y_ref_pred = pin_motion_flat_forward(
                    model, z_ref, pose_input, spec
                ).to(torch.float64)
            # Whitened RMS residual against z_ref; ~ N(0, 1) per dim under no drift
            residual = (pose_target.to(torch.float64) - y_ref_pred) / max(obs_noise_sigma, 1e-12)
            r = float(residual.pow(2).mean().sqrt())
            # Trigger threshold: 3× the noise floor (i.e., 3σ_obs detection)
            drift_detected = r > online_revert_threshold
            print(f"  [online_revert] residual_rms={r:.2f} (threshold={online_revert_threshold:.2f}, "
                  f"trigger={drift_detected})", flush=True)
            if drift_detected:
                z_cal_w = z_ref.detach().clone().to(z_chain[w].dtype)
            else:
                z_cal_w = z_chain[w].detach().clone().to(z_chain[w].dtype)
        else:
            raise ValueError(
                f"shrinkage_mode must be in {{basis_zero, basis_diag, "
                f"identity_W, identity_W_tight, identity_full, online_revert}}, "
                f"got {shrinkage_mode!r}"
            )

        # 3e) Per-window MOTION EVALUATION at z_drifted_w (uncal) and z_cal_w (cal).
        # Oracle is constant across windows, computed pre-loop.
        t_eval = time.time()
        ev_uncal_w = run_refinement_and_eval(
            model, z_chain[w], spec, action_num=action_num,
            iter_=refine_iter, length=refine_length, frames=refine_frames,
            seed=seed, device=device,
        )
        if cl_z_samples is not None and len(cl_z_samples) > 1 and \
                shrinkage_mode == "identity_W_tight":
            # Posterior-predictive (BMA) eval over SWA samples from closed_loop.
            # Each z_b → z_cal_b via identity_W_tight shrinkage → motion eval.
            # Aggregates: mean per-sample mpjpe/fid/kid/diversity (predictive
            # mean), pooled generated for downstream viz.
            sigma_q_t = float(shrinkage_sigma_q_tight)
            w_diag_bma = (prior.std.pow(2) /
                          (prior.std.pow(2) + sigma_q_t * sigma_q_t)
                          ).clamp_min(1e-30)
            mpjpes_b, fids_b, kids_b, divs_b, gens_b = [], [], [], [], []
            for z_b in cl_z_samples:
                z_cal_b = (z_chain[w] + (w_diag_bma * (z_ref - z_b))
                           ).to(z_chain[w].dtype)
                ev_b = run_refinement_and_eval(
                    model, z_cal_b, spec, action_num=action_num,
                    iter_=refine_iter, length=refine_length,
                    frames=refine_frames, seed=seed, device=device,
                )
                mpjpes_b.append(ev_b["mpjpe_vs_gt"])
                fids_b.append(ev_b["fid"])
                kids_b.append(ev_b["kid_mean"])
                divs_b.append(ev_b["diversity"])
                gens_b.append(ev_b["generated"])
            ev_cal_w = {
                "mpjpe_vs_gt": float(sum(mpjpes_b) / len(mpjpes_b)),
                "fid": float(sum(fids_b) / len(fids_b)),
                "kid_mean": float(sum(kids_b) / len(kids_b)),
                "diversity": float(sum(divs_b) / len(divs_b)),
                "generated": np.concatenate(gens_b, axis=0),
            }
        else:
            ev_cal_w = run_refinement_and_eval(
                model, z_cal_w, spec, action_num=action_num,
                iter_=refine_iter, length=refine_length, frames=refine_frames,
                seed=seed, device=device,
            )
        eval_w_seconds = time.time() - t_eval

        mpjpe_uncal_w = ev_uncal_w["mpjpe_vs_gt"]
        mpjpe_cal_w = ev_cal_w["mpjpe_vs_gt"]
        gap = mpjpe_uncal_w - mpjpe_oracle
        mpjpe_rec_w = ((mpjpe_uncal_w - mpjpe_cal_w) / gap) if abs(gap) > 1e-9 else 0.0

        deff = d_eff_proxy(std_w, prior.std.detach())
        per_window.append({
            "w": w,
            "vi_seconds": t_vi,
            "eval_seconds": eval_w_seconds,
            "vi_steps": vi_steps_taken,
            "vi_converged": vi_converged_flag,
            "vi_final_elbo": vi_final_elbo,
            "post_std_rms": float(std_w.pow(2).mean().sqrt().item()),
            "d_eff_proxy": deff,
            "mpjpe_oracle_vs_gt": mpjpe_oracle,        # constant
            "mpjpe_uncal_vs_gt": mpjpe_uncal_w,
            "mpjpe_cal_vs_gt": mpjpe_cal_w,
            "mpjpe_recovered_frac": mpjpe_rec_w,
            "fid_oracle": fid_oracle,                  # constant
            "fid_uncal": ev_uncal_w["fid"],
            "fid_cal": ev_cal_w["fid"],
            "kid_oracle": kid_oracle,
            "kid_uncal": ev_uncal_w["kid_mean"],
            "kid_cal": ev_cal_w["kid_mean"],
            "diversity_oracle": div_oracle,
            "diversity_uncal": ev_uncal_w["diversity"],
            "diversity_cal": ev_cal_w["diversity"],
            "warm_init": warm_diag,  # None unless w=0 + mle_warm
        })
        # Save generated tensors for visualization (downsampled)
        per_window_uncal_gen.append(ev_uncal_w["generated"])
        per_window_cal_gen.append(ev_cal_w["generated"])

        print(f"    w={w}: mpjpe[orc/unc/cal]={mpjpe_oracle:.4f}/{mpjpe_uncal_w:.4f}/{mpjpe_cal_w:.4f} "
              f"rec_frac={mpjpe_rec_w:+.3f} ({(time.time() - t0):.0f}s)", flush=True)

    t_total = time.time() - t0
    assert prior is not None
    # IEKF mode doesn't construct a Posterior object — recover μ/std from the
    # last per-window saved values.
    if posterior is not None:
        mu_final = posterior.mean.detach()
        std_final = posterior.std.detach()
    else:
        mu_final = mu_w.detach()
        std_final = std_w.detach()
    z_final = z_chain[-1]

    # 4) Final-window summary (reuses last per_window entry — already computed).
    final_w = per_window[-1]
    mpjpe_oracle_vs_gt = final_w["mpjpe_oracle_vs_gt"]
    mpjpe_uncal_vs_gt = final_w["mpjpe_uncal_vs_gt"]
    mpjpe_cal_vs_gt = final_w["mpjpe_cal_vs_gt"]
    mpjpe_recovered_frac = final_w["mpjpe_recovered_frac"]
    d_eff_proxy_final = final_w["d_eff_proxy"]

    # P2 held-out probe MSE (final-window only — kept for legacy comparison).
    x_test = load_probe_batch(action_num, test_batch, seed=seed + 9991).to(device)
    # Reconstruct z_cal_w at final window for pred_mse computation.
    val_target_final = pin_motion_flat_forward(model, z_ref, pose_input, spec).detach()
    P_T_final, _ = compute_pin_motion_task_basis(
        model=model, spec=spec, z_lin=mu_final,
        val_x=pose_input, val_target=val_target_final,
        n_samples=min(8, pose_input.shape[0]), tau=0.95,
    )
    z_cal_corrected, _ = basis_aware_shrinkage_correction(
        z_true=z_final, z_ref=z_ref, z_hat=mu_final,
        post_std=std_final, effective_prior_std=prior.std,
        P_T=P_T_final, ortho_mode="zero",
    )
    pred_mse_uncal_to_oracle = output_prediction_mse(model, spec, z_final, z_ref, x_test)
    pred_mse_cal_to_oracle = output_prediction_mse(model, spec, z_cal_corrected, z_ref, x_test)
    pred_recovered_frac = 1.0 - pred_mse_cal_to_oracle / max(pred_mse_uncal_to_oracle, 1e-30)
    eval_seconds = sum(w["eval_seconds"] for w in per_window)

    # 6) Parameter-space recovery (for diagnostics; not gated).
    d_drift = (z_final - z_ref).to(torch.float64)
    d_post = (mu_final - z_ref).to(torch.float64)
    resid = (mu_final - z_final).to(torch.float64)
    eta_mzi = 1.0 - float(
        (resid[:n_mzi].pow(2).sum()
         / d_drift[:n_mzi].pow(2).sum().clamp_min(1e-30)).item()
    )
    eta_nl = 1.0 - float(
        (resid[n_mzi:].pow(2).sum()
         / d_drift[n_mzi:].pow(2).sum().clamp_min(1e-30)).item()
    )
    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na = a.norm(); nb = b.norm()
        if na <= 1e-30 or nb <= 1e-30:
            return 0.0
        return float((a.dot(b) / (na * nb)).item())
    recov = {
        "eta_mzi": eta_mzi, "eta_nl": eta_nl,
        "cos_mzi": _cos(d_post[:n_mzi], d_drift[:n_mzi]),
        "cos_nl": _cos(d_post[n_mzi:], d_drift[n_mzi:]),
    }

    # 7) Dump npz including per-window generated tensors (for visualization).
    npz_rel = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        npz_path = save_dir / f"seed{seed}_eps{eps_scale:g}_W{W}.npz"
        chain_np = np.stack([z.cpu().numpy() for z in z_chain], axis=0)
        # Per-window generated tensors stacked: shape (W, length, 20, 3)
        uncal_gen_arr = np.stack(per_window_uncal_gen, axis=0).astype(np.float32)
        cal_gen_arr = np.stack(per_window_cal_gen, axis=0).astype(np.float32)
        oracle_gen_arr = np.asarray(oracle_generated, dtype=np.float32)
        np.savez(
            npz_path,
            z_chain=chain_np,                # (W, n_total)
            mu_final=mu_final.cpu().numpy(),
            std_final=std_final.cpu().numpy(),
            prior_mean_final=prior.mean.cpu().numpy(),
            prior_std_final=prior.std.cpu().numpy(),
            z_ref=z_ref.cpu().numpy(),
            x_test=x_test.cpu().numpy(),
            n_mzi=np.array(n_mzi, dtype=np.int64),
            oracle_generated=oracle_gen_arr,        # (length, 20, 3)
            uncal_generated_per_window=uncal_gen_arr,  # (W, length, 20, 3)
            cal_generated_per_window=cal_gen_arr,
        )
        npz_rel = str(npz_path)

    return {
        "seed": seed,
        "eps_scale": eps_scale,
        "W": W,
        "total_seconds": t_total,
        "per_window": per_window,
        "final": {
            # PCNN-aligned (§11.13) — primary semantics.
            # oracle = pristine (z_ref); uncal = drifted no-correction;
            # cal = drifted + James-Stein correction.
            "pred_mse_oracle_self": 0.0,                          # by construction
            "pred_mse_uncal_to_oracle": pred_mse_uncal_to_oracle,  # ‖f(z_drifted) − f(z_ref)‖²
            "pred_mse_cal_to_oracle": pred_mse_cal_to_oracle,      # ‖f(z_corrected) − f(z_ref)‖²
            "pred_recovered_frac": pred_recovered_frac,            # 1.0 = full recovery
            "mpjpe_oracle_vs_gt": mpjpe_oracle_vs_gt,              # pristine ceiling
            "mpjpe_uncal_vs_gt": mpjpe_uncal_vs_gt,                # drifted no-correction
            "mpjpe_cal_vs_gt": mpjpe_cal_vs_gt,                    # drifted + correction
            "mpjpe_recovered_frac": mpjpe_recovered_frac,          # PCNN-style recovery
            "fid_oracle": final_w["fid_oracle"],
            "fid_uncal": final_w["fid_uncal"],
            "fid_cal": final_w["fid_cal"],
            "kid_oracle": final_w["kid_oracle"],
            "kid_uncal": final_w["kid_uncal"],
            "kid_cal": final_w["kid_cal"],
            "diversity_oracle": final_w["diversity_oracle"],
            "diversity_uncal": final_w["diversity_uncal"],
            "diversity_cal": final_w["diversity_cal"],
            "d_eff_proxy": d_eff_proxy_final,
            "eval_seconds": eval_seconds,
        },
        "recovery": recov,
        "npz_path": npz_rel,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+",
                    default=[10835, 10836, 10837, 10838, 10839])
    ap.add_argument("--eps-scales", type=float, nargs="+", default=[5.0, 20.0])
    ap.add_argument("--Ws", type=int, nargs="+", default=[1, 2, 5])
    ap.add_argument("--probe-batch", type=int, default=16)
    ap.add_argument("--test-batch", type=int, default=32)
    # σ_drift_block defaults updated 2026-04-26 to 0.01 (motion-detection scale).
    # PIN MNIST nominal σ=0.0015 (Bogaerts 2020 stationary std) was found
    # below motion-task degradation threshold (uncal MPJPE remained at oracle
    # level even at ε=20 = 30 mrad/win). Motion gen has stronger attractor
    # stability than MNIST classification — small parameter drifts don't break
    # iterative refinement output. σ=0.01 = 6.7× PIN MNIST baseline gives
    # innov_std=1.29 mrad/win at ε=1 (still close to physical drift literature)
    # and ε=5 → 6.45 mrad/win (matches old σ=0.05 ε=1 = §11.10 detectable regime).
    ap.add_argument("--drift-sigma-mzi", type=float, default=0.01)
    ap.add_argument("--drift-sigma-nl", type=float, default=0.01)
    ap.add_argument("--rho-mzi", type=float, default=0.9917)
    ap.add_argument("--rho-nl", type=float, default=0.9048)
    ap.add_argument("--obs-noise-sigma", type=float, default=0.01)
    ap.add_argument("--vi-steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--refine-iter", type=int, default=3)
    ap.add_argument("--refine-length", type=int, default=200)
    ap.add_argument("--refine-frames", type=int, default=8)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--no-dump", action="store_true")
    ap.add_argument("--tag", type=str, default="v2_kalman")
    # 2026-04-26 panel ablation: w=0 init mode
    ap.add_argument("--w0-init-mode", type=str, default="prior",
                    choices=["prior", "mle_warm"],
                    help="prior=q.mean init from FAB prior (default); "
                         "mle_warm=Adam pretraining of z on -log_lik before VI.")
    ap.add_argument("--w0-warm-steps", type=int, default=200,
                    help="Adam steps for mle_warm.")
    ap.add_argument("--w0-warm-lr", type=float, default=1e-3,
                    help="Adam lr for mle_warm. Smaller than VI lr (5e-3) because "
                         "MLE has no KL regulariser; large lr blows up Adam's "
                         "first-step bias on high-output-dim photonic models.")
    # 2026-04-26 panel ablation: probe distribution
    ap.add_argument("--probe-source", type=str, default="pose_dataset",
                    choices=["pose_dataset", "motion_aligned"],
                    help="pose_dataset=Pose(action_num) random (default); "
                         "motion_aligned=draw from the s10_e01 sequence motion "
                         "task uses, matching iter-1 noise level. Tests whether "
                         "J_probe-vs-J_motion subspace mismatch is the §2.5 bottleneck.")
    ap.add_argument("--probe-noise-sigma", type=float, default=0.1,
                    help="Gaussian noise σ added to motion_aligned probes "
                         "(default 0.1 = matches Yan refinement iter-1).")
    # 2026-04-26 oracle-μ ablation: shrinkage formula choice
    ap.add_argument("--shrinkage-mode", type=str, default="basis_zero",
                    choices=["basis_zero", "basis_diag", "identity_W",
                             "identity_W_tight", "identity_full",
                             "online_revert"],
                    help="basis_zero (legacy default) corrects only V_probe-"
                         "projected drift via P_T (~5% at canonical ε=20). "
                         "basis_diag adds diagonal correction in V_probe^perp. "
                         "identity_W uses full vector × diag W=σ_pri²/(σ_pri²+σ_post²) "
                         "with no projection. Oracle-μ data: identity_W and "
                         "basis_diag give rec_frac +0.67 at ε=20 (PASS_T1 ✓), "
                         "basis_zero gives -0.45 (legacy fails).")
    # 2026-04-26 panel finding: combine identity_W shrinkage with IEKF μ-finder
    # for paper-grade active correction at canonical ε=20.
    ap.add_argument("--mu-finder", type=str, default="vi",
                    choices=["vi", "iekf", "closed_loop"],
                    help="vi=mean-field Adam (legacy). iekf=K-step Gauss-Newton "
                         "(panel finding: with identity_W, gives rec_frac +0.48 "
                         "single-seed at ε=20 vs -2.33 with VI).")
    ap.add_argument("--iekf-K", type=int, default=10,
                    help="Number of IEKF iterations.")
    ap.add_argument("--iekf-cg-iters", type=int, default=30,
                    help="Conjugate-gradient iterations per IEKF step.")
    ap.add_argument("--iekf-lm", action="store_true",
                    help="Enable Levenberg-Marquardt damping in IEKF "
                         "(Skoglund et al. FUSION 2015 / Bell SIAM 1994). "
                         "Trust-region accept/reject around GN step. Cures "
                         "cos/sin overshoot at ε=20 in nonlinear regime.")
    ap.add_argument("--iekf-lm-mu-init", type=float, default=1e-3,
                    help="Initial LM damping μ_LM. Grows ×10 on cost-reject, "
                         "shrinks ÷3 on accept.")
    # 2026-04-27 closed-loop sensor-fusion μ-finder
    ap.add_argument("--cl-K", type=int, default=50,
                    help="Adam iterations for closed_loop μ-finder.")
    ap.add_argument("--cl-lr", type=float, default=1e-3,
                    help="Adam lr for closed_loop μ-finder.")
    ap.add_argument("--cl-lambda-motion", type=float, default=1.0,
                    help="Weight on motion-task likelihood vs probe likelihood.")
    ap.add_argument("--cl-sigma-motion", type=float, default=0.05,
                    help="Motion-task observation noise.")
    ap.add_argument("--cl-refine-length", type=int, default=50,
                    help="Reduced motion length for closed_loop autograd.")
    ap.add_argument("--cl-refine-iter", type=int, default=1,
                    help="Reduced motion refinement iter for closed_loop autograd.")
    ap.add_argument("--cl-bma-n", type=int, default=1,
                    help="SWA-Gaussian BMA: posterior-predictive eval over the "
                         "last N closed_loop iterates as crude q(z|D) samples. "
                         "n=1 reduces to plug-in mode estimate (legacy). n>1 "
                         "averages mpjpe/fid/diversity across N motion evals; "
                         "currently only supported with shrinkage=identity_W_tight.")
    ap.add_argument("--shrinkage-sigma-q-tight", type=float, default=0.005,
                    help="σ_q used by identity_W_tight (default 0.005 << "
                         "σ_p=0.0953 → W ≈ 0.997, near-full revert to z_ref).")
    ap.add_argument("--online-revert-threshold", type=float, default=3.0,
                    help="online_revert mode trigger: revert z_cal := z_ref "
                         "when whitened residual RMS > threshold (units of σ_obs). "
                         "Default 3.0 = 3σ detection.")
    args = ap.parse_args()

    t_all = time.time()
    model = load_yan_motion_model(action_num=args.action, device=args.device)
    spec = build_pin_motion_spec(model)
    z_ref = pin_motion_pack(model, spec).to(args.device)
    print(f"[kalman] spec: {spec}")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = WORKTREE / "logs" / "pin_motion_pilot"
    log_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = None if args.no_dump else (log_dir / f"dump_{args.tag}_{stamp}")

    ladder: list[dict] = []
    for eps_scale in args.eps_scales:
        for W in args.Ws:
            print(f"\n[kalman] === eps={eps_scale} W={W} ===")
            results: list[dict] = []
            for i, seed in enumerate(args.seeds, start=1):
                print(f"[kalman] eps={eps_scale} W={W} seed {i}/{len(args.seeds)} ({seed})")
                res = run_one_condition(
                    model=model, spec=spec, z_ref=z_ref,
                    seed=seed, action_num=args.action, W=W,
                    probe_batch=args.probe_batch, test_batch=args.test_batch,
                    drift_sigma_mzi=args.drift_sigma_mzi,
                    drift_sigma_nl=args.drift_sigma_nl,
                    rho_mzi=args.rho_mzi, rho_nl=args.rho_nl,
                    eps_scale=eps_scale, obs_noise_sigma=args.obs_noise_sigma,
                    vi_steps=args.vi_steps, lr=args.lr,
                    refine_iter=args.refine_iter,
                    refine_length=args.refine_length,
                    refine_frames=args.refine_frames,
                    save_dir=dump_dir, device=args.device,
                    w0_init_mode=args.w0_init_mode,
                    w0_warm_steps=args.w0_warm_steps,
                    w0_warm_lr=args.w0_warm_lr,
                    probe_source=args.probe_source,
                    probe_noise_sigma=args.probe_noise_sigma,
                    shrinkage_mode=args.shrinkage_mode,
                    shrinkage_sigma_q_tight=args.shrinkage_sigma_q_tight,
                    online_revert_threshold=args.online_revert_threshold,
                    mu_finder=args.mu_finder,
                    iekf_K=args.iekf_K,
                    iekf_cg_iters=args.iekf_cg_iters,
                    iekf_lm=args.iekf_lm,
                    iekf_lm_mu_init=args.iekf_lm_mu_init,
                    cl_K=args.cl_K,
                    cl_lr=args.cl_lr,
                    cl_lambda_motion=args.cl_lambda_motion,
                    cl_sigma_motion=args.cl_sigma_motion,
                    cl_refine_length=args.cl_refine_length,
                    cl_refine_iter=args.cl_refine_iter,
                    cl_bma_n=args.cl_bma_n,
                )
                f = res["final"]
                r = res["recovery"]
                print(
                    f"  W={W} pred_rec={f['pred_recovered_frac']:+.3f} "
                    f"mpjpe_rec={f['mpjpe_recovered_frac']:+.3f} "
                    f"MPJPE[orc/unc/cal]={f['mpjpe_oracle_vs_gt']:.4f}/{f['mpjpe_uncal_vs_gt']:.4f}/{f['mpjpe_cal_vs_gt']:.4f} "
                    f"FID[orc/unc/cal]={f['fid_oracle']:.2f}/{f['fid_uncal']:.2f}/{f['fid_cal']:.2f} "
                    f"d_eff={f['d_eff_proxy']:.0f} "
                    f"wall={res['total_seconds']:.0f}s"
                )
                results.append(res)

            # Aggregate across seeds at this (eps, W).
            prec = np.asarray([r["final"]["pred_recovered_frac"] for r in results])
            mrec = np.asarray([r["final"]["mpjpe_recovered_frac"] for r in results])
            de = np.asarray([r["final"]["d_eff_proxy"] for r in results])
            ladder.append({
                "eps_scale": eps_scale, "W": W,
                "n_seeds": len(results),
                "pred_recovered_frac": {"mean": float(prec.mean()), "sd": float(prec.std(ddof=1)) if len(prec) > 1 else None},
                "mpjpe_recovered_frac": {"mean": float(mrec.mean()), "sd": float(mrec.std(ddof=1)) if len(mrec) > 1 else None},
                "d_eff_proxy": {"mean": float(de.mean()), "sd": float(de.std(ddof=1)) if len(de) > 1 else None},
                "seed_results": results,
            })

    summary = {
        "tag": args.tag,
        "action": args.action,
        "seeds": list(args.seeds),
        "config": {k: getattr(args, k) for k in vars(args) if k not in ("seeds",)},
        "ladder": ladder,
        "wall_seconds": time.time() - t_all,
    }
    out_path = log_dir / f"stage1b_{args.tag}_action{args.action}_{stamp}.json"
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    # Final ladder table.
    print("\n[kalman] ======== LADDER SUMMARY ========")
    print(f"{'eps':>5} {'W':>3} {'pred_rec_frac':>16} {'mpjpe_rec_frac':>17} {'d_eff_proxy':>13}")
    for row in ladder:
        pg = row["pred_recovered_frac"]
        og = row["mpjpe_recovered_frac"]
        de = row["d_eff_proxy"]
        sd_pg = f"±{pg['sd']:.3f}" if pg["sd"] is not None else ""
        sd_og = f"±{og['sd']:.3f}" if og["sd"] is not None else ""
        sd_de = f"±{de['sd']:.1f}" if de["sd"] is not None else ""
        print(
            f"{row['eps_scale']:>5.1f} {row['W']:>3d} "
            f"{pg['mean']:>+7.3f} {sd_pg:>5} "
            f"{og['mean']:>+7.3f} {sd_og:>5} "
            f"{de['mean']:>+7.1f} {sd_de:>5}"
        )
    print(f"[kalman] report: {out_path}")
    if dump_dir is not None:
        print(f"[kalman] dumps:  {dump_dir}")
    print(f"[kalman] wall:   {summary['wall_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

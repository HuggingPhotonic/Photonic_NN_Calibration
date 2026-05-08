"""F3 driver (PREREG §10.8): diagonal vs full-rank VI comparison.

For each (seed × prior_mode × snr × transition × window) cell we fit
BOTH q_diag and q_full on the SAME observations with PAIRED MC streams:
- diagonal VI via `ClementsCalibrator.fit_window` (unchanged path).
- full-rank VI via `src.calibrator.full_rank.fit_vi_full_rank` with an
  inline ELBO closure that mirrors the diagonal recipe up to the
  reparametrization (z = μ + L·ε instead of z = μ + σ⊙ε).

Data generation (z_ref, drift_traj, control_traj, I_obs) is rebuilt
from the config with the same seed primes as `run.py`, so F3's paired
fits see the same observations as an equivalent `run.py` cell.

Output: `output_dir/seed_<sss>.json`, one record per (mode, window),
containing entropy_theta / prior-to-posterior KL for both families,
symmetric KL between families, and convergence info for each fit.

Usage:
    python -m experiments.clements_pilot.f3_fullrank \\
        --config experiments/clements_pilot/config_f3_fullrank.yaml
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
import yaml

from src.calibrator import (
    ClementsCalibrator,
    ELBOTolerance,
    JointObservation,
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)
from src.calibrator.base import _kl_diag_gaussian
from src.calibrator.full_rank import (
    entropy_mvn,
    fit_vi_full_rank,
    kl_diag_to_full,
    kl_full_to_diag_prior,
    kl_full_to_diag_q,
    make_L,
)
from src.likelihood.joint import joint_log_likelihood, NoiseModel
from src.priors.modes import PriorMode, TransitionMode

from experiments.clements_pilot.run import (
    build_block_std,
    build_fab_std,
    load_config,
    sample_control_trajectory,
    sample_drift_trajectory,
    write_run_provenance,
)


# -------------------- θ-block marginal entropy for full-rank --------------


def entropy_theta_full_rank(L: torch.Tensor, n_mzi: int) -> tuple[float, float]:
    """Marginal entropy of the θ-block under N(μ, LL^T).

    The θ-block covariance is Σ_θθ = L[:n_mzi, :] @ L[:n_mzi, :]^T.
    log|Σ_θθ| is computed via its Cholesky for numerical stability.
    Returns (H_theta, H_theta_per_dim) to match `posterior_diagnostics`.
    """
    L_theta_rows = L[:n_mzi, :]
    Sigma_theta = L_theta_rows @ L_theta_rows.T
    # Jitter only if strictly needed — LL^T is PSD by construction but the
    # θ-block may be near-singular if L has near-zero θ-rows. 1e-10 is
    # negligible relative to any numerical entropy we'd report.
    eye_d = torch.eye(n_mzi, dtype=Sigma_theta.dtype, device=Sigma_theta.device)
    try:
        L_theta = torch.linalg.cholesky(Sigma_theta)
    except torch._C._LinAlgError:
        L_theta = torch.linalg.cholesky(Sigma_theta + 1e-10 * eye_d)
    log_det = 2.0 * torch.diagonal(L_theta).log().sum()
    H = 0.5 * n_mzi * math.log(2.0 * math.pi * math.e) + 0.5 * log_det
    return float(H.item()), float(H.item() / n_mzi)


def entropy_theta_diag(theta_std: torch.Tensor) -> tuple[float, float]:
    """Marginal entropy under q_diag = N(μ, diag(θ_std²))."""
    d = theta_std.shape[-1]
    H = 0.5 * d * math.log(2.0 * math.pi * math.e) + theta_std.log().sum()
    return float(H.item()), float(H.item() / d)


# -------------------- Full-rank ELBO closure builder ----------------------


def build_fullrank_elbo_fn(
    *,
    mesh,
    input_field: torch.Tensor,
    noise: NoiseModel,
    obs: JointObservation,
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
    n_mc: int,
    vi_generator: torch.Generator | None,
):
    """Return elbo_fn(mean, L) that mirrors the diagonal recipe.

    Draws eps ~ N(0, I_d) of shape (n_mc, d) from `vi_generator`, evaluates
    z_i = mean + L · eps_i, runs the Clements forward + joint likelihood,
    averages log-lik, and subtracts the closed-form KL to the diagonal
    prior via `kl_full_to_diag_prior`. This is the verbatim full-rank
    analogue of the closure in `ClementsCalibrator.fit_window`.
    """

    def elbo_fn(q_mean: torch.Tensor, q_L: torch.Tensor) -> torch.Tensor:
        d = q_mean.shape[0]
        eps = torch.randn(
            (n_mc, d),
            device=q_mean.device,
            dtype=q_mean.dtype,
            generator=vi_generator,
        )
        lls = []
        for i in range(n_mc):
            z = q_mean + q_L @ eps[i]  # (d,) reparametrization
            U = clements_unitary(mesh, z)
            pred_intensity = intensity_from_unitary(U, input_field)
            ll = joint_log_likelihood(
                obs,
                predicted_label_logits=None,
                predicted_intensity=pred_intensity,
                predicted_probe=None,
                noise=noise,
            )
            lls.append(ll.total)
        ell = torch.stack(lls).mean()
        kl = kl_full_to_diag_prior(q_mean, q_L, prior_mean, prior_std)
        return ell - kl

    return elbo_fn


# -------------------- Cell runner -----------------------------------------


def run_one_cell(
    *,
    mesh,
    input_field: torch.Tensor,
    z_ref: torch.Tensor,
    drift: torch.Tensor,
    control: torch.Tensor,
    sigma_read: float,
    shot_coeff: float,
    prior_mode: PriorMode,
    prior_mean: torch.Tensor,
    fab_std: torch.Tensor,
    vi_cfg: dict,
    obs_rng: torch.Generator,
    vi_seed: int,
) -> dict[str, Any]:
    """Fit diagonal AND full-rank VI on one cell; return comparison record.

    `vi_seed` is used to construct *two* fresh generators seeded identically
    so both fits consume the SAME eps stream step-by-step. This is the
    paired-MC invariant needed to attribute any entropy/KL gap to the
    variational family rather than to MC noise.
    """
    z_true = z_ref + drift + control
    U_true = clements_unitary(mesh, z_true)
    I_clean = intensity_from_unitary(U_true, input_field)
    shot_var = shot_coeff * I_clean.clamp_min(0.0)
    sigma_obs_inst = torch.sqrt(sigma_read * sigma_read + shot_var)
    I_obs = I_clean + sigma_obs_inst * torch.randn(I_clean.shape, generator=obs_rng)

    noise = NoiseModel(
        intensity_sigma=torch.tensor(sigma_read, dtype=torch.float32),
        shot_coeff=torch.tensor(shot_coeff, dtype=torch.float32),
    )
    obs = JointObservation(intensity_mean=I_obs)
    cal = ClementsCalibrator(
        mesh=mesh,
        input_field=input_field,
        noise=noise,
        prior_mean_fab=prior_mean.clone(),
        prior_std_fab=fab_std,
    )
    prior = cal.physics_prior(prior_mode)
    tol = ELBOTolerance(
        rel_tol=vi_cfg["rel_tol"],
        patience_steps=vi_cfg["patience_steps"],
        min_steps=vi_cfg["min_steps"],
        max_steps=vi_cfg["max_steps"],
        smoothing=vi_cfg["smoothing"],
    )

    # ---- Diagonal fit (unchanged production path) ----
    vi_gen_diag = torch.Generator().manual_seed(vi_seed)
    post_diag = cal.fit_window(
        obs, prior, tol, lr=vi_cfg["lr"], n_mc=vi_cfg["n_mc"], vi_generator=vi_gen_diag
    )
    diag_diags = cal.posterior_diagnostics(post_diag)

    # ---- Full-rank fit (warm-started from diag optimum) ----
    #
    # Init with (μ_diag*, log σ_diag*, off_tril=0). At step 0, L = diag(σ_diag*),
    # so ELBO_full(0) = ELBO_diag*. The optimizer can ONLY move to higher ELBO
    # — any genuine correlation structure shows up as ΔELBO > 0 after training.
    # This makes the comparison monotone: `ELBO_full_final >= ELBO_diag_final` is
    # a soft invariant (modulo MC noise). Earlier cold-start init from the prior
    # failed that invariant in 6/12 (FAB) and 12/12 (NO_PRIOR) of F3's first
    # run — see run_provenance for the commit that documents the switch.
    d = mesh.n_params
    n_off = d * (d - 1) // 2
    init_mean_full = post_diag.mean.detach().clone()
    init_log_diag = post_diag.std.detach().clamp_min(1e-6).log().clone()
    init_off_tril = torch.zeros(n_off)

    # Full-rank refinement gets its own (n_mc, max_steps) budget, since 1540
    # off-tril params at n_mc=4 are underdetermined. Config keys default to
    # the diagonal values if not overridden.
    n_mc_full = int(vi_cfg.get("n_mc_full", vi_cfg["n_mc"]))
    max_steps_full = int(vi_cfg.get("max_steps_full", vi_cfg["max_steps"]))
    tol_full = ELBOTolerance(
        rel_tol=vi_cfg["rel_tol"],
        patience_steps=vi_cfg["patience_steps"],
        min_steps=vi_cfg["min_steps"],
        max_steps=max_steps_full,
        smoothing=vi_cfg["smoothing"],
    )

    vi_gen_full = torch.Generator().manual_seed(vi_seed)
    elbo_fn_full = build_fullrank_elbo_fn(
        mesh=mesh,
        input_field=input_field,
        noise=noise,
        obs=obs,
        prior_mean=prior.mean,
        prior_std=prior.std,
        n_mc=n_mc_full,
        vi_generator=vi_gen_full,
    )
    mean_full, L_full, report_full = fit_vi_full_rank(
        init_mean_full, init_log_diag, init_off_tril, elbo_fn_full, tol_full, lr=vi_cfg["lr"]
    )

    # ---- Diagnostics ----
    n_mzi = mesh.n_mzi
    H_theta_diag, H_theta_diag_pd = entropy_theta_diag(post_diag.std[:n_mzi])
    H_theta_full, H_theta_full_pd = entropy_theta_full_rank(L_full, n_mzi)

    # Full 56-dim entropies (for reference — not the primary metric).
    H_full_all = float(entropy_mvn(L_full).item())
    H_diag_all = float(
        (0.5 * d * math.log(2 * math.pi * math.e) + post_diag.std.log().sum()).item()
    )

    # Prior-to-posterior KL under each family (primary-metric KL per §1).
    kl_diag_prior = float(
        _kl_diag_gaussian(post_diag.mean, post_diag.std, prior.mean, prior.std).item()
    )
    kl_full_prior = float(
        kl_full_to_diag_prior(mean_full, L_full, prior.mean, prior.std).item()
    )

    # Symmetric KL between the two families (the "bias" F3 quantifies).
    # KL(q_diag || q_full) uses the solve_triangular path; KL(q_full || q_diag)
    # just projects Σ_full's row norms against diag(σ_q²).
    kl_diag_to_full_val = float(
        kl_diag_to_full(post_diag.mean, post_diag.std, mean_full, L_full).item()
    )
    kl_full_to_diag_val = float(
        kl_full_to_diag_q(mean_full, L_full, post_diag.mean, post_diag.std).item()
    )

    # Off-diagonal magnitude diagnostic — pure sanity: how much correlation
    # mass did the full-rank fit actually pick up? L_off²·sum / L_diag²·sum.
    tril_idx = torch.tril_indices(d, d, offset=-1, device=L_full.device)
    off = L_full[tril_idx[0], tril_idx[1]]
    diag_L = torch.diagonal(L_full).abs()
    off_rms = float(off.pow(2).mean().sqrt().item()) if off.numel() > 0 else 0.0
    diag_rms = float(diag_L.pow(2).mean().sqrt().item())
    off_to_diag_ratio = off_rms / max(diag_rms, 1e-12)

    # Residuals — both families should converge near z_true for tight priors.
    rms_resid_diag = float(torch.sqrt(torch.mean((post_diag.mean - z_true).pow(2))).item())
    rms_resid_full = float(torch.sqrt(torch.mean((mean_full - z_true).pow(2))).item())
    theta_resid_diag = (post_diag.mean - z_true)[:n_mzi]
    theta_resid_full = (mean_full - z_true)[:n_mzi]
    rms_resid_theta_diag = float(torch.sqrt(torch.mean(theta_resid_diag.pow(2))).item())
    rms_resid_theta_full = float(torch.sqrt(torch.mean(theta_resid_full.pow(2))).item())

    return {
        # Primary metric — PREREG §1.
        "entropy_theta_diag": H_theta_diag,
        "entropy_theta_full": H_theta_full,
        "entropy_theta_diag_per_dim": H_theta_diag_pd,
        "entropy_theta_full_per_dim": H_theta_full_pd,
        "delta_entropy_theta": H_theta_diag - H_theta_full,
        # Full 56-dim (reference).
        "entropy_all_diag": H_diag_all,
        "entropy_all_full": H_full_all,
        "delta_entropy_all": H_diag_all - H_full_all,
        # KL(q || prior) under each family.
        "kl_diag_to_prior": kl_diag_prior,
        "kl_full_to_prior": kl_full_prior,
        "delta_kl_to_prior": kl_diag_prior - kl_full_prior,
        # Cross-family symmetric KL (the diagonal-assumption bias).
        "kl_diag_to_full": kl_diag_to_full_val,
        "kl_full_to_diag": kl_full_to_diag_val,
        # Correlation-mass diagnostic.
        "off_tril_rms": off_rms,
        "diag_L_rms": diag_rms,
        "off_to_diag_ratio": off_to_diag_ratio,
        # Residuals.
        "rms_residual_diag": rms_resid_diag,
        "rms_residual_full": rms_resid_full,
        "rms_residual_theta_diag": rms_resid_theta_diag,
        "rms_residual_theta_full": rms_resid_theta_full,
        # Convergence.
        "converged_diag": bool(post_diag.convergence.converged),
        "converged_full": bool(report_full.converged),
        "steps_diag": int(post_diag.convergence.steps_taken),
        "steps_full": int(report_full.steps_taken),
        "final_elbo_diag": float(post_diag.convergence.final_elbo),
        "final_elbo_full": float(report_full.final_elbo),
        # Truth for offline coverage checks.
        "z_ref": z_ref.detach().tolist(),
        "z_true": z_true.detach().tolist(),
        "posterior_mean_diag": post_diag.mean.detach().tolist(),
        "posterior_std_diag": post_diag.std.detach().tolist(),
        "posterior_mean_full": mean_full.detach().tolist(),
    }


# -------------------- Main -----------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--seed-end", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.seed_start is not None:
        cfg["seeds"]["start"] = int(args.seed_start)
    if args.seed_end is not None:
        cfg["seeds"]["end"] = int(args.seed_end)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    n_modes = cfg["mesh"]["n_modes"]
    mesh = build_clements_mesh(n_modes)
    E_bank = torch.eye(n_modes, dtype=torch.complex64)
    input_mode = cfg["mesh"].get("input_field_mode", "eye")
    input_field = E_bank if input_mode == "eye" else E_bank[:, 0]

    run_prov = write_run_provenance(out_dir, args.config, cfg)
    print(
        f"run_provenance git={run_prov['git_sha']} "
        f"cfg_sha={run_prov['config_sha256'][:12]} "
        f"torch={run_prov['torch_version']}"
    )

    fab_std, fab_provenance = build_fab_std(mesh, cfg["prior"])
    prov_path = out_dir / "fab_std_provenance.json"
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(fab_provenance, f, indent=2)
    drift_std_vec = build_block_std(mesh, cfg["drift"])
    control_std_vec = build_block_std(mesh, cfg["control"])
    print(
        f"fab_std source={fab_provenance['source']} "
        f"θ_std={float(fab_std[0]):.4f} φ_std={float(fab_std[-1]):.4f} "
        f"n_mzi={mesh.n_mzi} wrote={prov_path}"
    )

    transition_names = cfg["transition_modes"]
    for seed in range(cfg["seeds"]["start"], cfg["seeds"]["end"] + 1):
        gen = torch.Generator().manual_seed(seed)
        z_ref = 0.3 * torch.randn(mesh.n_params, generator=gen)
        drift_traj = sample_drift_trajectory(
            drift_std=drift_std_vec,
            n_windows=cfg["drift"]["n_windows"],
            corr_length=cfg["drift"]["correlation_length"],
            rng=gen,
        )
        control_prime = int(cfg.get("rng", {}).get("control_prime", 7919))
        control_gen = torch.Generator().manual_seed(seed * control_prime)
        control_traj = sample_control_trajectory(
            control_std=control_std_vec,
            n_windows=cfg["drift"]["n_windows"],
            rng=control_gen,
        )

        records: list[dict[str, Any]] = []
        for snr_idx, snr_cfg in enumerate(cfg["noise"]["snr_conditions"]):
            m = float(snr_cfg["sigma_multiplier"])
            sigma_read = cfg["noise"]["intensity_sigma"] * m
            shot_coeff = cfg["noise"]["shot_coeff"] * m * m
            for transition_name in transition_names:
                transition = TransitionMode(transition_name)
                if transition is not TransitionMode.FROZEN:
                    raise ValueError(
                        "F3 is pre-registered as FROZEN only (§10.8). "
                        f"Got transition={transition_name}."
                    )
                for mode_name in cfg["prior_modes"]:
                    mode = PriorMode(mode_name)
                    for w in range(cfg["drift"]["n_windows"]):
                        rng_cfg = cfg.get("rng", {})
                        obs_prime = int(rng_cfg.get("obs_prime", 1000))
                        vi_prime_offset = int(rng_cfg.get("vi_prime_offset", 10_000_000))
                        vi_prime_seed = int(rng_cfg.get("vi_prime_seed", 10_000))
                        vi_prime_snr = int(rng_cfg.get("vi_prime_snr", 100))
                        obs_gen = torch.Generator().manual_seed(seed * obs_prime + w)
                        vi_seed = (
                            vi_prime_offset
                            + seed * vi_prime_seed
                            + snr_idx * vi_prime_snr
                            + w
                        )
                        rec = run_one_cell(
                            mesh=mesh,
                            input_field=input_field,
                            z_ref=z_ref,
                            drift=drift_traj[w],
                            control=control_traj[w],
                            sigma_read=sigma_read,
                            shot_coeff=shot_coeff,
                            prior_mode=mode,
                            prior_mean=z_ref,
                            fab_std=fab_std,
                            vi_cfg=cfg["vi"],
                            obs_rng=obs_gen,
                            vi_seed=vi_seed,
                        )
                        rec.update({
                            "seed": seed,
                            "mode": mode_name,
                            "transition": transition_name,
                            "snr_condition": snr_cfg["name"],
                            "window": w,
                        })
                        records.append(rec)
                        print(
                            f"seed={seed} mode={mode_name:>18} snr={snr_cfg['name']:>8} "
                            f"w={w:2d} "
                            f"Hθ_d={rec['entropy_theta_diag']:+6.2f} "
                            f"Hθ_f={rec['entropy_theta_full']:+6.2f} "
                            f"ΔHθ={rec['delta_entropy_theta']:+6.3f} "
                            f"KLdf={rec['kl_diag_to_full']:7.2f} "
                            f"KLfd={rec['kl_full_to_diag']:7.2f} "
                            f"off/diag={rec['off_to_diag_ratio']:.3f} "
                            f"conv=({rec['converged_diag']},{rec['converged_full']}) "
                            f"steps=({rec['steps_diag']},{rec['steps_full']})"
                        )

        out_path = out_dir / f"seed_{seed:03d}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

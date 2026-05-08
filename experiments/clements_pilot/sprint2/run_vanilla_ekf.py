"""Sprint 2 — Vanilla EKF baseline for FAB ablation.

Pre-prints reviewer-Issue #6 ("baselines aren't strong enough"). The
ridge / MLP output correctors only attack the *output* of the network;
they don't perform hidden-state inference. A more challenging baseline
is to perform Kalman / EKF state-space inference *without* the FAB
physics prior — same posterior-mean Bayesian step, same closed-loop
control law, but with a generic isotropic prior of MM moment-matched
or NO weakly-informative scale.

This isolates two contributions:
  - "is hidden-state inference necessary?" (FAB vs ridge/MLP, already
    answered in §2.4)
  - "is the FAB prior necessary on top of state-space inference?"
    (FAB-VI vs EKF-MM-prior; this script answers it)

Implementation note: the canonical FAB pipeline already uses VI with
mean-field Gaussian posterior; an EKF on the same observation model
with the MM prior produces a closed-form posterior at every window.
Both share input fields, drift trajectories and observation seeds,
isolating the prior contribution.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from experiments.clements_pilot.run import (  # noqa: E402
    build_block_std,
    build_fab_std,
    load_config,
    sample_control_trajectory,
    sample_drift_trajectory,
)
from src.calibrator import (  # noqa: E402
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)
from src.calibrator.clements import ClementsMesh  # noqa: E402


def jacobian_intensity(
    mesh: ClementsMesh,
    z: torch.Tensor,
    input_field: torch.Tensor,
) -> torch.Tensor:
    """Forward-mode Jacobian of |U(z) E_in|^2 wrt z.

    Returns J of shape (intensity_dim, z_dim).
    """
    z = z.detach().clone().requires_grad_(True)
    U = clements_unitary(mesh, z)
    I = intensity_from_unitary(U, input_field)
    flat_I = I.flatten()
    n_out = flat_I.numel()
    J = torch.zeros(n_out, z.numel())
    for k in range(n_out):
        grad = torch.autograd.grad(flat_I[k], z, retain_graph=(k < n_out - 1))[0]
        J[k] = grad.detach().flatten()
    return J


def ekf_update(
    z_pred: torch.Tensor,
    P_pred: torch.Tensor,
    y: torch.Tensor,
    sigma_obs: torch.Tensor,
    mesh: ClementsMesh,
    input_field: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-shot EKF measurement update at z_pred.

    Linearises h around z_pred, computes Kalman gain, returns posterior
    mean and covariance. R is diagonal in observation space.
    """
    J = jacobian_intensity(mesh, z_pred, input_field)
    U = clements_unitary(mesh, z_pred)
    I_pred = intensity_from_unitary(U, input_field).detach().flatten()
    R = torch.diag(sigma_obs.flatten() ** 2)
    S = J @ P_pred @ J.T + R
    K_gain = P_pred @ J.T @ torch.linalg.inv(S)
    innovation = y.flatten() - I_pred
    z_post = z_pred + K_gain @ innovation
    P_post = (torch.eye(P_pred.shape[0]) - K_gain @ J) @ P_pred
    return z_post, P_post


def run_ekf_cell(
    *,
    mesh: ClementsMesh,
    input_field: torch.Tensor,
    z_ref: torch.Tensor,
    drift: torch.Tensor,
    control: torch.Tensor,
    sigma_read: float,
    shot_coeff: float,
    prior_std: torch.Tensor,
    rho_drift: float,
    n_windows: int,
    obs_seed: int,
) -> list[dict]:
    """Run vanilla EKF over n_windows. Drift / control / obs all canonical."""
    n_z = z_ref.numel()
    z_post = z_ref.clone()
    P_post = torch.diag(prior_std ** 2)

    records = []
    for w in range(n_windows):
        # --- Predict ---
        # Linear AR(1) state model: z_{w+1} = ρ (z_w - z_ref) + z_ref + ξ
        z_pred = rho_drift * (z_post - z_ref) + z_ref
        process_var = (1 - rho_drift ** 2) * prior_std ** 2
        P_pred = (rho_drift ** 2) * P_post + torch.diag(process_var)

        # --- Generate ground-truth observation ---
        z_true = z_ref + drift[w] + control[w]
        U = clements_unitary(mesh, z_true)
        I_clean = intensity_from_unitary(U, input_field)
        shot_var = shot_coeff * I_clean.clamp_min(0.0)
        sigma_obs = torch.sqrt(sigma_read * sigma_read + shot_var)
        rng = torch.Generator().manual_seed(obs_seed + w)
        I_obs = I_clean + sigma_obs * torch.randn(I_clean.shape, generator=rng)

        # --- Update ---
        z_post, P_post = ekf_update(
            z_pred, P_pred, I_obs, sigma_obs, mesh, input_field
        )

        residual = (z_post - z_true).detach()
        rms_residual = float(torch.sqrt(torch.mean(residual.pow(2))).item())
        records.append({
            "window": w,
            "rms_residual": rms_residual,
            "posterior_mean": z_post.detach().tolist(),
            "posterior_std": torch.sqrt(torch.diag(P_post)).detach().tolist(),
            "z_true": z_true.detach().tolist(),
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-seeds", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=10900)
    parser.add_argument("--n-windows", type=int, default=50)
    parser.add_argument("--prior-mode", choices=["mm", "no"], default="mm",
                        help="EKF prior: mm = moment-matched isotropic, "
                             "no = weakly informative (4× FAB RMS).")
    parser.add_argument("--snr-name", default="hi_snr")
    args = parser.parse_args()

    cfg = load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)

    mesh = build_clements_mesh(cfg["mesh"]["n_modes"])
    fab_std, _fab_prov = build_fab_std(mesh, cfg["prior"])
    drift_std = build_block_std(mesh, cfg["drift"])
    control_std = build_block_std(mesh, cfg["control"])

    # Build EKF prior std according to mode.
    if args.prior_mode == "mm":
        # MM = single isotropic σ matched to RMS of FAB.
        rms_fab = float(torch.sqrt(torch.mean(fab_std ** 2)))
        ekf_prior_std = torch.full_like(fab_std, rms_fab)
    elif args.prior_mode == "no":
        rms_fab = float(torch.sqrt(torch.mean(fab_std ** 2)))
        ekf_prior_std = torch.full_like(fab_std, 4.0 * rms_fab)
    else:
        raise ValueError(args.prior_mode)

    rho_drift = math.exp(-1.0 / cfg["drift"]["correlation_length"])

    snr = next(s for s in cfg["noise"]["snr_conditions"] if s["name"] == args.snr_name)
    sigma_read = float(cfg["noise"]["intensity_sigma"]) * snr["sigma_multiplier"]
    shot_coeff = float(cfg["noise"]["shot_coeff"]) * snr["sigma_multiplier"] ** 2

    n_modes = cfg["mesh"]["n_modes"]
    z_ref_gen = torch.Generator().manual_seed(0)
    z_ref = 0.3 * torch.randn(mesh.n_params, generator=z_ref_gen)
    input_field = torch.eye(n_modes)

    out_records = []
    for seed_idx in range(args.n_seeds):
        seed = args.seed_start + seed_idx
        rng = torch.Generator().manual_seed(seed)
        drift = sample_drift_trajectory(
            drift_std, args.n_windows,
            cfg["drift"]["correlation_length"], rng
        )
        control = sample_control_trajectory(control_std, args.n_windows, rng)
        obs_seed = seed * cfg["rng"]["obs_prime"]

        windows = run_ekf_cell(
            mesh=mesh,
            input_field=input_field,
            z_ref=z_ref,
            drift=drift,
            control=control,
            sigma_read=sigma_read,
            shot_coeff=shot_coeff,
            prior_std=ekf_prior_std,
            rho_drift=rho_drift,
            n_windows=args.n_windows,
            obs_seed=obs_seed,
        )
        out_records.append({
            "seed": seed,
            "prior_mode": f"ekf_{args.prior_mode}",
            "windows": windows,
        })

    out_path = args.out / "trajectories.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "method": "vanilla_ekf",
            "prior_mode": args.prior_mode,
            "n_seeds": args.n_seeds,
            "n_windows": args.n_windows,
            "snr": args.snr_name,
            "records": out_records,
        }, f, indent=2)
    print(f"Wrote {out_path} ({len(out_records)} EKF runs).")


if __name__ == "__main__":
    main()

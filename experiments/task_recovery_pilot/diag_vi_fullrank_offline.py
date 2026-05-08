"""Offline full-rank q ablation on a single K-scan window.

Tests whether mean-field Gaussian is the variational-family bottleneck
that's biasing the §2.3 posterior. Reuses the same (z_true, I_obs) as
the K-scan production run at (seed 0, K=1, w=20), then:

  A. diagonal VI (baseline, n_mc=4)          — reproduce current bias
  B. full-rank VI, cold-start                 — isolate family effect
  C. full-rank VI, warm-start from (A)        — production recipe

Readout: rms(q.mean − z_true) after each variant. If B or C drops the
rms substantially, mean-field is the bottleneck. If they match (A),
the posterior bias is structural (probe geometry / prior centering),
not the q family.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.calibrator import (
    ClementsCalibrator,
    ELBOTolerance,
    JointObservation,
    clements_unitary,
    intensity_from_unitary,
)
from src.calibrator.clements import build_clements_mesh
from src.calibrator.full_rank import fit_vi_full_rank, kl_full_to_diag_prior
from src.likelihood.joint import NoiseModel, joint_log_likelihood
from src.priors.modes import PriorMode


def regenerate_I_obs(mesh, z_true, sigma_read, shot_coeff, seed, obs_prime, w):
    input_field = torch.eye(mesh.n_modes, dtype=torch.complex64)
    U = clements_unitary(mesh, z_true)
    I_clean = intensity_from_unitary(U, input_field)
    shot_var = shot_coeff * I_clean.clamp_min(0.0)
    sigma_obs = torch.sqrt(sigma_read * sigma_read + shot_var)
    obs_gen = torch.Generator().manual_seed(int(seed) * int(obs_prime) + int(w))
    return I_clean + sigma_obs * torch.randn(I_clean.shape, generator=obs_gen)


def build_fullrank_elbo_fn(*, mesh, input_field, noise, obs, prior_mean, prior_std, n_mc, vi_generator):
    def elbo_fn(q_mean, q_L):
        d = q_mean.shape[0]
        eps = torch.randn((n_mc, d), device=q_mean.device, dtype=q_mean.dtype, generator=vi_generator)
        lls = []
        for i in range(n_mc):
            z = q_mean + q_L @ eps[i]
            U = clements_unitary(mesh, z)
            pred_intensity = intensity_from_unitary(U, input_field)
            ll = joint_log_likelihood(
                obs, predicted_label_logits=None,
                predicted_intensity=pred_intensity,
                predicted_probe=None, noise=noise,
            )
            lls.append(ll.total)
        ell = torch.stack(lls).mean()
        kl = kl_full_to_diag_prior(q_mean, q_L, prior_mean, prior_std)
        return ell - kl
    return elbo_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path,
                    default=Path("outputs/task_recovery_hybrid_kscan/seed_000_K001.json"))
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--n-mc", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--obs-prime", type=int, default=1000)
    ap.add_argument("--vi-prime-offset", type=int, default=10_000_000)
    ap.add_argument("--vi-prime-seed", type=int, default=10_000)
    ap.add_argument("--sigma-read", type=float, default=0.02)
    ap.add_argument("--shot-coeff", type=float, default=4.0e-3)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--rel-tol", type=float, default=1.0e-3)
    ap.add_argument("--patience-steps", type=int, default=10)
    ap.add_argument("--min-steps", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--max-steps-full", type=int, default=1500)
    ap.add_argument("--smoothing", type=int, default=50)
    ap.add_argument("--n-modes", type=int, default=16)
    args = ap.parse_args()

    with open(args.records, "r", encoding="utf-8") as f:
        recs = json.load(f)
    rec = next(r for r in recs if int(r["window"]) == args.window)

    mesh = build_clements_mesh(args.n_modes)
    n_mzi = mesh.n_mzi
    fab_std = torch.zeros(mesh.n_params, dtype=torch.float32)
    fab_std[:n_mzi] = 0.09525849611812576
    fab_std[n_mzi:] = 1.8138
    z_ref = torch.tensor(recs[0]["z_ref"], dtype=torch.float32)
    z_true = torch.tensor(rec["z_true"], dtype=torch.float32)
    recorded_rms = float(rec["rms_residual"])

    sigma_read = torch.tensor(args.sigma_read, dtype=torch.float32)
    shot_coeff = torch.tensor(args.shot_coeff, dtype=torch.float32)
    I_obs = regenerate_I_obs(mesh, z_true, sigma_read, shot_coeff,
                             args.seed, args.obs_prime, args.window)
    input_field = torch.eye(mesh.n_modes, dtype=torch.complex64)
    noise = NoiseModel(intensity_sigma=sigma_read, shot_coeff=shot_coeff)
    obs = JointObservation(intensity_mean=I_obs)

    results: list[dict] = []

    # ---- A. Diagonal baseline ----
    cal = ClementsCalibrator(
        mesh=mesh, input_field=input_field, noise=noise,
        prior_mean_fab=z_ref.clone(), prior_std_fab=fab_std.clone(),
    )
    prior = cal.physics_prior(PriorMode("fabrication_scale"))
    tol = ELBOTolerance(rel_tol=args.rel_tol, patience_steps=args.patience_steps,
                       min_steps=args.min_steps, max_steps=args.max_steps,
                       smoothing=args.smoothing)
    vi_seed = args.vi_prime_offset + args.seed * args.vi_prime_seed + args.window
    t0 = time.time()
    vi_gen = torch.Generator().manual_seed(vi_seed)
    post_diag = cal.fit_window(obs, prior, tol, lr=args.lr, n_mc=args.n_mc, vi_generator=vi_gen)
    t_diag = time.time() - t0
    r = post_diag.mean.detach() - z_true
    rms_diag = float(r.pow(2).mean().sqrt().item())
    results.append({"variant": "A_diagonal", "wall_s": t_diag, "rms": rms_diag,
                    "norm": float(r.norm().item()),
                    "sigma_avg": float(post_diag.std.mean().item())})
    print(f"[A] diagonal        wall={t_diag:6.1f}s  rms={rms_diag:.4f}  σ̄={float(post_diag.std.mean()):.4f}")

    # ---- B. Full-rank cold-start ----
    d = mesh.n_params
    n_off = d * (d - 1) // 2
    init_mean_cold = prior.mean.detach().clone()
    init_log_diag_cold = prior.std.detach().clamp_min(1e-6).log().clone()
    init_off_tril_cold = torch.zeros(n_off, dtype=init_mean_cold.dtype)
    tol_full = ELBOTolerance(rel_tol=args.rel_tol, patience_steps=args.patience_steps,
                             min_steps=args.min_steps, max_steps=args.max_steps_full,
                             smoothing=args.smoothing)
    vi_gen_B = torch.Generator().manual_seed(vi_seed)
    elbo_fn_B = build_fullrank_elbo_fn(
        mesh=mesh, input_field=input_field, noise=noise, obs=obs,
        prior_mean=prior.mean, prior_std=prior.std, n_mc=args.n_mc,
        vi_generator=vi_gen_B,
    )
    t0 = time.time()
    mean_B, L_B, rep_B = fit_vi_full_rank(
        init_mean_cold, init_log_diag_cold, init_off_tril_cold,
        elbo_fn_B, tol_full, lr=args.lr,
    )
    t_B = time.time() - t0
    r = mean_B.detach() - z_true
    rms_B = float(r.pow(2).mean().sqrt().item())
    sigma_B = L_B.pow(2).sum(-1).clamp_min(0.0).sqrt()
    results.append({"variant": "B_fullrank_cold", "wall_s": t_B, "rms": rms_B,
                    "norm": float(r.norm().item()),
                    "sigma_avg": float(sigma_B.mean().item()),
                    "steps": rep_B.steps_taken, "final_elbo": rep_B.final_elbo})
    print(f"[B] fullrank cold   wall={t_B:6.1f}s  rms={rms_B:.4f}  σ̄={float(sigma_B.mean()):.4f}  steps={rep_B.steps_taken}")

    # ---- C. Full-rank warm-start from A ----
    init_mean_warm = post_diag.mean.detach().clone()
    init_log_diag_warm = post_diag.std.detach().clamp_min(1e-6).log().clone()
    init_off_tril_warm = torch.zeros(n_off, dtype=init_mean_warm.dtype)
    vi_gen_C = torch.Generator().manual_seed(vi_seed)
    elbo_fn_C = build_fullrank_elbo_fn(
        mesh=mesh, input_field=input_field, noise=noise, obs=obs,
        prior_mean=prior.mean, prior_std=prior.std, n_mc=args.n_mc,
        vi_generator=vi_gen_C,
    )
    t0 = time.time()
    mean_C, L_C, rep_C = fit_vi_full_rank(
        init_mean_warm, init_log_diag_warm, init_off_tril_warm,
        elbo_fn_C, tol_full, lr=args.lr,
    )
    t_C = time.time() - t0
    r = mean_C.detach() - z_true
    rms_C = float(r.pow(2).mean().sqrt().item())
    sigma_C = L_C.pow(2).sum(-1).clamp_min(0.0).sqrt()
    results.append({"variant": "C_fullrank_warm", "wall_s": t_C, "rms": rms_C,
                    "norm": float(r.norm().item()),
                    "sigma_avg": float(sigma_C.mean().item()),
                    "steps": rep_C.steps_taken, "final_elbo": rep_C.final_elbo})
    print(f"[C] fullrank warm   wall={t_C:6.1f}s  rms={rms_C:.4f}  σ̄={float(sigma_C.mean()):.4f}  steps={rep_C.steps_taken}")

    print(f"\nrecorded_rms at w={args.window}: {recorded_rms:.4f}")
    out_path = args.records.parent / f"diag_vi_fullrank_offline_w{args.window:03d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"window": args.window, "recorded_rms": recorded_rms,
                   "results": results}, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

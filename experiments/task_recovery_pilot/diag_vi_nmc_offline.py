"""Offline VI ablation: how much does posterior bias drop with larger n_mc?

Replays a single window from outputs/task_recovery_hybrid_kscan/seed_000_K001.json
with FROZEN prior (z_ref + fab_std), regenerating I_obs deterministically.
Runs VI with n_mc ∈ {4, 16, 64, 256} on the same observation, compares the
posterior mean to z_true.

Decisive signal:
  - if rms(z_hat - z_true) drops monotonically with n_mc → MC noise is
    the dominant bias source → fix is to bump n_mc
  - if rms is flat across n_mc → mean-field family is the bottleneck →
    fix is full-rank q or adaptive probes (old project's path)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.calibrator import ClementsCalibrator, JointObservation, ELBOTolerance
from src.calibrator.clements import build_clements_mesh
from src.likelihood.joint import NoiseModel
from src.priors.modes import PriorMode


def regenerate_I_obs(mesh, z_true, sigma_read, shot_coeff, seed, obs_prime, w):
    from src.calibrator.clements import clements_unitary, intensity_from_unitary
    input_field = torch.eye(mesh.n_modes, dtype=torch.complex64)
    U = clements_unitary(mesh, z_true)
    I_clean = intensity_from_unitary(U, input_field)
    shot_var = shot_coeff * I_clean.clamp_min(0.0)
    sigma_obs = torch.sqrt(sigma_read * sigma_read + shot_var)
    obs_gen = torch.Generator().manual_seed(int(seed) * int(obs_prime) + int(w))
    I_obs = I_clean + sigma_obs * torch.randn(I_clean.shape, generator=obs_gen)
    return I_obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path,
                    default=Path("outputs/task_recovery_hybrid_kscan/seed_000_K001.json"))
    ap.add_argument("--windows", type=int, nargs="+", default=[10, 20, 28])
    ap.add_argument("--n-mc-list", type=int, nargs="+", default=[4, 16, 64, 256])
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
    ap.add_argument("--smoothing", type=int, default=50)
    ap.add_argument("--n-modes", type=int, default=16)
    args = ap.parse_args()

    with open(args.records, "r", encoding="utf-8") as f:
        recs = json.load(f)
    by_w = {int(r["window"]): r for r in recs}

    mesh = build_clements_mesh(args.n_modes)
    n_mzi = mesh.n_mzi
    fab_std = torch.zeros(mesh.n_params, dtype=torch.float32)
    fab_std[:n_mzi] = 0.09525849611812576
    fab_std[n_mzi:] = 1.8138
    z_ref = torch.tensor(recs[0]["z_ref"], dtype=torch.float32)

    sigma_read = torch.tensor(args.sigma_read, dtype=torch.float32)
    shot_coeff = torch.tensor(args.shot_coeff, dtype=torch.float32)

    print(f"=== offline VI n_mc ablation, FROZEN prior, single-window ===")
    print(f"records: {args.records}")
    print(f"{'w':>3} {'n_mc':>5} {'steps':>6} {'wall_s':>7} "
          f"{'rms(post−true)':>15} {'||post−true||':>13} {'σ_post_avg':>11} {'recorded_rms':>13}")
    out: list[dict] = []
    for w in args.windows:
        rec = by_w[w]
        z_true = torch.tensor(rec["z_true"], dtype=torch.float32)
        recorded_rms = float(rec["rms_residual"])
        I_obs = regenerate_I_obs(
            mesh, z_true, sigma_read, shot_coeff, args.seed, args.obs_prime, w
        )
        for n_mc in args.n_mc_list:
            cal = ClementsCalibrator(
                mesh=mesh,
                input_field=torch.eye(mesh.n_modes, dtype=torch.complex64),
                noise=NoiseModel(intensity_sigma=sigma_read, shot_coeff=shot_coeff),
                prior_mean_fab=z_ref.clone(),
                prior_std_fab=fab_std.clone(),
            )
            prior = cal.physics_prior(PriorMode("fabrication_scale"))
            tol = ELBOTolerance(
                rel_tol=args.rel_tol,
                patience_steps=args.patience_steps,
                min_steps=args.min_steps,
                max_steps=args.max_steps,
                smoothing=args.smoothing,
            )
            vi_seed = args.vi_prime_offset + args.seed * args.vi_prime_seed + w
            vi_gen = torch.Generator().manual_seed(vi_seed)
            t0 = time.time()
            post = cal.fit_window(
                JointObservation(intensity_mean=I_obs),
                prior, tol, lr=args.lr, n_mc=n_mc, vi_generator=vi_gen,
            )
            wall = time.time() - t0
            r = post.mean.detach() - z_true
            rms = float(r.pow(2).mean().sqrt().item())
            norm = float(r.norm().item())
            sigp = float(post.std.detach().mean().item())
            steps = int(post.convergence.steps) if hasattr(post.convergence, "steps") else -1
            print(f"{w:>3} {n_mc:>5} {steps:>6} {wall:>7.1f} "
                  f"{rms:>15.4f} {norm:>13.3f} {sigp:>11.4f} {recorded_rms:>13.4f}")
            out.append({"w": w, "n_mc": n_mc, "steps": steps, "wall_s": wall,
                        "rms": rms, "norm": norm, "sigp_avg": sigp,
                        "recorded_rms": recorded_rms})
    out_path = args.records.parent / "diag_vi_nmc_offline.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

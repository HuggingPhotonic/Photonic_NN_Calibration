"""Offline VI init-sensitivity test on a single K-scan window.

Decisive diagnostic: we've ruled out variational family (full-rank didn't
help), MC noise (n_mc 4→16 flat), measurement geometry (3 probe banks
all within ±11% at K=16), relay (FROZEN≈PR), controller (bypass=oracle).

Hypothesis under test: the ~0.44 col-space rms is the ELBO's local-optimum
closest to prior.mean (= z_ref), NOT the global argmax. If VI initialized
at z_true stays there with a BETTER ELBO, fix = multi-start / warm-start.
If it drifts back or has worse ELBO, the ELBO's preferred optimum genuinely
sits ~0.44 off z_true — the bias is in the objective, not the optimizer.

Three inits, identity probes, diagonal q, n_mc=4, same vi_gen seed:
  E1. init_mean = prior.mean   (= z_ref)                  — reproduce baseline
  E2. init_mean = z_true                                  — basin-at-truth test
  E3. init_mean = (prior.mean + z_true) / 2               — basin-width probe

Readout: (rms, σ̄, final_elbo) for each. Cross-reference:
  rms(E2) << rms(E1) AND final_elbo(E2) > final_elbo(E1)  → better basin at truth; use multi-start
  rms(E2) ≈ rms(E1) AND final_elbo(E2) ≈ final_elbo(E1)  → two equi-good basins; ELBO ridge problem
  rms(E2) → rms(E1) AND final_elbo(E2) < final_elbo(E1)  → E1's basin is the global argmax; fix likelihood/prior
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from src.calibrator import ELBOTolerance, JointObservation, clements_unitary
from src.calibrator.base import _kl_diag_gaussian
from src.calibrator.clements import build_clements_mesh, intensity_from_unitary
from src.inference.vi import fit_vi
from src.likelihood.joint import NoiseModel, joint_log_likelihood
from src.priors.modes import PriorMode, build_prior_spec


def regenerate_I_obs(mesh, z_true, sigma_read, shot_coeff, seed, obs_prime, w):
    input_field = torch.eye(mesh.n_modes, dtype=torch.complex64)
    U = clements_unitary(mesh, z_true)
    I_clean = intensity_from_unitary(U, input_field)
    shot_var = shot_coeff * I_clean.clamp_min(0.0)
    sigma_obs = torch.sqrt(sigma_read * sigma_read + shot_var)
    gen = torch.Generator().manual_seed(int(seed) * int(obs_prime) + int(w))
    return I_clean + sigma_obs * torch.randn(I_clean.shape, generator=gen)


def build_elbo_fn(*, mesh, input_field, noise, obs, prior_mean, prior_std, n_mc, vi_generator):
    def elbo_fn(q_mean, q_std):
        d = q_mean.shape[0]
        eps = torch.randn((n_mc, d), dtype=q_mean.dtype, generator=vi_generator)
        lls = []
        for i in range(n_mc):
            z = q_mean + q_std * eps[i]
            U = clements_unitary(mesh, z)
            pred = intensity_from_unitary(U, input_field)
            ll = joint_log_likelihood(
                obs, predicted_label_logits=None, predicted_intensity=pred,
                predicted_probe=None, noise=noise,
            )
            lls.append(ll.total)
        return torch.stack(lls).mean() - _kl_diag_gaussian(q_mean, q_std, prior_mean, prior_std)
    return elbo_fn


def run_variant(*, label, init_mean, mesh, input_field, noise, obs, prior, args, vi_seed):
    init_log_std = torch.full_like(prior.std, math.log(0.1))
    tol = ELBOTolerance(
        rel_tol=args.rel_tol, patience_steps=args.patience_steps,
        min_steps=args.min_steps, max_steps=args.max_steps,
        smoothing=args.smoothing,
    )
    vi_gen = torch.Generator().manual_seed(vi_seed)
    elbo_fn = build_elbo_fn(
        mesh=mesh, input_field=input_field, noise=noise, obs=obs,
        prior_mean=prior.mean, prior_std=prior.std,
        n_mc=args.n_mc, vi_generator=vi_gen,
    )
    t0 = time.time()
    mean, std, report = fit_vi(init_mean.clone(), init_log_std, elbo_fn, tol, lr=args.lr)
    wall = time.time() - t0
    return {
        "variant": label,
        "wall_s": wall,
        "init_rms_vs_true": float((init_mean - args.z_true).pow(2).mean().sqrt().item()),
        "post_rms_vs_true": float((mean.detach() - args.z_true).pow(2).mean().sqrt().item()),
        "post_rms_vs_init": float((mean.detach() - init_mean).pow(2).mean().sqrt().item()),
        "sigma_avg": float(std.mean().item()),
        "steps": report.steps_taken,
        "converged": report.converged,
        "final_elbo": report.final_elbo,
    }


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
    args.z_true = z_true  # passed into run_variant readout
    recorded_rms = float(rec["rms_residual"])

    sigma_read = torch.tensor(args.sigma_read, dtype=torch.float32)
    shot_coeff = torch.tensor(args.shot_coeff, dtype=torch.float32)
    I_obs = regenerate_I_obs(mesh, z_true, sigma_read, shot_coeff,
                             args.seed, args.obs_prime, args.window)
    input_field = torch.eye(mesh.n_modes, dtype=torch.complex64)
    noise = NoiseModel(intensity_sigma=sigma_read, shot_coeff=shot_coeff)
    obs = JointObservation(intensity_mean=I_obs)
    prior = build_prior_spec(fab_std, mode=PriorMode.FABRICATION_SCALE, mean=z_ref.clone())
    vi_seed = args.vi_prime_offset + args.seed * args.vi_prime_seed + args.window

    inits = {
        "E1_at_prior_mean": prior.mean.clone(),
        "E2_at_z_true":     z_true.clone(),
        "E3_midpoint":      0.5 * (prior.mean + z_true),
    }

    print(f"=== VI init-sensitivity, w={args.window}, recorded_rms={recorded_rms:.4f} ===")
    print(f"{'variant':<20} {'wall':>7} {'init→true':>10} "
          f"{'post→true':>10} {'post→init':>10} {'σ̄':>7} "
          f"{'final_elbo':>12} {'steps':>6}")

    results = []
    for label, init_mean in inits.items():
        r = run_variant(
            label=label, init_mean=init_mean,
            mesh=mesh, input_field=input_field, noise=noise, obs=obs,
            prior=prior, args=args, vi_seed=vi_seed,
        )
        print(f"{label:<20} {r['wall_s']:>7.1f} {r['init_rms_vs_true']:>10.4f} "
              f"{r['post_rms_vs_true']:>10.4f} {r['post_rms_vs_init']:>10.4f} "
              f"{r['sigma_avg']:>7.4f} {r['final_elbo']:>12.1f} {r['steps']:>6}")
        results.append(r)

    out_path = args.records.parent / f"diag_vi_init_sensitivity_offline_w{args.window:03d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"window": args.window, "recorded_rms": recorded_rms,
                   "results": results}, f, indent=2)
    print(f"\nwrote {out_path}")

    by_label = {r["variant"]: r for r in results}
    e1, e2 = by_label["E1_at_prior_mean"], by_label["E2_at_z_true"]
    delo = e2["final_elbo"] - e1["final_elbo"]
    drms = e2["post_rms_vs_true"] - e1["post_rms_vs_true"]
    print(f"\nE2 vs E1: Δelbo={delo:+.1f}   Δrms_vs_true={drms:+.4f}")
    if e2["post_rms_vs_true"] < 0.5 * e1["post_rms_vs_true"] and delo > 0:
        verdict = "BETTER BASIN AT TRUTH — E1 is a spurious local optimum; use multi-start"
    elif abs(drms) < 0.05 and abs(delo) < max(1.0, 0.001 * abs(e1["final_elbo"])):
        verdict = "TWO EQUI-GOOD BASINS — likelihood has an ELBO ridge; reformulate objective"
    elif e2["post_rms_vs_true"] > 0.75 * e1["post_rms_vs_true"] and delo < 0:
        verdict = "E1 BASIN IS GLOBAL — ELBO genuinely prefers z_ref-side solution; fix prior/likelihood"
    else:
        verdict = "MIXED — inspect by eye"
    print(f"verdict: {verdict}")


if __name__ == "__main__":
    main()

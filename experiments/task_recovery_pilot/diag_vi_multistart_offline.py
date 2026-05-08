"""Offline multi-start VI: does random init close the 0.44→0.25 basin trap?

Follow-up to diag_vi_init_sensitivity_offline which established:
  E1 init_mean = prior.mean          → rms=0.442, ELBO=323.7
  E2 init_mean = z_true               → rms=0.247, ELBO=337.3 (ΔELBO=+13.6)
  E3 init_mean = (prior.mean+z_true)/2 → rms=0.274, ELBO=336.1

The question now: do RANDOM perturbation starts — which in production we can
actually do without knowing z_true — find the E2 basin often enough to make
multi-start production-viable?

Strategy
--------
N=10 random starts, init_mean = prior.mean + perturb_scale · fab_std · randn(d).
Same vi_gen seed across starts (isolates basin effect from MC noise).
Per-start deterministic perturb seed = multistart_seed + i * 31.

Readout per start: (rms vs true, σ̄, final ELBO, steps, converged).
Summary: best-ELBO winner, landing fraction in E2 basin
         (rms ≤ basin_rms_thresh AND final_elbo ≥ basin_elbo_thresh).

Decision rule
-------------
  landing_frac ≥ 0.30  → multi-start production-ready (pick best ELBO of N)
  0.10 ≤ frac < 0.30   → marginal; may need scale scan or larger N
  frac < 0.10          → random init insufficient; need smarter init
                         (e.g., last-window posterior sample + scale)
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from experiments.task_recovery_pilot.run import build_input_field
from src.calibrator import ELBOTolerance, JointObservation, clements_unitary
from src.calibrator.base import _kl_diag_gaussian
from src.calibrator.clements import build_clements_mesh, intensity_from_unitary
from src.inference.vi import fit_vi
from src.likelihood.joint import NoiseModel, joint_log_likelihood
from src.priors.modes import PriorMode, build_prior_spec


def regenerate_I_obs(mesh, z_true, sigma_read, shot_coeff, seed, obs_prime, w, input_field):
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


def run_start(*, start_id, init_mean, mesh, input_field, noise, obs, prior,
              args, vi_seed):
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
        "start_id": start_id,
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
    ap.add_argument("--n-starts", type=int, default=10)
    ap.add_argument("--perturb-scale", type=float, default=1.0,
                    help="init_mean = prior.mean + perturb_scale · fab_std · randn(d)")
    ap.add_argument("--multistart-seed", type=int, default=7919)
    ap.add_argument("--basin-rms-thresh", type=float, default=0.30,
                    help="rms ≤ this AND elbo ≥ basin_elbo_thresh = 'landed in E2 basin'")
    ap.add_argument("--basin-elbo-thresh", type=float, default=330.0)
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
    ap.add_argument("--probe-bank", type=str, default="identity",
                    choices=["identity", "anchor_46", "adjacent_46",
                             "identity_46", "random_46"])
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
    args.z_true = z_true
    recorded_rms = float(rec["rms_residual"])

    sigma_read = torch.tensor(args.sigma_read, dtype=torch.float32)
    shot_coeff = torch.tensor(args.shot_coeff, dtype=torch.float32)
    input_field = build_input_field(args.n_modes, args.probe_bank)
    I_obs = regenerate_I_obs(mesh, z_true, sigma_read, shot_coeff,
                             args.seed, args.obs_prime, args.window, input_field)
    print(f"probe_bank={args.probe_bank}  n_probes={input_field.shape[1]}")
    noise = NoiseModel(intensity_sigma=sigma_read, shot_coeff=shot_coeff)
    obs = JointObservation(intensity_mean=I_obs)
    prior = build_prior_spec(fab_std, mode=PriorMode.FABRICATION_SCALE, mean=z_ref.clone())
    vi_seed = args.vi_prime_offset + args.seed * args.vi_prime_seed + args.window

    # ---- Anchor: E1 at prior.mean (reference baseline, NOT counted in "random starts") ----
    print(f"=== multi-start VI, w={args.window}, recorded_rms={recorded_rms:.4f} ===")
    print(f"fab_std per-param avg (via √mean(var)): "
          f"{float(fab_std.pow(2).mean().sqrt()):.4f} rad")
    print(f"||z_true-z_ref|| per-param rms: "
          f"{float((z_true-z_ref).pow(2).mean().sqrt()):.4f} rad")
    print(f"perturb_scale={args.perturb_scale}  n_starts={args.n_starts}  "
          f"basin_rms≤{args.basin_rms_thresh}  basin_elbo≥{args.basin_elbo_thresh}")
    print()
    header = (f"{'id':>3} {'scale':>6} {'wall':>6} {'init→true':>10} "
              f"{'post→true':>10} {'post→init':>10} {'σ̄':>7} "
              f"{'elbo':>9} {'steps':>6} {'basin?':>7}")
    print(header)

    # Anchor start (id=-1): init = prior.mean exactly (E1 reproduction).
    anchor = run_start(
        start_id=-1, init_mean=prior.mean.clone(), mesh=mesh,
        input_field=input_field, noise=noise, obs=obs,
        prior=prior, args=args, vi_seed=vi_seed,
    )
    anchor["in_basin"] = (anchor["post_rms_vs_true"] <= args.basin_rms_thresh
                         and anchor["final_elbo"] >= args.basin_elbo_thresh)
    print(f"{-1:>3} {0.0:>6.2f} {anchor['wall_s']:>6.1f} "
          f"{anchor['init_rms_vs_true']:>10.4f} {anchor['post_rms_vs_true']:>10.4f} "
          f"{anchor['post_rms_vs_init']:>10.4f} {anchor['sigma_avg']:>7.4f} "
          f"{anchor['final_elbo']:>9.1f} {anchor['steps']:>6} "
          f"{'YES' if anchor['in_basin'] else 'no':>7}")

    # N random starts
    results = [anchor]
    for i in range(args.n_starts):
        pert_gen = torch.Generator().manual_seed(args.multistart_seed + i * 31)
        perturbation = args.perturb_scale * fab_std * torch.randn(
            mesh.n_params, generator=pert_gen
        )
        init_mean = prior.mean.clone() + perturbation
        r = run_start(
            start_id=i, init_mean=init_mean, mesh=mesh,
            input_field=input_field, noise=noise, obs=obs,
            prior=prior, args=args, vi_seed=vi_seed,
        )
        r["perturb_scale"] = args.perturb_scale
        r["in_basin"] = (r["post_rms_vs_true"] <= args.basin_rms_thresh
                        and r["final_elbo"] >= args.basin_elbo_thresh)
        print(f"{i:>3} {args.perturb_scale:>6.2f} {r['wall_s']:>6.1f} "
              f"{r['init_rms_vs_true']:>10.4f} {r['post_rms_vs_true']:>10.4f} "
              f"{r['post_rms_vs_init']:>10.4f} {r['sigma_avg']:>7.4f} "
              f"{r['final_elbo']:>9.1f} {r['steps']:>6} "
              f"{'YES' if r['in_basin'] else 'no':>7}")
        results.append(r)

    # ---- Summary ----
    random_starts = [r for r in results if r["start_id"] >= 0]
    n_landed = sum(1 for r in random_starts if r["in_basin"])
    landing_frac = n_landed / max(len(random_starts), 1)

    post_rms_all = [r["post_rms_vs_true"] for r in random_starts]
    elbo_all = [r["final_elbo"] for r in random_starts]
    best_by_elbo = max(random_starts, key=lambda r: r["final_elbo"])

    print(f"\n--- summary over {len(random_starts)} random starts (perturb={args.perturb_scale}×fab_std) ---")
    print(f"landing in E2 basin (rms≤{args.basin_rms_thresh}, ELBO≥{args.basin_elbo_thresh}): "
          f"{n_landed}/{len(random_starts)} = {landing_frac*100:.0f}%")
    print(f"rms min/median/max : {min(post_rms_all):.4f} / "
          f"{statistics.median(post_rms_all):.4f} / {max(post_rms_all):.4f}")
    print(f"ELBO min/median/max: {min(elbo_all):.1f} / "
          f"{statistics.median(elbo_all):.1f} / {max(elbo_all):.1f}")
    print(f"best-by-ELBO start id={best_by_elbo['start_id']}  "
          f"rms={best_by_elbo['post_rms_vs_true']:.4f}  "
          f"ELBO={best_by_elbo['final_elbo']:.1f}  σ̄={best_by_elbo['sigma_avg']:.4f}")
    print(f"anchor (prior.mean) rms={anchor['post_rms_vs_true']:.4f}  "
          f"ELBO={anchor['final_elbo']:.1f}  basin={'YES' if anchor['in_basin'] else 'no'}")

    # Decision
    if landing_frac >= 0.30:
        verdict = ("PRODUCTION-READY — multi-start at perturb_scale=%.2f×fab_std "
                   "lands in E2 basin ≥30%% of the time. Pick best-ELBO of N "
                   "restarts per window." % args.perturb_scale)
    elif landing_frac >= 0.10:
        verdict = ("MARGINAL — landing_frac in [0.10, 0.30). May need larger "
                   "perturb_scale, more starts, or smarter init strategy.")
    else:
        verdict = ("RANDOM INIT INEFFECTIVE at perturb=%.2f×fab_std. "
                   "E2 basin not reliably reachable from random perturbations; "
                   "needs informed init (posterior sample, drift prediction, etc.)."
                   % args.perturb_scale)

    # Best-ELBO gain vs anchor
    delta_rms = best_by_elbo["post_rms_vs_true"] - anchor["post_rms_vs_true"]
    delta_elbo = best_by_elbo["final_elbo"] - anchor["final_elbo"]
    print(f"\nbest-ELBO vs anchor: Δrms={delta_rms:+.4f}   Δelbo={delta_elbo:+.1f}")
    print(f"verdict: {verdict}")

    out = {
        "window": args.window,
        "recorded_rms": recorded_rms,
        "perturb_scale": args.perturb_scale,
        "n_starts": args.n_starts,
        "multistart_seed": args.multistart_seed,
        "basin_rms_thresh": args.basin_rms_thresh,
        "basin_elbo_thresh": args.basin_elbo_thresh,
        "landing_fraction": landing_frac,
        "anchor": anchor,
        "random_starts": random_starts,
        "best_by_elbo_start_id": best_by_elbo["start_id"],
        "delta_rms_best_vs_anchor": delta_rms,
        "delta_elbo_best_vs_anchor": delta_elbo,
        "verdict": verdict,
    }
    out_path = args.records.parent / f"diag_vi_multistart_offline_w{args.window:03d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

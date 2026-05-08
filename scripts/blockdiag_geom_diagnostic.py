"""Posterior-geometry diagnostic for meanfield vs blockdiag VI.

Runs ONE fit_window under both families at a target (seed, window) using
the observations already logged by the production runs, and reports:
  - marginal std ratio σ_BD / σ_MF (overall, θ-only, φ-only)
  - per-column max |off-diagonal correlation|
  - |μ_BD − μ_MF|_max

We reconstruct the VI observation by replaying the same RNG stream the
pipeline uses (vi_prime_offset + seed * vi_prime_seed + window), then
call cal.fit_window on the I_obs recorded in the run's seed JSON is not
feasible (it isn't stored), so we regenerate z_true from the seed_NNN
JSON (`z_true` is stored per window) and forward it through the mesh
with the same anchor-46 probe intensities plus the same obs-noise RNG.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.calibrator import (
    ClementsCalibrator,
    ELBOTolerance,
    JointObservation,
    build_clements_mesh,
    batched_probe_intensity,
    clements_unitary,
    intensity_from_unitary,
)
from src.likelihood.joint import NoiseModel
from src.priors.modes import PriorMode
from experiments.task_recovery_pilot.run import build_input_field, build_fab_std


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--mf-seed-json", type=Path, required=True,
                   help="Existing meanfield seed_NNN.json with z_true logged per window.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--window", type=int, default=5)
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Load logged z_true and prior-relevant state from the MF run.
    with open(args.mf_seed_json, "r", encoding="utf-8") as f:
        recs = json.load(f)
    rec = recs[args.window]
    assert rec.get("window") == args.window, f"window mismatch: {rec.get('window')} vs {args.window}"
    z_true = torch.tensor(rec["z_true"], dtype=torch.float32)
    # Load z_ref and effective prior from window 0 (same z_ref across windows).
    z_ref = torch.tensor(recs[0]["z_ref"], dtype=torch.float32)

    n_modes = int(cfg["mesh"]["n_modes"])
    mesh = build_clements_mesh(n_modes)
    probe_bank = str(cfg.get("probes", {}).get("bank", "identity"))
    input_field = build_input_field(n_modes, probe_bank)

    sigma_read = float(cfg["noise"]["intensity_sigma"])
    shot_coeff = float(cfg["noise"]["shot_coeff"])
    # Match run.py's obs seeding: obs_gen = seed * obs_prime + window.
    rng_cfg = cfg.get("rng", {})
    obs_prime = int(rng_cfg.get("obs_prime", 1000))
    obs_gen = torch.Generator().manual_seed(args.seed * obs_prime + args.window)

    U_true = clements_unitary(mesh, z_true)
    # run.py treats anchor/identity the same: input_field is (n_modes, K)
    # complex64 and we use intensity_from_unitary → |U E|².
    I_clean = intensity_from_unitary(U_true, input_field)
    noise_sigma = (sigma_read ** 2 + shot_coeff * I_clean.clamp_min(0.0)).sqrt()
    noisy = I_clean + noise_sigma * torch.randn(I_clean.shape, generator=obs_gen)
    obs_kwargs = dict(intensity_mean=noisy)

    # Prior at this window. For simplicity use fab prior (window 0 prior);
    # the question is about geometry not absolute accuracy, so the specific
    # prior std doesn't matter much for the diagnostic (all we want is σ
    # ratios and off-diag correlations relative to matched conditions).
    fab_std, _ = build_fab_std(mesh, cfg["prior"])
    cal = ClementsCalibrator(
        mesh=mesh,
        input_field=input_field,
        noise=NoiseModel(
            intensity_sigma=torch.tensor(sigma_read, dtype=torch.float32),
            shot_coeff=torch.tensor(shot_coeff, dtype=torch.float32),
        ),
        prior_mean_fab=z_ref.clone(),
        prior_std_fab=fab_std.clone(),
    )
    prior = cal.physics_prior(PriorMode(cfg["prior"]["mode"]))

    vi_cfg = cfg["vi"]
    tol = ELBOTolerance(
        rel_tol=vi_cfg["rel_tol"],
        patience_steps=vi_cfg["patience_steps"],
        min_steps=vi_cfg["min_steps"],
        max_steps=vi_cfg["max_steps"],
        smoothing=vi_cfg["smoothing"],
    )
    vi_prime_offset = int(rng_cfg.get("vi_prime_offset", 10_000_000))
    vi_prime_seed_mult = int(rng_cfg.get("vi_prime_seed", 10_000))
    vi_seed = vi_prime_offset + args.seed * vi_prime_seed_mult + args.window

    print(f"\n=== seed={args.seed} window={args.window} ===")
    gen_mf = torch.Generator().manual_seed(vi_seed)
    post_mf = cal.fit_window(
        JointObservation(**obs_kwargs), prior, tol,
        lr=vi_cfg["lr"], n_mc=vi_cfg["n_mc"], vi_generator=gen_mf,
        vi_family="meanfield",
    )
    print(f"MF: conv={post_mf.convergence.converged} steps={post_mf.convergence.steps_taken} ELBO={post_mf.convergence.final_elbo:.2f}")

    gen_bd = torch.Generator().manual_seed(vi_seed)
    post_bd = cal.fit_window(
        JointObservation(**obs_kwargs), prior, tol,
        lr=vi_cfg["lr"], n_mc=vi_cfg["n_mc"], vi_generator=gen_bd,
        vi_family="blockdiag",
    )
    print(f"BD: conv={post_bd.convergence.converged} steps={post_bd.convergence.steps_taken} ELBO={post_bd.convergence.final_elbo:.2f}")

    mf_std = post_mf.std
    bd_std = post_bd.std
    ratio = (bd_std / mf_std.clamp_min(1e-12)).numpy()
    n_mzi = mesh.n_mzi
    print(f"σ_BD/σ_MF (all 240): mean={ratio.mean():.3f} min={ratio.min():.3f} max={ratio.max():.3f}")
    print(f"   θ-only (120): mean={ratio[:n_mzi].mean():.3f} min={ratio[:n_mzi].min():.3f} max={ratio[:n_mzi].max():.3f}")
    print(f"   φ-only (120): mean={ratio[n_mzi:].mean():.3f} min={ratio[n_mzi:].min():.3f} max={ratio[n_mzi:].max():.3f}")

    max_corrs = []
    for b, L in enumerate(post_bd.block_chol):
        Sigma = L @ L.T
        dstd = Sigma.diag().clamp_min(1e-12).sqrt()
        Corr = Sigma / (dstd[:, None] * dstd[None, :])
        mask = ~torch.eye(L.shape[0], dtype=torch.bool)
        max_corrs.append(float(Corr[mask].abs().max()))
    print("max |off-diag corr| per column block:")
    for b, mc in enumerate(max_corrs):
        print(f"  col{b:2d} (d={post_bd.block_chol[b].shape[0]}): {mc:.3f}")
    print(f"global max |off-diag corr|: {max(max_corrs):.3f}")

    rms_dmu = float((post_bd.mean - post_mf.mean).abs().max())
    print(f"||μ_BD - μ_MF||_max = {rms_dmu:.4f}")
    print(f"rms(μ_MF - z_true) = {float(torch.sqrt((post_mf.mean - z_true).pow(2).mean())):.4f}")
    print(f"rms(μ_BD - z_true) = {float(torch.sqrt((post_bd.mean - z_true).pow(2).mean())):.4f}")


if __name__ == "__main__":
    main()

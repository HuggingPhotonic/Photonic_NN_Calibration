"""Mini VI calibration under the Haar probe basis at seed 0, window 0.

Context
-------
``diagnostic_probe_basis_rank`` showed that swapping the identity probe
basis for a Haar-unitary basis lifts ``rank(J)`` at ``z_ref`` from 43
(identity, 2N-gauge) to 93 (Haar, N-gauge), well above the rank-60
trigger the caller set. The rank test alone is the decisive evidence
for the probe-basis question, but the caller asked for one confirming
VI run to make sure the rank bump also translates into a posterior
that moves toward ``z_true`` in the drift direction.

What this script does
---------------------
- loads seed_000.json to get ``z_ref`` and ``z_true`` for window 0.
- generates ``I_obs`` at ``z_true`` under each basis in turn using the
  same heteroscedastic noise model as ``run.py`` (read + shot on the
  clean intensity), with a deterministic per-basis seed.
- fits VI (fabrication prior, diag-Gaussian q, identical elbo code
  path as ``ClementsCalibrator.fit_window`` where applicable, but
  reimplemented here because the VI code path is wired to the
  identity-probe intensity in ``ClementsCalibrator`` — we must
  inject a Haar forward without touching the baseline calibrator).
- reports:
  * rms(μ_post − z_true) in rad
  * drift-absorption component d = (μ − z_true)·(z_ref − z_true) /
    |z_ref − z_true|²   (0 = fully absorbed, 1 = posterior at z_ref)
  * final ELBO
  * rank(J at μ_post) under the eval basis

Nothing in ``run.py`` is touched; the baseline records remain
authoritative for the identity run. This is purely a one-window
sanity probe attached to the rank test.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import yaml

from src.calibrator.clements import (
    build_clements_mesh,
    clements_unitary,
)
from src.calibrator.observation.probe_basis import (
    haar_unitary_basis,
    hadamard_basis,
    identity_basis,
    make_intensity_forward,
)
from experiments.task_recovery_pilot.diagnostic_laplace import build_fab_std_tensor


def gen_I_obs(
    *,
    mesh,
    z_true: torch.Tensor,
    basis: torch.Tensor,
    sigma_read: float,
    shot_coeff: float,
    seed: int,
) -> torch.Tensor:
    """Heteroscedastic measurement under an arbitrary basis."""
    with torch.no_grad():
        fwd = make_intensity_forward(lambda z: clements_unitary(mesh, z), basis)
        I_clean = fwd(z_true)  # flat (K*N,)
        shot_var = shot_coeff * I_clean.clamp_min(0.0)
        sigma = torch.sqrt(
            torch.full_like(I_clean, sigma_read * sigma_read) + shot_var
        )
        gen = torch.Generator().manual_seed(seed)
        I_obs = I_clean + sigma * torch.randn(I_clean.shape, generator=gen)
    return I_obs


def fit_mini_vi(
    *,
    mesh,
    basis: torch.Tensor,
    I_obs_flat: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
    sigma_read: float,
    shot_coeff: float,
    init_std: float = 0.1,
    lr: float = 5e-3,
    n_mc: int = 4,
    max_steps: int = 3000,
    min_steps: int = 300,
    rel_tol: float = 1e-3,
    patience: int = 10,
    smoothing: int = 50,
    vi_seed: int = 0,
    device: str = "cpu",
):
    """Reproduces `ClementsCalibrator.fit_window` ELBO semantics for a
    generic probe basis. Returns (mu, std, final_elbo, n_steps).
    """
    fwd = make_intensity_forward(lambda z: clements_unitary(mesh, z), basis)
    prior_mean_d = prior_mean.to(device)
    prior_std_d = prior_std.to(device)

    q_mean = prior_mean_d.clone().detach()
    q_log_std = torch.full_like(prior_std_d, math.log(init_std))
    q_mean.requires_grad_(True)
    q_log_std.requires_grad_(True)

    # Likelihood uses observed intensity for the shot term (matches VI baseline).
    read_var = I_obs_flat.new_full(I_obs_flat.shape, sigma_read * sigma_read)
    shot_var = shot_coeff * I_obs_flat.clamp_min(0.0)
    sigma_obs = (read_var + shot_var).sqrt().clamp_min(1e-12)
    log_sigma_sum = sigma_obs.log().sum()

    opt = torch.optim.Adam([q_mean, q_log_std], lr=lr)
    vi_gen = torch.Generator().manual_seed(vi_seed)

    def elbo_step() -> torch.Tensor:
        q_std = q_log_std.exp()
        eps = torch.randn(
            (n_mc,) + q_mean.shape, generator=vi_gen, dtype=q_mean.dtype
        )
        lls = []
        for i in range(n_mc):
            z = q_mean + q_std * eps[i]
            pred = fwd(z)
            ll = (-0.5 * ((I_obs_flat - pred) / sigma_obs).pow(2)).sum() - log_sigma_sum
            lls.append(ll)
        ell = torch.stack(lls).mean()
        # KL(q || p), diag Gaussian, closed form
        kl = (
            torch.log(prior_std_d / q_std)
            + (q_std.pow(2) + (q_mean - prior_mean_d).pow(2)) / (2 * prior_std_d.pow(2))
            - 0.5
        ).sum()
        return ell - kl

    elbo_hist: list[float] = []
    best_elbo = -float("inf")
    patience_ctr = 0
    n_steps = 0
    for step in range(max_steps):
        opt.zero_grad()
        elbo = elbo_step()
        loss = -elbo
        loss.backward()
        opt.step()
        elbo_hist.append(float(elbo.item()))
        n_steps = step + 1
        if n_steps < min_steps or n_steps < smoothing + 1:
            continue
        recent = elbo_hist[-smoothing:]
        mean_recent = sum(recent) / len(recent)
        if mean_recent > best_elbo * (1 + rel_tol if best_elbo > 0 else 1 - rel_tol):
            best_elbo = mean_recent
            patience_ctr = 0
        else:
            patience_ctr += 1
        if patience_ctr >= patience:
            break

    return q_mean.detach(), q_log_std.exp().detach(), float(elbo_hist[-1]), n_steps


def drift_absorption(mu_post: torch.Tensor, z_ref: torch.Tensor, z_true: torch.Tensor) -> float:
    """d = (μ − z_true) · (z_ref − z_true) / |z_ref − z_true|²."""
    dref = (z_ref - z_true).to(mu_post.dtype)
    num = torch.dot(mu_post - z_true.to(mu_post.dtype), dref).item()
    den = torch.dot(dref, dref).item()
    return num / max(den, 1e-12)


def rank_at(mu: torch.Tensor, mesh, basis: torch.Tensor) -> int:
    fwd = make_intensity_forward(lambda z: clements_unitary(mesh, z), basis)
    zr = mu.clone().to(torch.float64).requires_grad_(True)
    J = torch.autograd.functional.jacobian(lambda zz: fwd(zz).to(torch.float64), zr)
    sigma = torch.linalg.svdvals(J)
    sigma_max = float(sigma[0].item())
    return int((sigma > sigma_max * 1e-6).sum().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/task_recovery_pilot/config_clements_mnist_smoke.yaml"),
    )
    ap.add_argument(
        "--baseline-json",
        type=Path,
        default=Path("outputs/task_recovery_pilot_smoke/seed_000.json"),
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--basis-seed", type=int, default=20260420)
    ap.add_argument("--obs-seed-offset", type=int, default=777)
    ap.add_argument("--out-dir", default="outputs/method_probe_basis")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    def say(msg: str = ""):
        print(msg)
        log_lines.append(msg)

    cfg = yaml.safe_load(open(args.config))
    n_modes = int(cfg["mesh"]["n_modes"])
    mesh = build_clements_mesh(n_modes)
    sigma_read = float(cfg["noise"]["intensity_sigma"])
    shot_coeff = float(cfg["noise"]["shot_coeff"])
    obs_prime = int(cfg["rng"]["obs_prime"])
    fab_std = build_fab_std_tensor(mesh, cfg["prior"])

    baseline = json.load(open(args.baseline_json))
    wrec = baseline[args.window]
    assert wrec["seed"] == args.seed and wrec["window"] == args.window
    z_ref = torch.tensor(wrec["z_ref"], dtype=torch.float32)
    z_true = torch.tensor(wrec["z_true"], dtype=torch.float32)
    mu_vi_baseline = torch.tensor(wrec["posterior_mean"], dtype=torch.float32)

    # Fair comparison values from the baseline JSON (identity basis).
    baseline_rms = (mu_vi_baseline - z_true).pow(2).mean().sqrt().item()
    baseline_drift = drift_absorption(mu_vi_baseline, z_ref, z_true)

    say(f"=== mini-VI under alternative probe bases ===")
    say(f"seed={args.seed}  window={args.window}")
    say(f"|z_ref − z_true| rms = {(z_ref - z_true).pow(2).mean().sqrt().item():.4f}")
    say(f"Baseline VI (identity basis, from seed_000.json):")
    say(f"  rms(μ_VI − z_true)       = {baseline_rms:.4f}")
    say(f"  drift absorption d       = {baseline_drift:.4f}  (1=posterior at z_ref)")
    say(f"  final_elbo (identity VI) = {wrec.get('final_elbo', float('nan')):.2f}")
    say("")

    g_basis = torch.Generator().manual_seed(args.basis_seed)
    bases = [
        ("identity (recomputed)", identity_basis(n_modes)),
        ("Haar K=N", haar_unitary_basis(n_modes, g_basis)),
        ("Hadamard K=N", hadamard_basis(n_modes)),
        ("Haar K=2N",
         torch.cat([haar_unitary_basis(n_modes, g_basis), haar_unitary_basis(n_modes, g_basis)], dim=0)),
    ]

    records = []
    for (label, basis) in bases:
        say(f"--- basis: {label} ---")
        obs_seed = args.seed * obs_prime + args.window + args.obs_seed_offset
        I_obs = gen_I_obs(
            mesh=mesh,
            z_true=z_true,
            basis=basis,
            sigma_read=sigma_read,
            shot_coeff=shot_coeff,
            seed=obs_seed,
        )
        t0 = time.time()
        mu, std, elbo, n_steps = fit_mini_vi(
            mesh=mesh,
            basis=basis,
            I_obs_flat=I_obs,
            prior_mean=z_ref,
            prior_std=fab_std,
            sigma_read=sigma_read,
            shot_coeff=shot_coeff,
            init_std=0.1,
            lr=float(cfg["vi"]["lr"]),
            n_mc=int(cfg["vi"]["n_mc"]),
            max_steps=int(cfg["vi"]["max_steps"]),
            min_steps=int(cfg["vi"]["min_steps"]),
            rel_tol=float(cfg["vi"]["rel_tol"]),
            patience=int(cfg["vi"]["patience_steps"]),
            smoothing=int(cfg["vi"]["smoothing"]),
            vi_seed=args.seed * 10007 + args.window * 1009,
        )
        dt = time.time() - t0

        rms = (mu - z_true).pow(2).mean().sqrt().item()
        drift = drift_absorption(mu, z_ref, z_true)
        rank_at_mu = rank_at(mu, mesh, basis)

        say(f"  I_obs dim = {I_obs.shape[0]}   steps = {n_steps}   dt = {dt:.1f}s")
        say(f"  rms(μ − z_true)        = {rms:.4f}   (baseline VI {baseline_rms:.4f})")
        say(f"  drift absorption d     = {drift:.4f}   (baseline {baseline_drift:.4f})")
        say(f"  final ELBO             = {elbo:.2f}   (baseline {wrec.get('final_elbo', float('nan')):.2f})")
        say(f"  rank(J) at μ_post      = {rank_at_mu}/240")
        say("")

        records.append({
            "basis": label,
            "K": int(basis.shape[0]),
            "meas_dim": int(I_obs.shape[0]),
            "n_steps": int(n_steps),
            "dt_s": float(dt),
            "rms_mu_minus_z_true": float(rms),
            "drift_absorption": float(drift),
            "final_elbo": float(elbo),
            "rank_at_mu": int(rank_at_mu),
            "baseline_rms": float(baseline_rms),
            "baseline_drift": float(baseline_drift),
            "baseline_final_elbo_identity_from_json": float(wrec.get("final_elbo", float("nan"))),
        })

    say("=== summary ===")
    say("| basis | meas | rms(μ−z_true) | drift d | rank(J@μ) | ΔELBO vs base | verdict |")
    say("|---|---|---|---|---|---|---|")
    for r in records:
        d_elbo = r["final_elbo"] - r["baseline_final_elbo_identity_from_json"]
        rms_imp = baseline_rms - r["rms_mu_minus_z_true"]
        verdict = ("rms ↓" if rms_imp > 0.01 else ("rms ~" if abs(rms_imp) < 0.01 else "rms ↑"))
        drift_imp = baseline_drift - r["drift_absorption"]
        if drift_imp > 0.05:
            verdict += ", drift ↓ (more absorbed)"
        elif drift_imp < -0.05:
            verdict += ", drift ↑ (less absorbed)"
        else:
            verdict += ", drift ~"
        say(f"| {r['basis']} | {r['meas_dim']} | {r['rms_mu_minus_z_true']:.3f} | "
            f"{r['drift_absorption']:.3f} | {r['rank_at_mu']}/240 | {d_elbo:+.1f} | {verdict} |")

    (out_dir / "mini_vi.log").write_text("\n".join(log_lines))
    (out_dir / "mini_vi_records.json").write_text(json.dumps({
        "seed": args.seed,
        "window": args.window,
        "records": records,
    }, indent=2))
    say(f"(wrote {out_dir/'mini_vi.log'} and {out_dir/'mini_vi_records.json'})")


if __name__ == "__main__":
    main()

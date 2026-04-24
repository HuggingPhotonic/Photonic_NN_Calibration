"""Stage 1b parameter-space recovery diagnostic.

VI-only (no refinement eval) to answer: does posterior.mean move toward
z_drifted in parameter space? If yes, the existing MPJPE-gate is mis-framed
(see analysis 2026-04-24): z_ref is trivially at MPJPE-minimum of the
pristine model, so 'uncal=z_ref' always beats 'oracle=z_drifted' on a
drift-free simulation — this is not a calibrator failure.

Metrics saved per (eps, seed):
  - ||μ_post - z_ref||    (movement from prior mean; already in main log)
  - ||μ_post - z_drifted|| (residual to truth; primary recovery metric)
  - recovery fraction η   = 1 - ||μ-z_drifted||² / ||z_ref-z_drifted||²
                           (0 = no movement, 1 = perfect recovery, >0 is good)
  - cosine(μ-z_ref, z_drifted-z_ref)   (direction alignment)

Also dumps the full tensors to npz so downstream benchmarks (oracle-match,
drift-compensation) can be computed without re-running VI.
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

WORKTREE = Path("/Users/fans/code/.claude/worktrees/clean-methodology")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from src.calibrator.base import ELBOTolerance  # noqa: E402
from src.priors.modes import PriorMode  # noqa: E402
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

from stage1b_single_window import sample_ar1_one_step, load_probe_batch  # noqa: E402


def _block_stats(v_mzi: torch.Tensor, v_nl: torch.Tensor) -> dict:
    return {
        "mzi_rms": float(v_mzi.pow(2).mean().sqrt().item()),
        "nl_rms": float(v_nl.pow(2).mean().sqrt().item()),
        "mzi_l2": float(v_mzi.norm().item()),
        "nl_l2": float(v_nl.norm().item()),
    }


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na = a.norm()
    nb = b.norm()
    if na <= 1e-30 or nb <= 1e-30:
        return 0.0
    return float((a.dot(b) / (na * nb)).item())


def run_one(
    *,
    model, spec, z_ref, n_mzi,
    seed, eps_scale,
    probe_batch, drift_sigma_mzi, drift_sigma_nl, rho_mzi, rho_nl,
    obs_noise_sigma, vi_steps, lr, save_dir, device,
) -> dict:
    rng = np.random.default_rng(seed)

    z_drifted = sample_ar1_one_step(
        z_ref,
        n_mzi=n_mzi,
        sigma_drift_mzi=drift_sigma_mzi,
        sigma_drift_nl=drift_sigma_nl,
        rho_mzi=rho_mzi,
        rho_nl=rho_nl,
        eps_scale=eps_scale,
        rng=rng,
    )
    pose_input = load_probe_batch(action_num=1, batch_size=probe_batch, seed=seed + 1).to(device)
    with torch.no_grad():
        pose_target_clean = pin_motion_flat_forward(model, z_drifted, pose_input, spec)
    noise = obs_noise_sigma * torch.randn_like(pose_target_clean)
    pose_target = (pose_target_clean + noise).detach()

    noise_model = PoseNoiseModel(sigma_j=torch.full((20,), obs_noise_sigma, dtype=torch.float64))
    cal = PINMotionCalibrator(
        model=model, spec=spec, noise=noise_model, z_ref=z_ref,
        sigma_mzi=0.05, sigma_nl=0.05, init_log_std_offset=-1.0,
    )
    prior = cal.physics_prior(PriorMode.FABRICATION_SCALE)
    obs = MotionObservation(pose_input=pose_input, pose_target=pose_target).as_joint()
    tol = ELBOTolerance(
        rel_tol=1e-4, patience_steps=20,
        min_steps=max(vi_steps // 4, 100), max_steps=vi_steps, smoothing=10,
    )
    t_vi = time.time()
    posterior = cal.fit_window(obs, prior, tol, lr=lr, n_mc=1, verbose_every=200)
    t_vi = time.time() - t_vi

    mu = posterior.mean.detach().to(torch.float64)
    sigma = posterior.std.detach().to(torch.float64)
    z_r = z_ref.detach().to(torch.float64)
    z_d = z_drifted.detach().to(torch.float64)

    d_drift = z_d - z_r          # true drift vector
    d_post = mu - z_r            # how far VI moved from prior mean
    resid = mu - z_d             # residual to truth

    # Per-block recovery metrics.
    out = {
        "seed": seed,
        "eps_scale": eps_scale,
        "vi_seconds": t_vi,
        "vi_steps": posterior.convergence.steps_taken,
        "vi_converged": bool(posterior.convergence.converged),
        "vi_reason": posterior.convergence.reason,
        "drift": _block_stats(d_drift[:n_mzi], d_drift[n_mzi:]),
        "post_move": _block_stats(d_post[:n_mzi], d_post[n_mzi:]),
        "residual": _block_stats(resid[:n_mzi], resid[n_mzi:]),
        "cos_mzi": _cos(d_post[:n_mzi], d_drift[:n_mzi]),
        "cos_nl": _cos(d_post[n_mzi:], d_drift[n_mzi:]),
        "eta_mzi": 1.0 - float(
            (resid[:n_mzi].pow(2).sum() / d_drift[:n_mzi].pow(2).sum().clamp_min(1e-30)).item()
        ),
        "eta_nl": 1.0 - float(
            (resid[n_mzi:].pow(2).sum() / d_drift[n_mzi:].pow(2).sum().clamp_min(1e-30)).item()
        ),
        "posterior_kl_q_p": cal.posterior_diagnostics(posterior)["kl_q_p"],
    }

    # Full tensors for downstream re-computation.
    npz_path = save_dir / f"paramrec_eps{eps_scale:g}_seed{seed}.npz"
    np.savez(
        npz_path,
        mu=mu.cpu().numpy(),
        sigma=sigma.cpu().numpy(),
        z_ref=z_r.cpu().numpy(),
        z_drifted=z_d.cpu().numpy(),
        pose_input=pose_input.cpu().numpy(),
        pose_target=pose_target.cpu().numpy(),
        n_mzi=np.array(n_mzi, dtype=np.int64),
    )
    out["npz_path"] = str(npz_path)

    print(
        f"[paramrec] eps={eps_scale} seed={seed} "
        f"drift_mzi={out['drift']['mzi_rms']:.5f} nl={out['drift']['nl_rms']:.5f} "
        f"move_mzi={out['post_move']['mzi_rms']:.5f} nl={out['post_move']['nl_rms']:.5f}"
    )
    print(
        f"[paramrec]   residual_mzi={out['residual']['mzi_rms']:.5f} "
        f"nl={out['residual']['nl_rms']:.5f}  "
        f"eta_mzi={out['eta_mzi']:+.3f} eta_nl={out['eta_nl']:+.3f}  "
        f"cos_mzi={out['cos_mzi']:+.3f} cos_nl={out['cos_nl']:+.3f}"
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[10835])
    ap.add_argument("--eps-scales", type=float, nargs="+", default=[1.0, 5.0, 20.0])
    ap.add_argument("--probe-batch", type=int, default=16)
    ap.add_argument("--drift-sigma-mzi", type=float, default=0.05)
    ap.add_argument("--drift-sigma-nl", type=float, default=0.05)
    ap.add_argument("--rho-mzi", type=float, default=0.9917)
    ap.add_argument("--rho-nl", type=float, default=0.9048)
    ap.add_argument("--obs-noise-sigma", type=float, default=0.01)
    ap.add_argument("--vi-steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    t_all = time.time()
    model = load_yan_motion_model(action_num=args.action, device=args.device)
    spec = build_pin_motion_spec(model)
    z_ref = pin_motion_pack(model, spec).to(args.device)
    n_mzi = spec.n_mzi
    print(f"[paramrec] spec: {spec}")

    save_dir = WORKTREE / "logs" / "pin_motion_pilot" / "paramrec"
    save_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for eps_scale in args.eps_scales:
        for seed in args.seeds:
            row = run_one(
                model=model, spec=spec, z_ref=z_ref, n_mzi=n_mzi,
                seed=seed, eps_scale=eps_scale,
                probe_batch=args.probe_batch,
                drift_sigma_mzi=args.drift_sigma_mzi,
                drift_sigma_nl=args.drift_sigma_nl,
                rho_mzi=args.rho_mzi, rho_nl=args.rho_nl,
                obs_noise_sigma=args.obs_noise_sigma,
                vi_steps=args.vi_steps, lr=args.lr,
                save_dir=save_dir, device=args.device,
            )
            rows.append(row)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = save_dir / f"paramrec_summary_{stamp}.json"
    with open(out_path, "w") as fh:
        json.dump({"rows": rows, "wall_seconds": time.time() - t_all}, fh, indent=2)

    print("\n[paramrec] === SUMMARY ===")
    print(f"{'eps':>5} {'seed':>6} {'dr_mzi':>8} {'res_mzi':>8} {'eta_mzi':>8} {'cos_mzi':>8} "
          f"{'dr_nl':>8} {'res_nl':>8} {'eta_nl':>8} {'cos_nl':>8}")
    for r in rows:
        print(
            f"{r['eps_scale']:>5.1f} {r['seed']:>6d} "
            f"{r['drift']['mzi_rms']:>8.5f} {r['residual']['mzi_rms']:>8.5f} "
            f"{r['eta_mzi']:>+8.3f} {r['cos_mzi']:>+8.3f} "
            f"{r['drift']['nl_rms']:>8.5f} {r['residual']['nl_rms']:>8.5f} "
            f"{r['eta_nl']:>+8.3f} {r['cos_nl']:>+8.3f}"
        )
    print(f"[paramrec] report: {out_path}")
    print(f"[paramrec] wall: {time.time() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

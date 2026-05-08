"""Measure principal angles between V_probe and V_motion at z_ref.

Panel-formal claim (bottleneck_panel_review_2026-04-26.md §4):
    angle(V_probe(z_ref), V_motion(z_ref)) >> 0
This script computes both subspaces empirically and reports the spectrum of
principal angles.

V_probe(z_ref):
    Stack J_i = ∂h(z, x_probe_i)/∂z |_{z=z_ref} for i in probe batch.
    SVD → top-k right singular vectors at τ=0.95 cumulative energy.

V_motion(z_ref):
    For each motion seed s_0, compute g_s = ∂MPJPE(R(z, s_0), GT)/∂z |_{z=z_ref}.
    Stack across seeds → SVD → top-k right singular vectors.

Principal angles between two subspaces U, V (orthonormal columns):
    σ_i = singular values of U^T V
    θ_i = arccos(σ_i)
    smallest θ = max overlap, largest θ = orthogonal complement.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

WORKTREE = Path("/Users/fans/code/.claude/worktrees/clean-methodology")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from src.tasks.generation.pin_motion_forward import (  # noqa: E402
    build_pin_motion_spec,
    load_yan_motion_model,
    pin_motion_flat_forward,
    pin_motion_pack,
)
from experiments.pin_motion_pilot.stage1b_single_window import (  # noqa: E402
    load_probe_batch,
    load_motion_aligned_probe_batch,
    run_refinement_and_eval,
)


def jacobian_per_sample(model, spec, z, x_batch, dtype=torch.float64):
    """Stack ∂h(z, x_i)/∂z for i in 0..B-1 into (n_z, B*y_dim) matrix.

    For each x_i (single sample), compute the Jacobian of h(z, x_i) w.r.t. z
    via vmap+grad, then concatenate across the y dimensions of all samples.

    Returns J of shape (n_z, B * y_dim).
    """
    z = z.detach().to(dtype)
    n_z = z.numel()
    cols = []
    for i in range(x_batch.shape[0]):
        x_i = x_batch[i:i+1]
        # Output shape per sample: (1, J, 3) typically; flatten to (y_dim,)
        # We want col-stack VJP outputs across each output element.
        with torch.enable_grad():
            z_var = z.detach().clone().requires_grad_(True)
            y = pin_motion_flat_forward(model, z_var, x_i, spec).to(dtype).flatten()
            y_dim = y.numel()
            # Build I_y rows; do (n_z × y_dim) Jacobian via reverse-mode grad
            J_i = torch.zeros((n_z, y_dim), dtype=dtype)
            for j in range(y_dim):
                if z_var.grad is not None: z_var.grad.zero_()
                y[j].backward(retain_graph=(j < y_dim - 1))
                J_i[:, j] = z_var.grad.detach().to(dtype)
        cols.append(J_i)
    return torch.cat(cols, dim=1)  # (n_z, B*y_dim)


def motion_grad_per_seed(model, spec, z, action_num, seeds,
                          refine_iter, refine_length, refine_frames,
                          device, dtype=torch.float64):
    """Compute ∂MPJPE(R(z, s_0), GT)/∂z for each seed.

    Stacks columns in a (n_z, n_seeds) matrix. Each column is one motion-task
    gradient. NOTE: backprop through the 600-step refinement loop is expensive
    (~30s/seed on CPU). Keep n_seeds modest.
    """
    n_z = z.numel()
    cols = []
    for s_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Reload data the same way run_refinement_and_eval does
        from pathlib import Path as _P
        yan_repo = _P(os.environ.get("YAN_REPO", "/Users/fans/code/PIN_code/pose_generate"))
        if action_num < 10:
            seq_path = yan_repo / f"data/processed/a0{action_num}_s10_e01_skeleton3D.npy"
        else:
            seq_path = yan_repo / f"data/processed/a{action_num}_s10_e01_skeleton3D.npy"
        seq_np = np.load(str(seq_path))
        reps = (refine_length + refine_frames) // seq_np.shape[0] + 1
        seq_np = np.repeat(seq_np, repeats=reps, axis=0)[: refine_length + refine_frames]

        noise = 0.1 * np.random.randn(*seq_np.shape)
        noise[: refine_frames // 2] = 0
        noise[-(refine_frames // 2):] = 0
        seq = torch.from_numpy(seq_np + noise).to(device).double()
        gt = torch.from_numpy(seq_np[refine_frames // 2 : refine_length + refine_frames // 2]).to(device).double()

        z_var = z.detach().clone().to(dtype).requires_grad_(True)

        # Replicate inner refinement WITHOUT torch.no_grad, single iter
        # (full 3-iter would blow memory; 1 iter at iter-1 dynamics is the
        # dominant gradient signal for MPJPE wrt z).
        for k in range(refine_iter):
            index = np.arange(refine_frames // 2, refine_length + refine_frames // 2)
            np.random.shuffle(index)
            new_seq = seq.clone()
            for j in range(refine_length):
                i = int(index[j])
                input1 = new_seq[i - refine_frames // 2 : i].permute([1, 0, 2]).flatten(1)
                input2 = new_seq[i + 1 : i + 1 + refine_frames // 2].permute([1, 0, 2]).flatten(1)
                inp = torch.cat([input1, input2], dim=-1).unsqueeze(0).float()
                out = pin_motion_flat_forward(model, z_var, inp, spec)
                # In-place update would break autograd; build new_seq incrementally
                tmp = new_seq.clone()
                tmp[i] = out[0].to(tmp.dtype)
                new_seq = tmp
            seq = new_seq

        # MPJPE on inner window
        pred = seq[refine_frames // 2 : refine_length + refine_frames // 2]
        mpjpe = (pred - gt).pow(2).sum(dim=-1).sqrt().mean()
        if z_var.grad is not None: z_var.grad.zero_()
        mpjpe.backward()
        g = z_var.grad.detach().to(dtype)
        cols.append(g)
        print(f"  motion seed {seed}: mpjpe={float(mpjpe):.5f}, |g|={float(g.norm()):.4g}", flush=True)
    return torch.stack(cols, dim=1)  # (n_z, n_seeds)


def principal_angles(U: torch.Tensor, V: torch.Tensor) -> np.ndarray:
    """Principal angles in radians between subspaces spanned by columns of U, V.

    U (n_z, k1) and V (n_z, k2) — column-orthonormalised before SVD.
    Returns sorted θ values, smallest first.
    """
    Q_U, _ = torch.linalg.qr(U.to(torch.float64))
    Q_V, _ = torch.linalg.qr(V.to(torch.float64))
    M = Q_U.T @ Q_V  # (k1, k2)
    s = torch.linalg.svdvals(M).clamp(0, 1)  # singular values in [0, 1]
    angles_rad = torch.arccos(s).cpu().numpy()
    return np.sort(angles_rad)


def truncate_subspace(M: torch.Tensor, tau: float = 0.95) -> tuple[torch.Tensor, np.ndarray, int]:
    """SVD-truncate column space to capture `tau` of total energy. Returns (U, s, k)."""
    U, s, _ = torch.linalg.svd(M.to(torch.float64), full_matrices=False)
    s_np = s.cpu().numpy()
    energy = (s_np ** 2)
    cumfrac = np.cumsum(energy) / energy.sum()
    k = int(np.searchsorted(cumfrac, tau) + 1)
    return U[:, :k], s_np, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--probe-batch", type=int, default=16)
    ap.add_argument("--n-motion-seeds", type=int, default=8)
    ap.add_argument("--refine-iter", type=int, default=1,
                    help="Refinement iters used for V_motion (1 is dominant signal; 3 is full but expensive)")
    ap.add_argument("--refine-length", type=int, default=200)
    ap.add_argument("--refine-frames", type=int, default=8)
    ap.add_argument("--probe-noise-sigma", type=float, default=0.1)
    ap.add_argument("--out", type=str, default="logs/pin_motion_pilot/subspace_angle.json")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[angle] loading model action={args.action} ...", flush=True)
    model = load_yan_motion_model(action_num=args.action, device=args.device)
    spec = build_pin_motion_spec(model)
    z_ref = pin_motion_pack(model, spec).to(args.device)
    n_z = z_ref.numel()
    print(f"[angle] n_z={n_z}", flush=True)

    # ---- V_probe(legacy) ----
    print(f"[angle] V_probe legacy: B={args.probe_batch} from Pose dataset ...", flush=True)
    x_legacy = load_probe_batch(args.action, args.probe_batch, seed=10001).to(args.device)
    t = time.time()
    J_legacy = jacobian_per_sample(model, spec, z_ref, x_legacy)
    print(f"[angle] J_legacy shape {tuple(J_legacy.shape)}  ({time.time()-t:.0f}s)", flush=True)
    U_legacy, s_legacy, k_legacy = truncate_subspace(J_legacy, tau=0.95)
    print(f"[angle] V_probe_legacy rank@τ=0.95: {k_legacy}/{J_legacy.shape[1]}", flush=True)

    # ---- V_probe(motion_aligned) ----
    print(f"[angle] V_probe motion_aligned: B={args.probe_batch} from s10_e01 + 0.1-σ noise ...", flush=True)
    x_aligned = load_motion_aligned_probe_batch(
        args.action, args.probe_batch, seed=10001,
        frames=args.refine_frames, noise_sigma=args.probe_noise_sigma,
    ).to(args.device)
    t = time.time()
    J_aligned = jacobian_per_sample(model, spec, z_ref, x_aligned)
    print(f"[angle] J_aligned shape {tuple(J_aligned.shape)}  ({time.time()-t:.0f}s)", flush=True)
    U_aligned, s_aligned, k_aligned = truncate_subspace(J_aligned, tau=0.95)
    print(f"[angle] V_probe_aligned rank@τ=0.95: {k_aligned}/{J_aligned.shape[1]}", flush=True)

    # ---- V_motion ----
    seeds_motion = [20001 + i for i in range(args.n_motion_seeds)]
    print(f"[angle] V_motion: {args.n_motion_seeds} seeds, refine_iter={args.refine_iter} ...", flush=True)
    t = time.time()
    G_motion = motion_grad_per_seed(
        model, spec, z_ref, args.action, seeds_motion,
        refine_iter=args.refine_iter,
        refine_length=args.refine_length,
        refine_frames=args.refine_frames,
        device=args.device,
    )
    print(f"[angle] G_motion shape {tuple(G_motion.shape)}  ({time.time()-t:.0f}s)", flush=True)
    U_motion, s_motion, k_motion = truncate_subspace(G_motion, tau=0.95)
    print(f"[angle] V_motion rank@τ=0.95: {k_motion}/{G_motion.shape[1]}", flush=True)

    # ---- Principal angles ----
    angles_legacy_motion = principal_angles(U_legacy, U_motion)
    angles_aligned_motion = principal_angles(U_aligned, U_motion)
    angles_legacy_aligned = principal_angles(U_legacy, U_aligned)

    print()
    print("=" * 90)
    print("PRINCIPAL ANGLES (degrees)")
    print("=" * 90)
    def deg(a): return np.rad2deg(a)
    def fmt(a):
        d = deg(a)
        return f"min={d.min():.1f}° p25={np.percentile(d, 25):.1f}° med={np.median(d):.1f}° max={d.max():.1f}°"
    print(f"  V_probe_legacy  ↔  V_motion       :  {fmt(angles_legacy_motion)}  ({len(angles_legacy_motion)} angles)")
    print(f"  V_probe_aligned ↔  V_motion       :  {fmt(angles_aligned_motion)}  ({len(angles_aligned_motion)} angles)")
    print(f"  V_probe_legacy  ↔  V_probe_aligned:  {fmt(angles_legacy_aligned)}  ({len(angles_legacy_aligned)} angles)")
    print()
    print("Largest principal angle ≈ 90° means subspaces have an orthogonal direction.")
    print("Smallest principal angle near 0° means subspaces share at least one direction.")
    print()
    print(f"V_legacy  singular spectrum (top 10): {s_legacy[:10]}")
    print(f"V_aligned singular spectrum (top 10): {s_aligned[:10]}")
    print(f"V_motion  singular spectrum (top 10): {s_motion[:10]}")

    # ---- Drift-direction projection diagnostics ----
    # Synthesise an AR(1) one-step drift sample and ask how it decomposes onto
    # V_probe and V_motion. If drift is mostly in V_probe^perp, probes cannot
    # identify it (alternative bottleneck). If drift ∈ V_probe but not in
    # V_motion, drift is identifiable but irrelevant for motion (different
    # alternative). Uses canonical drift parameters σ=0.01, ρ_mzi=0.9917, ε=20.
    print()
    print("[angle] drift-direction diagnostic (canonical σ=0.01 ε=20 one step) ...", flush=True)
    rng = np.random.default_rng(42)
    n_z_int = int(n_z)
    sigma_d = 0.01
    rho_mzi, rho_nl = 0.9917, 0.9048
    eps_scale = 20.0
    spec_n_mzi = spec.n_mzi
    innov_mzi = eps_scale * np.sqrt(1.0 - rho_mzi ** 2) * sigma_d
    innov_nl = eps_scale * np.sqrt(1.0 - rho_nl ** 2) * sigma_d
    innov_std = np.full(n_z_int, innov_nl, dtype=np.float64)
    innov_std[:spec_n_mzi] = innov_mzi
    drift_per_dim = np.zeros((n_z_int, 16), dtype=np.float64)
    for s in range(16):
        eps = rng.standard_normal(n_z_int)
        drift_per_dim[:, s] = innov_std * eps
    drift_t = torch.from_numpy(drift_per_dim)  # (n_z, 16)
    drift_norm = float(torch.linalg.norm(drift_t, dim=0).mean().item())

    def proj_energy(U: torch.Tensor, X: torch.Tensor) -> tuple[float, float]:
        """Mean fraction of ||x||^2 explained by projection onto col(U)."""
        Q, _ = torch.linalg.qr(U.to(torch.float64))
        proj_norms_sq = (Q.T @ X).pow(2).sum(dim=0)
        full_norms_sq = X.pow(2).sum(dim=0)
        ratios = (proj_norms_sq / full_norms_sq.clamp_min(1e-30)).cpu().numpy()
        return float(ratios.mean()), float(ratios.std())

    leg_mean, leg_sd = proj_energy(U_legacy, drift_t)
    al_mean, al_sd = proj_energy(U_aligned, drift_t)
    mo_mean, mo_sd = proj_energy(U_motion, drift_t)

    print(f"  ||drift|| (mean over 16 samples) = {drift_norm:.4f}")
    print(f"  fraction of drift energy in V_probe_legacy : {leg_mean:.3f} ± {leg_sd:.3f}")
    print(f"  fraction of drift energy in V_probe_aligned: {al_mean:.3f} ± {al_sd:.3f}")
    print(f"  fraction of drift energy in V_motion       : {mo_mean:.4f} ± {mo_sd:.4f}")
    print()
    print("Interpretation:")
    print("  ~ 1.0 = direction is fully measurable / relevant in that subspace")
    print("  ~ 0.0 = direction is in the orthogonal complement (invisible / harmless)")

    out = {
        "action": args.action,
        "n_z": int(n_z),
        "probe_batch": args.probe_batch,
        "n_motion_seeds": args.n_motion_seeds,
        "refine_iter_for_motion": args.refine_iter,
        "k_legacy": int(k_legacy),
        "k_aligned": int(k_aligned),
        "k_motion": int(k_motion),
        "angles_deg_legacy_vs_motion": deg(angles_legacy_motion).tolist(),
        "angles_deg_aligned_vs_motion": deg(angles_aligned_motion).tolist(),
        "angles_deg_legacy_vs_aligned": deg(angles_legacy_aligned).tolist(),
        "drift_norm_mean": drift_norm,
        "drift_energy_in_legacy_mean": leg_mean,
        "drift_energy_in_legacy_sd": leg_sd,
        "drift_energy_in_aligned_mean": al_mean,
        "drift_energy_in_aligned_sd": al_sd,
        "drift_energy_in_motion_mean": mo_mean,
        "drift_energy_in_motion_sd": mo_sd,
        "wall_seconds": time.time() - t0,
    }
    out_path = WORKTREE / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote: {out_path}  (wall: {time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline adaptive-probe comparison on a single K-scan window.

Tests whether identity-probe *measurement geometry* is the bottleneck for
the posterior-mean bias we see at w=20 (rms≈0.44, unchanged under
full-rank q — so not a variational-family limit). Four probe banks,
budget-matched at K=16 probes each:

  A. IDENTITY           — e_i                               (current pipeline)
  B. REAL PAIR-SUM      — (e_i + e_{(i+1)%N})/√2            (Review §1.1 real version)
  C. QUADRATURE         — (e_i + i·e_{(i+1)%N})/√2          (Review §1.1 phase-sensitive)
  D. TASK-DISTRIBUTION  — 16 MNIST val samples through the
                          HybridClementsClassifier encoder
                          (DCT-II low-freq + fixed phase mask)

For each: regenerate I_obs deterministically at z_true, fit diagonal VI
with the same hyperparameters as variant A (matches the production recipe),
report:
  - rms(post.mean - z_true)            — posterior mean quality
  - rank(J), frac_obs, frac_null       — residual geometry at this probe bank
  - σ̄_post, final ELBO, steps          — VI health

Decision rule:
  if min(rms_B, rms_C, rms_D) < 0.5 × rms_A:
      measurement geometry IS the bottleneck; pick cheapest winner.
  elif all three are within ±10% of A:
      measurement geometry is NOT fixable with K=16 alone — need larger
      probe banks OR the col-space problem is beyond probe design.
  else:
      partial improvement; inspect which cross-term family matters.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from src.calibrator import (
    ELBOTolerance,
    JointObservation,
    clements_unitary,
)
from src.calibrator.base import _kl_diag_gaussian
from src.calibrator.clements import build_clements_mesh
from src.inference.vi import fit_vi
from src.likelihood.joint import NoiseModel, joint_log_likelihood
from src.priors.modes import PriorMode, build_prior_spec
from src.tasks.mnist_classification import (
    _make_dct2d_basis,
    load_mnist_test_val_split,
)


# --------------------------- probe banks ---------------------------


def build_identity_probes(n_modes: int) -> torch.Tensor:
    """Shape (K=N, N), each row a complex unit basis vector."""
    return torch.eye(n_modes, dtype=torch.complex64)


def build_real_pair_sum(n_modes: int) -> torch.Tensor:
    """(e_i + e_{(i+1) mod N}) / sqrt(2), real-valued, K=N."""
    fields = torch.zeros((n_modes, n_modes), dtype=torch.complex64)
    for i in range(n_modes):
        j = (i + 1) % n_modes
        fields[i, i] = 1.0 / math.sqrt(2.0)
        fields[i, j] = 1.0 / math.sqrt(2.0)
    return fields


def build_quadrature_pair(n_modes: int) -> torch.Tensor:
    """(e_i + i*e_{(i+1) mod N}) / sqrt(2), phase-sensitive, K=N."""
    fields = torch.zeros((n_modes, n_modes), dtype=torch.complex64)
    for i in range(n_modes):
        j = (i + 1) % n_modes
        fields[i, i] = 1.0 / math.sqrt(2.0)
        fields[i, j] = 1j / math.sqrt(2.0)
    return fields


def build_task_distribution_probes(
    n_modes: int, n_probes: int, dataset_root: str, seed: int
) -> torch.Tensor:
    """First n_probes MNIST val samples pushed through the HybridClementsClassifier
    pre-mesh encoder: DCT-II 4×4 coeffs, unit-power normalized, × fixed
    phase mask. Matches src/tasks/mnist_classification.py::HybridClementsClassifier.optical_forward
    up to the mesh-multiplication step. Returns (K, N) complex.
    """
    image_size = 28
    k = int(round(math.sqrt(n_modes)))
    if k * k != n_modes:
        raise ValueError(f"task probes require n_modes a perfect square, got {n_modes}")
    dct_basis = _make_dct2d_basis(image_size, k)  # (n_modes, image_size**2)
    phase_mask = 2.0 * math.pi * torch.arange(n_modes, dtype=torch.float32) / float(n_modes)

    _, val = load_mnist_test_val_split(
        dataset_root, test_n=2000, val_n=max(n_probes, 2500), seed=seed
    )
    x_flat = val.x[:n_probes].view(n_probes, -1)
    coeffs = x_flat @ dct_basis.T  # (K, N) real
    norm = coeffs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    amp = coeffs / norm  # unit-power per probe, matches HybridClementsClassifier
    fields = amp.to(torch.complex64) * torch.exp(1j * phase_mask).to(torch.complex64)
    return fields


# ------------------------ forward + I_obs --------------------------


def forward_intensity(
    mesh, z: torch.Tensor, probe_fields: torch.Tensor
) -> torch.Tensor:
    """|fields @ U(z).T|^2 — shape (K, N) real.

    probe_fields: (K, N) complex.
    """
    U = clements_unitary(mesh, z)
    out = probe_fields @ U.T  # (K, N) complex
    return out.real.pow(2) + out.imag.pow(2)


def regenerate_I_obs(
    mesh, z_true, probe_fields, sigma_read, shot_coeff, seed, obs_prime, w
):
    with torch.no_grad():
        I_clean = forward_intensity(mesh, z_true, probe_fields)
    shot_var = shot_coeff * I_clean.clamp_min(0.0)
    sigma_obs = torch.sqrt(sigma_read * sigma_read + shot_var)
    gen = torch.Generator().manual_seed(int(seed) * int(obs_prime) + int(w))
    return I_clean + sigma_obs * torch.randn(I_clean.shape, generator=gen)


# --------------------------- VI closure ----------------------------


def build_elbo_fn(
    *, mesh, probe_fields, noise, obs, prior_mean, prior_std, n_mc, vi_generator
):
    def elbo_fn(q_mean: torch.Tensor, q_std: torch.Tensor) -> torch.Tensor:
        d = q_mean.shape[0]
        eps = torch.randn(
            (n_mc, d), device=q_mean.device, dtype=q_mean.dtype, generator=vi_generator
        )
        lls = []
        for i in range(n_mc):
            z = q_mean + q_std * eps[i]
            pred = forward_intensity(mesh, z, probe_fields)
            ll = joint_log_likelihood(
                obs,
                predicted_label_logits=None,
                predicted_intensity=pred,
                predicted_probe=None,
                noise=noise,
            )
            lls.append(ll.total)
        ell = torch.stack(lls).mean()
        kl = _kl_diag_gaussian(q_mean, q_std, prior_mean, prior_std)
        return ell - kl

    return elbo_fn


# --------------------- residual geometry at probe bank ---------------------


def decompose_residual(
    mesh, z_true, probe_fields, r, rtol: float = 1e-6
) -> dict:
    """SVD the Jacobian ∂(|fields @ U.T|²)/∂z at z_true; split r by col/null."""
    z_req = z_true.detach().to(torch.float64).clone().requires_grad_(True)
    probe_d = probe_fields.to(torch.complex128)

    def fwd(zz):
        U = clements_unitary(mesh, zz.to(torch.float32)).to(torch.complex128)
        out = probe_d @ U.T
        return (out.real.pow(2) + out.imag.pow(2)).flatten()

    J = torch.autograd.functional.jacobian(fwd, z_req).detach()
    U_s, S, Vh = torch.linalg.svd(J, full_matrices=True)
    smax = float(S[0].item())
    tol = smax * rtol
    rank = int((S > tol).sum().item())
    V = Vh.T
    V_obs, V_null = V[:, :rank], V[:, rank:]
    r64 = r.to(torch.float64)
    r_obs = V_obs @ (V_obs.T @ r64)
    r_null = V_null @ (V_null.T @ r64)
    norm_r = float(r64.norm().item())
    return {
        "rank": rank,
        "n_meas": int(J.shape[0]),
        "sigma_max": smax,
        "norm_r": norm_r,
        "norm_obs": float(r_obs.norm().item()),
        "norm_null": float(r_null.norm().item()),
        "frac_obs": float(r_obs.norm().item() / max(norm_r, 1e-30)),
        "frac_null": float(r_null.norm().item() / max(norm_r, 1e-30)),
    }


# ---------------------------- variant runner ----------------------------


def run_variant(
    *,
    label,
    probe_fields,
    z_true,
    z_ref,
    fab_std,
    mesh,
    sigma_read,
    shot_coeff,
    args,
    vi_seed,
) -> dict:
    noise = NoiseModel(intensity_sigma=sigma_read, shot_coeff=shot_coeff)
    I_obs = regenerate_I_obs(
        mesh, z_true, probe_fields, sigma_read, shot_coeff,
        args.seed, args.obs_prime, args.window,
    )
    obs = JointObservation(intensity_mean=I_obs)
    prior = build_prior_spec(
        fab_std.clone(), mode=PriorMode.FABRICATION_SCALE, mean=z_ref.clone()
    )
    tol = ELBOTolerance(
        rel_tol=args.rel_tol, patience_steps=args.patience_steps,
        min_steps=args.min_steps, max_steps=args.max_steps,
        smoothing=args.smoothing,
    )
    init_mean = prior.mean.clone()
    init_log_std = torch.full_like(prior.std, math.log(0.1))

    vi_gen = torch.Generator().manual_seed(vi_seed)
    elbo_fn = build_elbo_fn(
        mesh=mesh, probe_fields=probe_fields, noise=noise, obs=obs,
        prior_mean=prior.mean, prior_std=prior.std,
        n_mc=args.n_mc, vi_generator=vi_gen,
    )

    t0 = time.time()
    mean, std, report = fit_vi(init_mean, init_log_std, elbo_fn, tol, lr=args.lr)
    wall = time.time() - t0

    r = mean.detach() - z_true
    rms = float(r.pow(2).mean().sqrt().item())
    geom = decompose_residual(mesh, z_true, probe_fields, r)
    out = {
        "variant": label,
        "K_probes": int(probe_fields.shape[0]),
        "n_meas": int(probe_fields.shape[0] * probe_fields.shape[1]),
        "wall_s": wall,
        "rms": rms,
        "norm_r": float(r.norm().item()),
        "sigma_avg": float(std.mean().item()),
        "steps": report.steps_taken,
        "converged": report.converged,
        "final_elbo": report.final_elbo,
        "rank_J": geom["rank"],
        "frac_obs": geom["frac_obs"],
        "frac_null": geom["frac_null"],
    }
    print(
        f"[{label:<22}] K={out['K_probes']:>2} wall={wall:6.1f}s "
        f"rms={rms:.4f} σ̄={out['sigma_avg']:.4f} "
        f"rank={geom['rank']:>3}/{mesh.n_params} "
        f"frac_null={geom['frac_null']:.3f} "
        f"steps={report.steps_taken}"
    )
    return out


# -------------------------------- main --------------------------------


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
    ap.add_argument("--dataset-root", type=str,
                    default="/Users/fans/code/dataset")
    ap.add_argument("--variants", type=str, nargs="+",
                    default=["identity", "real_pair", "quadrature", "task_dist"])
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
    vi_seed = args.vi_prime_offset + args.seed * args.vi_prime_seed + args.window

    banks: dict[str, torch.Tensor] = {}
    if "identity" in args.variants:
        banks["A_identity"] = build_identity_probes(args.n_modes)
    if "real_pair" in args.variants:
        banks["B_real_pair_sum"] = build_real_pair_sum(args.n_modes)
    if "quadrature" in args.variants:
        banks["C_quadrature"] = build_quadrature_pair(args.n_modes)
    if "task_dist" in args.variants:
        banks["D_task_distribution"] = build_task_distribution_probes(
            args.n_modes, args.n_modes, args.dataset_root, args.seed
        )

    print(f"=== adaptive probe offline, w={args.window}, recorded_rms={recorded_rms:.4f} ===")
    print(f"{'variant':<22} {'K':>2} {'wall':>7} {'rms':>7} {'σ̄':>7} "
          f"{'rank':>8} {'frac_null':>10} {'steps':>6}")

    results = []
    for label, fields in banks.items():
        results.append(run_variant(
            label=label, probe_fields=fields,
            z_true=z_true, z_ref=z_ref, fab_std=fab_std, mesh=mesh,
            sigma_read=sigma_read, shot_coeff=shot_coeff,
            args=args, vi_seed=vi_seed,
        ))

    out_path = args.records.parent / f"diag_adaptive_probe_offline_w{args.window:03d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"window": args.window, "recorded_rms": recorded_rms,
             "results": results}, f, indent=2,
        )
    print(f"\nwrote {out_path}")

    # decision hint
    if results:
        rms_by_label = {r["variant"]: r["rms"] for r in results}
        a = rms_by_label.get("A_identity")
        if a is not None:
            others = {k: v for k, v in rms_by_label.items() if k != "A_identity"}
            if others:
                best = min(others.items(), key=lambda kv: kv[1])
                delta = (best[1] - a) / a
                verdict = (
                    "MEASUREMENT GEOMETRY IS THE BOTTLENECK — pick " + best[0]
                    if best[1] < 0.5 * a
                    else ("partial improvement" if best[1] < 0.9 * a
                          else "probe design at K=16 does not fix col-space residual")
                )
                print(f"\nΔrms vs A: best={best[0]} rms={best[1]:.4f} ({delta:+.1%}) → {verdict}")


if __name__ == "__main__":
    main()

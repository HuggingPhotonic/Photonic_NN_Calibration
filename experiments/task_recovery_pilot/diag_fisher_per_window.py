"""Per-window task-Fisher sweep: test nonlinearity / P_T drift.

Re-linearises at each window's z_true(w) (not seed-0 z_ref) and recomputes:
  - J(z_true(w)) for the probe bank
  - P_T(z_true(w))  from gradient covariance at z_true(w)
  - λ_min^T(w), α_task(w), σ_T^lik(w) / σ_T^pri

Cross-projection:
  - α_cross(w) = overlap of P_T(z_true(w)) with P_T(z_ref)  — how much the
    task subspace rotates as drift accumulates. If α_cross → 0, the diag
    P_T anchored at z_ref is meaningfully wrong at late windows.

This is the H_lin / H_PT test for the new diagnosis after the v2 Fisher
number was traced to a stale unweighted computation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.calibrator.clements import build_clements_mesh, clements_unitary
from src.tasks.mnist_classification import (
    HybridClementsClassifier,
    PureClementsClassifier,
    load_mnist_test_val_split,
)
from experiments.task_recovery_pilot.run import build_input_field
from experiments.task_recovery_pilot.diag_posterior_decomposition import (
    _compute_G_T,
    _energy_rank,
    _fab_prior_std,
    _build_model,
)


def _fisher_and_PT(
    model: torch.nn.Module,
    mesh,
    val_data,
    z_lin: torch.Tensor,
    probe_field: torch.Tensor,
    sigma_read: float,
    shot_coeff: float,
    n_val: int,
    task_energy_tau: float,
) -> dict[str, Any]:
    """Compute Fisher + P_T at linearisation point z_lin."""
    # Gradient covariance → P_T
    G = _compute_G_T(model, val_data, z_lin.to(torch.float32), n_samples=n_val)
    eigvals, eigvecs = torch.linalg.eigh(G)
    order = torch.argsort(eigvals, descending=True)
    eigvals_desc = eigvals[order].clamp_min(0.0)
    eigvecs_desc = eigvecs[:, order]
    k = max(_energy_rank(eigvals_desc, task_energy_tau), 1)
    P_T = eigvecs_desc[:, :k]

    # Noise-weighted intensity Fisher at z_lin
    def _fwd(z):
        U = clements_unitary(mesh, z).to(torch.complex128)
        out = U @ probe_field
        return (out.real.pow(2) + out.imag.pow(2)).flatten()

    J = torch.autograd.functional.jacobian(_fwd, z_lin).to(torch.float64)
    with torch.no_grad():
        I_clean = _fwd(z_lin).to(torch.float64)
    sigma2 = sigma_read ** 2 + shot_coeff * I_clean.clamp_min(0.0)
    W = 1.0 / sigma2
    Fisher_full = (J.T * W) @ J
    Fisher_full = 0.5 * (Fisher_full + Fisher_full.T)
    Fisher_T = P_T.T.to(torch.float64) @ Fisher_full @ P_T.to(torch.float64)
    eig_F = torch.linalg.eigvalsh(Fisher_T).clamp_min(0.0).sort(descending=True).values

    # α_task: coverage of P_T by observable (top-r) eigenspace of Fisher_full
    eig_full, V_full = torch.linalg.eigh(Fisher_full)
    order_full = torch.argsort(eig_full, descending=True)
    eig_full_desc = eig_full[order_full].clamp_min(0.0)
    V_full_desc = V_full[:, order_full]
    lam_max_full = float(eig_full_desc[0].item())
    r_obs = int((eig_full_desc > 1e-6 * lam_max_full).sum().item()) if lam_max_full > 0 else 0
    V_obs = V_full_desc[:, : max(r_obs, 1)]
    alpha_task = float((V_obs.T @ P_T.to(torch.float64)).pow(2).sum().item() / max(k, 1))

    # likelihood-only std_T = sqrt(tr(F_T^{-1}))
    lam = eig_F.clamp_min(1e-12)
    sigma_lik_T = float(np.sqrt(float((1.0 / lam).sum().item())))

    return {
        "k_task": int(k),
        "lambda_min_T": float(eig_F[-1].item()),
        "lambda_max_T": float(eig_F[0].item()),
        "cond_T": float(eig_F[0] / eig_F[-1].clamp_min(1e-30)),
        "alpha_task": alpha_task,
        "sigma_lik_T": sigma_lik_T,
        "fim_rank": int(r_obs),
        "P_T": P_T,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-json", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path,
        default=Path("experiments/task_recovery_pilot/config_clements_mnist_hybrid_dr_anchor46.yaml"),
    )
    parser.add_argument("--bank", type=str, default="anchor_46")
    parser.add_argument("--n-val", type=int, default=300,
                        help="Val samples for gradient covariance G_T (lower = faster per window)")
    parser.add_argument("--task-energy-tau", type=float, default=0.95)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    task_cfg = cfg["task"]
    data_seed = int(cfg.get("rng", {}).get("obs_prime", 1000))
    noise_cfg = cfg.get("noise", {}) or {}
    sigma_read = float(noise_cfg.get("intensity_sigma", 0.02))
    shot_coeff = float(noise_cfg.get("shot_coeff", 0.0))

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mesh_n_modes = int(ckpt.get("mesh_n_modes", 16))
    mesh = build_clements_mesh(mesh_n_modes)
    model = _build_model(ckpt, mesh)
    _, val_data = load_mnist_test_val_split(
        task_cfg["dataset_root"],
        test_n=int(task_cfg["test_n"]),
        val_n=int(task_cfg["val_n"]),
        seed=data_seed,
    )

    probe_field = build_input_field(mesh_n_modes, args.bank).to(torch.complex128)

    with open(args.seed_json, "r", encoding="utf-8") as f:
        windows = json.load(f)
    z_ref = torch.tensor(windows[0]["z_ref"], dtype=torch.float64)

    # Baseline at z_ref (window-0 linearisation point)
    base = _fisher_and_PT(
        model, mesh, val_data, z_ref, probe_field,
        sigma_read, shot_coeff, args.n_val, args.task_energy_tau,
    )
    P_T_ref = base["P_T"]

    print(f"\n=== per-window task-Fisher sweep (bank={args.bank}) ===")
    print(f"  linearisation points = z_true(w) for each w in seed_json")
    print(f"  n_val (grad cov) = {args.n_val}   task_energy_tau = {args.task_energy_tau}")
    print(f"  σ_read = {sigma_read}   shot_coeff = {shot_coeff}")
    print(f"\n  baseline @ z_ref: λ_min^T = {base['lambda_min_T']:.3e}   "
          f"α_task = {base['alpha_task']:.3f}   σ_T^lik = {base['sigma_lik_T']:.3e}")
    print(f"\n  {'w':>3s}  {'λ_min^T':>10s}  {'α_cross':>8s}  "
          f"{'bias_static':>11s}  {'bias_adapt':>11s}  "
          f"{'spread_st':>10s}  {'spread_ad':>10s}  {'ms_ad':>6s}")

    per_window = []
    for w_rec in windows:
        w = int(w_rec["window"])
        z_true = torch.tensor(w_rec["z_true"], dtype=torch.float64)
        dz = float((z_true - z_ref).norm().item())
        r = _fisher_and_PT(
            model, mesh, val_data, z_true, probe_field,
            sigma_read, shot_coeff, args.n_val, args.task_energy_tau,
        )
        # P_T cross-overlap: ||P_T(w)^T P_T(ref)||_F² / k
        k_min = min(P_T_ref.shape[1], r["P_T"].shape[1])
        M = r["P_T"][:, :k_min].T.to(torch.float64) @ P_T_ref[:, :k_min].to(torch.float64)
        alpha_cross = float(M.pow(2).sum().item() / max(k_min, 1))

        # Adaptive vs static bias_T / spread_T.
        # Static = P_T(z_ref); Adaptive = P_T(z_true(w)). Only defined where
        # posterior_mean is present (cal_applied windows).
        bias_st = bias_ad = spread_st = spread_ad = None
        ms_ad = None
        pm = w_rec.get("posterior_mean")
        ps = w_rec.get("posterior_std")
        if pm is not None and ps is not None:
            mu = torch.tensor(pm, dtype=torch.float64)
            sd = torch.tensor(ps, dtype=torch.float64)
            delta_mu = mu - z_true
            P_ref_64 = P_T_ref.to(torch.float64)
            P_ad_64 = r["P_T"].to(torch.float64)
            bias_st = float((P_ref_64.T @ delta_mu).norm().item())
            bias_ad = float((P_ad_64.T @ delta_mu).norm().item())
            spread_st = float(((P_ref_64 ** 2) * sd.pow(2).unsqueeze(1)).sum().sqrt().item())
            spread_ad = float(((P_ad_64 ** 2) * sd.pow(2).unsqueeze(1)).sum().sqrt().item())
            ms_ad = bias_ad / max(spread_ad, 1e-30)

        def _fmt(x, w_=11, prec=4):
            return f"{x:>{w_}.{prec}e}" if x is not None else f"{'--':>{w_}s}"

        ms_str = f"{ms_ad:>6.2f}" if ms_ad is not None else f"{'--':>6s}"
        print(
            f"  {w:>3d}  {r['lambda_min_T']:>10.3e}  {alpha_cross:>8.3f}  "
            f"{_fmt(bias_st)}  {_fmt(bias_ad)}  "
            f"{_fmt(spread_st, w_=10)}  {_fmt(spread_ad, w_=10)}  {ms_str}"
        )
        per_window.append({
            "window": w,
            "dz_norm_from_ref": dz,
            "k_task": r["k_task"],
            "lambda_min_T": r["lambda_min_T"],
            "lambda_max_T": r["lambda_max_T"],
            "cond_T": r["cond_T"],
            "alpha_task": r["alpha_task"],
            "sigma_lik_T": r["sigma_lik_T"],
            "alpha_cross_with_z_ref": alpha_cross,
            "fim_rank": r["fim_rank"],
            "bias_T_static": bias_st,
            "bias_T_adaptive": bias_ad,
            "spread_T_static": spread_st,
            "spread_T_adaptive": spread_ad,
            "mis_spec_adaptive": ms_ad,
        })

    # Trend diagnostic: does λ_min^T decay with w?
    lams = [p["lambda_min_T"] for p in per_window]
    xprods = [p["alpha_cross_with_z_ref"] for p in per_window]
    report = {
        "seed_json_path": str(args.seed_json),
        "ckpt_path": str(args.ckpt),
        "bank": args.bank,
        "sigma_read": sigma_read,
        "shot_coeff": shot_coeff,
        "baseline_at_z_ref": {k: v for k, v in base.items() if k != "P_T"},
        "per_window": per_window,
        "lambda_min_T_start": lams[0],
        "lambda_min_T_end": lams[-1],
        "lambda_min_T_ratio_end_over_start": lams[-1] / max(lams[0], 1e-30),
        "alpha_cross_end": xprods[-1],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n  λ_min^T(w=9) / λ_min^T(w=0) = {lams[-1]/max(lams[0],1e-30):.3f}")
    print(f"  α_cross(P_T(z_true@9), P_T(z_ref)) = {xprods[-1]:.3f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

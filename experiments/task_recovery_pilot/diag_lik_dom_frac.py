"""Per-dimension lik_dom_frac for Clements at z_hat.

Computes mean(σ_lik > posterior_std) across all z dims at the posterior_mean
from a saved Clements calibration window. Answers: on Clements, does the
likelihood Fisher typically exceed the VI mean-field posterior.std? If not
(frac ≲ 0.3), the hybrid σ controller (max(post.std, σ_lik)) is redundant
on Clements — and the paper framing "hybrid is an MRR-specific necessary
adaptation for κ≫1 architectures" is supported.

Usage:
    python -m experiments.task_recovery_pilot.diag_lik_dom_frac \\
        --seed-json outputs/task_recovery_hybrid_dr_anchor46/gaingrid_1p0/seed_000.json \\
        --ckpt outputs/task_recovery_hybrid/classifier.pt \\
        --config experiments/task_recovery_pilot/config_clements_mnist_hybrid_dr_anchor46.yaml \\
        --bank anchor_46 \\
        --out outputs/task_recovery_hybrid_dr_anchor46/diag_lik_dom_frac.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.calibrator.clements import build_clements_mesh, clements_unitary
from experiments.task_recovery_pilot.run import build_input_field
from experiments.task_recovery_pilot.diag_posterior_decomposition import _build_model


def _per_dim_sigma_lik(mesh, z_lin, probe_field, sigma_read, shot_coeff):
    def _fwd(z):
        U = clements_unitary(mesh, z).to(torch.complex128)
        out = U @ probe_field
        return (out.real.pow(2) + out.imag.pow(2)).flatten()
    J = torch.autograd.functional.jacobian(_fwd, z_lin).to(torch.float64)
    with torch.no_grad():
        I_clean = _fwd(z_lin).to(torch.float64)
    sigma2 = sigma_read ** 2 + shot_coeff * I_clean.clamp_min(0.0)
    W = 1.0 / sigma2
    F_diag = (J.pow(2) * W.unsqueeze(1)).sum(dim=0)
    sigma_lik = 1.0 / F_diag.clamp_min(1e-30).sqrt()
    return sigma_lik, F_diag


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed-json", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--bank", type=str, default="anchor_46")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    noise_cfg = cfg.get("noise", {}) or {}
    sigma_read = float(noise_cfg.get("intensity_sigma", 0.02))
    shot_coeff = float(noise_cfg.get("shot_coeff", 0.0))

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mesh_n_modes = int(ckpt.get("mesh_n_modes", 16))
    mesh = build_clements_mesh(mesh_n_modes)
    _ = _build_model(ckpt, mesh)  # just to validate checkpoint compatible
    probe_field = build_input_field(mesh_n_modes, args.bank).to(torch.complex128)

    with open(args.seed_json, "r", encoding="utf-8") as f:
        windows = json.load(f)

    rows = []
    for w_rec in windows:
        pm = w_rec.get("posterior_mean")
        ps = w_rec.get("posterior_std")
        if pm is None or ps is None:
            continue
        z_hat = torch.tensor(pm, dtype=torch.float64)
        post_std = torch.tensor(ps, dtype=torch.float64)
        sigma_lik, F_diag = _per_dim_sigma_lik(
            mesh, z_hat, probe_field, sigma_read, shot_coeff,
        )
        gt = (sigma_lik > post_std).to(torch.float64)
        row = {
            "window": int(w_rec["window"]),
            "mode": w_rec.get("mode"),
            "n_dim": int(z_hat.numel()),
            "post_std_rms": float(post_std.pow(2).mean().sqrt().item()),
            "sigma_lik_rms": float(sigma_lik.pow(2).mean().sqrt().item()),
            "ratio_rms": float(
                (sigma_lik.pow(2).mean().sqrt() / post_std.pow(2).mean().sqrt()).item()
            ),
            "lik_dom_frac": float(gt.mean().item()),
            "F_diag_min": float(F_diag.min().item()),
            "F_diag_median": float(F_diag.median().item()),
            "F_diag_max": float(F_diag.max().item()),
            "sigma_lik_min": float(sigma_lik.min().item()),
            "sigma_lik_max": float(sigma_lik.max().item()),
        }
        rows.append(row)

    print(f"  {'w':>3s} {'mode':>18s} {'n':>4s} {'post_rms':>8s} {'σlik_rms':>8s} "
          f"{'ratio':>6s} {'lik>post':>9s}")
    for r in rows:
        print(f"  {r['window']:>3d} {r['mode']:>18s} {r['n_dim']:>4d} "
              f"{r['post_std_rms']:.4f}   {r['sigma_lik_rms']:.4f}   "
              f"{r['ratio_rms']:>5.2f}   {r['lik_dom_frac']:>7.2%}")

    if rows:
        mean_frac = float(np.mean([r["lik_dom_frac"] for r in rows]))
        mean_ratio = float(np.mean([r["ratio_rms"] for r in rows]))
        print(f"\n  ACROSS {len(rows)} WINDOWS:  "
              f"mean lik_dom_frac = {mean_frac:.2%}   "
              f"mean σ_lik/post_std ratio = {mean_ratio:.2f}")

    report = {
        "seed_json": str(args.seed_json),
        "ckpt": str(args.ckpt),
        "config": str(args.config),
        "bank": args.bank,
        "sigma_read": sigma_read,
        "shot_coeff": shot_coeff,
        "per_window": rows,
        "mean_lik_dom_frac": mean_frac if rows else None,
        "mean_ratio_rms": mean_ratio if rows else None,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

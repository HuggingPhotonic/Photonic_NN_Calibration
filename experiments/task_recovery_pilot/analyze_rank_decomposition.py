"""Column/null decomposition of posterior residual on K-scan run.

Question: when (z_hat - z_true) is large, is the error in directions the
data CAN see (column space of J) — meaning the posterior failed to
extract available information — or in directions the data CANNOT see
(null space) — meaning the probe design itself is the ceiling?

For each window of seed_000_K001.json:
  1. linearize the identity-probe intensity forward at z_true (data-
     generating point)
  2. SVD J = U Σ V^T;  V_obs := V[:, sigma > tol], V_null := the rest
  3. r = z_hat - z_true
     r_obs  = V_obs V_obs^T r    # data-visible
     r_null = V_null V_null^T r  # prior-only

Read: r_obs/r_null ratio. Big null => probe-design ceiling. Big obs =>
prior/VI loose; tighter posterior could close it.

Usage
-----
    PYTHONPATH=. python experiments/task_recovery_pilot/analyze_rank_decomposition.py \
        --records outputs/task_recovery_hybrid_kscan/seed_000_K001.json \
        --out outputs/task_recovery_hybrid_kscan/rank_decomp_K001.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.calibrator.clements import build_clements_mesh, clements_unitary


def intensity_forward(mesh, z: torch.Tensor) -> torch.Tensor:
    U = clements_unitary(mesh, z)
    return (U.real.pow(2) + U.imag.pow(2)).flatten()


def jacobian_at(mesh, z: torch.Tensor) -> torch.Tensor:
    z_req = z.detach().to(torch.float64).clone().requires_grad_(True)
    J = torch.autograd.functional.jacobian(
        lambda zz: intensity_forward(mesh, zz), z_req
    )
    return J.detach()


def decompose(J: torch.Tensor, r: torch.Tensor, rtol: float = 1e-6) -> dict:
    """Project r onto row-space of J vs its orthogonal complement.

    J ∈ R^{m×n}, r ∈ R^n. SVD J = U Σ V^T (V is n×n).
    V[:, :rank] spans row-space of J = parameter directions the data sees.
    """
    U, S, Vh = torch.linalg.svd(J, full_matrices=True)
    smax = float(S[0].item())
    tol = smax * rtol
    rank = int((S > tol).sum().item())
    V = Vh.T  # n × n
    V_obs = V[:, :rank]
    V_null = V[:, rank:]

    r_obs = V_obs @ (V_obs.T @ r)
    r_null = V_null @ (V_null.T @ r)
    norm_r = float(r.norm().item())
    norm_obs = float(r_obs.norm().item())
    norm_null = float(r_null.norm().item())
    # Sanity: ||r||² ≈ ||r_obs||² + ||r_null||² (orthogonal split).
    return {
        "rank": rank,
        "n_params": int(J.shape[1]),
        "n_meas": int(J.shape[0]),
        "sigma_max": smax,
        "sigma_at_rank_minus_1": float(S[rank - 1].item()) if rank > 0 else 0.0,
        "sigma_after_rank": float(S[rank].item()) if rank < S.numel() else 0.0,
        "norm_r": norm_r,
        "norm_obs": norm_obs,
        "norm_null": norm_null,
        "frac_obs": (norm_obs / norm_r) if norm_r > 0 else float("nan"),
        "frac_null": (norm_null / norm_r) if norm_r > 0 else float("nan"),
        "split_ok": abs((norm_obs**2 + norm_null**2) - norm_r**2) < 1e-6 * max(norm_r**2, 1e-30),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--n-modes", type=int, default=16)
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    with open(args.records, "r", encoding="utf-8") as f:
        recs = json.load(f)

    mesh = build_clements_mesh(args.n_modes)

    per_window: list[dict] = []
    print(f"=== rank decomposition: {args.records.name}  (rtol={args.rtol}) ===")
    print(f"{'w':>3} {'rank':>5} {'||r||':>8} {'||r_obs||':>10} "
          f"{'||r_null||':>11} {'frac_obs':>9} {'frac_null':>10} {'rms_resid':>10}")
    for rec in recs:
        w = int(rec["window"])
        z_true = torch.tensor(rec["z_true"], dtype=torch.float64)
        z_hat = torch.tensor(rec["posterior_mean"], dtype=torch.float64)
        r = z_hat - z_true
        J = jacobian_at(mesh, z_true)
        d = decompose(J, r, rtol=args.rtol)
        d["window"] = w
        d["rms_residual_recorded"] = float(rec["rms_residual"])
        per_window.append(d)
        print(f"{w:>3} {d['rank']:>5} {d['norm_r']:>8.3f} {d['norm_obs']:>10.3f} "
              f"{d['norm_null']:>11.3f} {d['frac_obs']:>9.3f} {d['frac_null']:>10.3f} "
              f"{d['rms_residual_recorded']:>10.4f}")

    import statistics
    summary = {
        "n_windows": len(per_window),
        "mean_rank": statistics.mean(d["rank"] for d in per_window),
        "min_rank": min(d["rank"] for d in per_window),
        "max_rank": max(d["rank"] for d in per_window),
        "mean_norm_r": statistics.mean(d["norm_r"] for d in per_window),
        "mean_norm_obs": statistics.mean(d["norm_obs"] for d in per_window),
        "mean_norm_null": statistics.mean(d["norm_null"] for d in per_window),
        "mean_frac_obs": statistics.mean(d["frac_obs"] for d in per_window),
        "mean_frac_null": statistics.mean(d["frac_null"] for d in per_window),
    }

    print("\n=== summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    if summary["mean_frac_null"] > 0.7:
        verdict = "NULL-SPACE DOMINATES → probe design is the ceiling (need phase-sensitive measurement)"
    elif summary["mean_frac_obs"] > 0.7:
        verdict = "COLUMN-SPACE DOMINATES → posterior is loose where it could be tight (prior/VI fixable)"
    else:
        verdict = "MIXED → both probe design and posterior tightness contribute"
    print(f"  verdict: {verdict}")

    out_path = args.out or args.records.parent / f"rank_decomp_{args.records.stem}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_window": per_window}, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

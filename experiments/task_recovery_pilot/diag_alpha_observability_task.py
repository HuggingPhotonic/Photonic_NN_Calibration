"""Day-0 first-principles diagnostic: task-observable fraction α.

For each pretrained checkpoint, computes at z_ref = ckpt.ideal_params:

    J_obs    = ∂y/∂z,  y = [|U(z)·e_k|² for k in 0..N-1].flat   (256 × 240)
    G_T      = E_{x∈val}[ ∇_z L(x, y_x; z_ref) · ∇_z L^T ]       (240 × 240)

    V_obs    = right singular vectors of J_obs whose σ > rel_thresh·σ_max
    P_T      = top eigenvectors of G_T covering τ·trace(G_T) energy

    α        = ‖V_obs^T · P_T‖_F² / ‖P_T‖_F²                     (∈ [0, 1])
    λ_min^T  = σ_min(V_obs^T · P_T · diag(√s_T))² / max_trace     (task-floor)

α answers the single first-principles question that rank(J)=43/240 alone
cannot: of the directions the observation channel cannot see, are any of
them directions the task actually needs? α high ⇒ task is compatible with
intensity-only; low ⇒ physics-limited, need arm-B phase-diverse probes or
a mesh retrain with observability regularizer.
"""
from __future__ import annotations

import argparse
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from src.calibrator.clements import build_clements_mesh, clements_unitary
from src.tasks.mnist_classification import (
    HybridClementsClassifier,
    PureClementsClassifier,
    load_mnist_test_val_split,
)


def _identity_intensity_flat(mesh, z: torch.Tensor) -> torch.Tensor:
    U = clements_unitary(mesh, z)
    return (U.real.pow(2) + U.imag.pow(2)).flatten()


def _build_model(ckpt: dict[str, Any], mesh) -> torch.nn.Module:
    arch = ckpt["architecture"]
    n_classes = int(ckpt["n_classes"])
    if arch == "HybridClementsClassifier":
        m = HybridClementsClassifier(mesh, n_classes=n_classes)
    elif arch == "PureClementsClassifier":
        m = PureClementsClassifier(mesh, n_classes=n_classes)
    else:
        raise ValueError(f"unknown architecture {arch!r}")
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m


def _rank_singular(S: torch.Tensor, *, rel_thresh: float) -> int:
    s_max = float(S.max().item())
    return int((S > rel_thresh * s_max).sum().item())


def _energy_rank(eigvals_desc: torch.Tensor, tau: float) -> int:
    total = float(eigvals_desc.clamp_min(0.0).sum().item())
    if total <= 0.0:
        return 0
    cum = torch.cumsum(eigvals_desc.clamp_min(0.0), dim=0) / total
    return int((cum < tau).sum().item()) + 1


def _compute_G_T(
    model: torch.nn.Module,
    val_data,
    z_ref: torch.Tensor,
    *,
    batch_size: int = 64,
    n_samples: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Per-sample gradient covariance of CE loss w.r.t. mesh phases."""
    xs = val_data.x
    ys = val_data.y
    if n_samples is not None:
        xs = xs[:n_samples]
        ys = ys[:n_samples]
    n = int(xs.size(0))
    n_params = int(z_ref.numel())
    G = torch.zeros(n_params, n_params, dtype=torch.float64)
    total = 0
    for i in range(0, n, batch_size):
        xb = xs[i : i + batch_size]
        yb = ys[i : i + batch_size]
        for j in range(xb.size(0)):
            z = z_ref.detach().clone().requires_grad_(True)
            logits = model(xb[j : j + 1], params=z)
            loss = F.cross_entropy(logits, yb[j : j + 1])
            (g,) = torch.autograd.grad(loss, z)
            g64 = g.detach().to(torch.float64).view(-1, 1)
            G += g64 @ g64.T
            total += 1
    G /= max(total, 1)
    return G, total


def _alpha_from_projectors(V_obs: torch.Tensor, P_T: torch.Tensor) -> float:
    """α = ‖V_obs^T P_T‖_F² / ‖P_T‖_F² with orthonormal P_T columns."""
    M = V_obs.T @ P_T  # (r_obs, k)
    num = float((M * M).sum().item())
    den = float((P_T * P_T).sum().item())
    return num / max(den, 1e-30)


def _fisher_floor_in_task(
    J_obs: torch.Tensor, P_T: torch.Tensor
) -> dict[str, float]:
    """Task-observable Fisher spectrum: eigenvalues of P_T^T J^T J P_T."""
    J = J_obs.to(torch.float64)
    M = P_T.T @ (J.T @ J) @ P_T  # (k, k)
    eig = torch.linalg.eigvalsh(M).clamp_min(0.0).to(torch.float64)
    eig_sorted, _ = torch.sort(eig, descending=True)
    return {
        "trace": float(eig.sum().item()),
        "lambda_max": float(eig_sorted[0].item()),
        "lambda_min": float(eig_sorted[-1].item()),
        "condition_number": float(
            eig_sorted[0].item() / max(eig_sorted[-1].item(), 1e-30)
        ),
        "eigvals_desc": [float(x) for x in eig_sorted.tolist()],
    }


def run_one(
    ckpt_path: Path,
    val_data,
    n_val: int,
    obs_rel_thresholds: list[float],
    task_energy_taus: list[float],
    fixed_ks: list[int],
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mesh_n_modes = int(ckpt.get("mesh_n_modes", 16))
    mesh = build_clements_mesh(mesh_n_modes)
    z_ref = ckpt["state_dict"]["ideal_params"].detach().to(torch.float64)

    # Identity-probe intensity Jacobian at z_ref (double precision).
    def _fwd(z):
        return _identity_intensity_flat(mesh, z)
    J = torch.autograd.functional.jacobian(_fwd, z_ref).to(torch.float64)
    U_obs, S_obs, Vh_obs = torch.linalg.svd(J, full_matrices=False)
    V_obs_full = Vh_obs.T  # (n_params, min(m,n)), columns = right singular vectors

    obs_ranks = {
        f"rtol_{t:g}": _rank_singular(S_obs, rel_thresh=t)
        for t in obs_rel_thresholds
    }

    # Build model and per-sample task-gradient covariance.
    model = _build_model(ckpt, mesh)
    z_ref_f32 = z_ref.to(torch.float32)
    G, n_used = _compute_G_T(model, val_data, z_ref_f32, n_samples=n_val)

    eigvals, eigvecs = torch.linalg.eigh(G)
    order = torch.argsort(eigvals, descending=True)
    eigvals_desc = eigvals[order].clamp_min(0.0)
    eigvecs_desc = eigvecs[:, order]

    trace_GT = float(eigvals_desc.sum().item())

    alpha_results: list[dict[str, Any]] = []

    def _record(tag: str, V_obs: torch.Tensor, P_T: torch.Tensor, k: int) -> None:
        alpha = _alpha_from_projectors(V_obs, P_T)
        floor = _fisher_floor_in_task(J, P_T)
        alpha_results.append({
            "tag": tag,
            "r_obs": int(V_obs.shape[1]),
            "k_task": int(k),
            "alpha": alpha,
            "fisher_task_trace": floor["trace"],
            "fisher_task_lambda_max": floor["lambda_max"],
            "fisher_task_lambda_min": floor["lambda_min"],
            "fisher_task_cond": floor["condition_number"],
        })

    # (r_obs, k_task) grid.
    for t in obs_rel_thresholds:
        r_obs = _rank_singular(S_obs, rel_thresh=t)
        V_obs = V_obs_full[:, :r_obs]
        for tau in task_energy_taus:
            k = max(_energy_rank(eigvals_desc, tau), 1)
            P_T = eigvecs_desc[:, :k]
            _record(f"obs_rtol={t:g},task_tau={tau:g}", V_obs, P_T, k)
        for k in fixed_ks:
            if k > int(eigvals_desc.numel()):
                continue
            P_T = eigvecs_desc[:, :k]
            _record(f"obs_rtol={t:g},task_k={k}", V_obs, P_T, k)

    return {
        "ckpt_path": str(ckpt_path),
        "architecture": ckpt["architecture"],
        "accuracy_ideal": float(ckpt.get("accuracy_ideal", float("nan"))),
        "n_params": int(z_ref.numel()),
        "n_val_used": int(n_used),
        "J_obs_shape": list(J.shape),
        "J_obs_sigma_max": float(S_obs[0].item()),
        "J_obs_sigma_min": float(S_obs[-1].item()),
        "J_obs_ranks": obs_ranks,
        "G_T_trace": trace_GT,
        "G_T_top10_eigvals": [float(x) for x in eigvals_desc[:10].tolist()],
        "alpha_grid": alpha_results,
        "G_T_eigvals_desc_head30": [
            float(x) for x in eigvals_desc[:30].tolist()
        ],
        "obs_singular_values": [float(x) for x in S_obs.tolist()],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=Path("experiments/task_recovery_pilot/config_clements_mnist_30w_identity.yaml"),
        help="yaml to read dataset_root, test_n, val_n and data seed from."
    )
    parser.add_argument(
        "--ckpts", type=Path, nargs="+", required=True,
        help="Checkpoint paths to evaluate."
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("outputs/alpha_observability_task/alpha_report.json")
    )
    parser.add_argument(
        "--n-val", type=int, default=1000,
        help="Number of val samples for G_T. Default 1000 balances variance "
             "and run-time; 2500 gives tighter estimate."
    )
    parser.add_argument(
        "--obs-rel-thresholds", type=float, nargs="+",
        default=[1e-3, 1e-4, 1e-6],
    )
    parser.add_argument(
        "--task-energy-taus", type=float, nargs="+",
        default=[0.90, 0.95, 0.99],
    )
    parser.add_argument(
        "--fixed-ks", type=int, nargs="+",
        default=[10, 20, 43, 80, 120],
    )
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    task_cfg = cfg["task"]
    data_seed = int(cfg.get("rng", {}).get("obs_prime", 1000))
    _, val_data = load_mnist_test_val_split(
        task_cfg["dataset_root"],
        test_n=int(task_cfg["test_n"]),
        val_n=int(task_cfg["val_n"]),
        seed=data_seed,
    )
    print(
        f"config={args.config}  val_n={len(val_data)}  "
        f"using first {args.n_val} val samples for G_T"
    )

    reports = []
    for ckpt_path in args.ckpts:
        print(f"\n=== {ckpt_path} ===")
        rep = run_one(
            ckpt_path, val_data,
            n_val=args.n_val,
            obs_rel_thresholds=args.obs_rel_thresholds,
            task_energy_taus=args.task_energy_taus,
            fixed_ks=args.fixed_ks,
        )
        reports.append(rep)
        print(f"  arch={rep['architecture']}  acc={rep['accuracy_ideal']:.3f}  "
              f"n_val={rep['n_val_used']}")
        print(f"  J_obs shape={rep['J_obs_shape']}  "
              f"σ_max={rep['J_obs_sigma_max']:.4e}  σ_min={rep['J_obs_sigma_min']:.4e}")
        print(f"  obs ranks: {rep['J_obs_ranks']}")
        print(f"  G_T trace={rep['G_T_trace']:.4e}  "
              f"top10={[f'{x:.3e}' for x in rep['G_T_top10_eigvals']]}")
        print(f"  α-grid:")
        for row in rep["alpha_grid"]:
            print(
                f"    {row['tag']:40s} r_obs={row['r_obs']:3d} "
                f"k={row['k_task']:3d}  α={row['alpha']:.4f}  "
                f"λ_min^T={row['fisher_task_lambda_min']:.3e}  "
                f"cond={row['fisher_task_cond']:.3e}"
            )

    bundle = {
        "config_path": str(args.config),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "n_val_used": args.n_val,
        "obs_rel_thresholds": args.obs_rel_thresholds,
        "task_energy_taus": args.task_energy_taus,
        "fixed_ks": args.fixed_ks,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reports": reports,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

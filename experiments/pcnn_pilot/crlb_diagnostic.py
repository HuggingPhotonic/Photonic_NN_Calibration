"""CRLB / Fisher diagnostic at drifted z_true for the PCNN 50-window run.

Question: is the late-window collapse (w > 20 under sign-breaking) a
physical CRLB floor or algorithm-limited?

For w ∈ {0, 5, 10, 20, 30, 40}:
  1. Sample z_true(w) from the drift trajectory (same seed as the 50w run:
     drift_seed_base=4242, σ_step=0.03).
  2. Compute J_ii = ∂F_i/∂z_i at z_true(w). PCNN bank Jacobian is diagonal
     (F_i depends on z_i only), so grad(F.sum(), z) = diag(J).
  3. Fisher per-coord:  I_ii = J_ii² / σ_obs².
  4. Prior precision per-coord:  τ_i = 1 / σ_prior²(w),  σ_prior = σ_step √(w+1).
  5. Predicted posterior std:  σ_post_ii = 1 / √(I_ii + τ_i).
  6. Full-dim predicted residual L2:  √(Σ σ_post_ii²).
  7. Task-subspace projection: compute P_T(z_true(w)) from gradient
     covariance, project drift and σ_post onto P_T.
       • task_drift  = ‖P_Tᵀ (z_true − z_ref)‖
       • task_resid  = √(Σ_k (P_T^⊤ Σ_post P_T)_kk)
     If task_resid << task_drift → algorithm-limited (cal *could* recover).
     If task_resid  ~ task_drift → CRLB-limited (physics; no algorithm fixes).

Run for BOTH original λ and sign-breaking λ+0.5 nm to compare Jacobian gain.

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot.crlb_diagnostic \
        --checkpoint outputs/pcnn_pilot_hybrid/classifier.pt \
        --output outputs/pcnn_pilot_hybrid/crlb/crlb_diagnostic.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.calibrator import build_pcnn_conv_topology
from src.calibrator.pcnn import PCNNBankTopology, pcnn_bank_weight_vector
from src.tasks.classification.pcnn_mnist import HybridPCNNClassifier
from src.tasks.mnist_classification import load_mnist_subset


WINDOWS_PROBED = (0, 5, 10, 20, 30, 40)


def sample_brownian_drift(
    step_std: float, n_params: int, n_windows: int, rng: torch.Generator
) -> torch.Tensor:
    """Match smoke_50w_methods.sample_brownian_drift byte-for-byte."""
    traj = torch.empty(n_windows, n_params)
    cum = torch.zeros(n_params)
    for w in range(n_windows):
        eps = torch.randn(n_params, generator=rng)
        cum = cum + step_std * eps
        traj[w] = cum
    return traj


def diag_jacobian(
    bank_topo: PCNNBankTopology, z: torch.Tensor
) -> torch.Tensor:
    """diag(J) where J_ij = ∂F_i/∂z_j.

    PCNN bank Jacobian is diagonal because F_i depends on z_i only,
    so ∂(Σ_j F_j)/∂z_i = ∂F_i/∂z_i. One backward pass gives all J_ii.
    """
    z = z.detach().clone().requires_grad_(True)
    Fv = pcnn_bank_weight_vector(bank_topo, z)
    (g,) = torch.autograd.grad(Fv.sum(), z)
    return g.detach()


def compute_task_basis(
    model: HybridPCNNClassifier,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    z_lin: torch.Tensor,
    n_samples: int,
    tau: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    n = min(int(n_samples), int(val_x.shape[0]))
    device = z_lin.device
    n_params = int(z_lin.numel())
    G = torch.zeros(n_params, n_params, dtype=torch.float64, device=device)
    for j in range(n):
        z = z_lin.detach().clone().to(torch.float32).requires_grad_(True)
        logits = model(val_x[j : j + 1], params=z)
        loss = F.cross_entropy(logits, val_y[j : j + 1])
        (g,) = torch.autograd.grad(loss, z)
        g64 = g.detach().to(torch.float64).view(-1, 1)
        G += g64 @ g64.T
    G = G / max(n, 1)
    eigvals, eigvecs = torch.linalg.eigh(G)
    order = torch.argsort(eigvals, descending=True)
    eigvals_desc = eigvals[order].clamp_min(0.0)
    eigvecs_desc = eigvecs[:, order]
    total = float(eigvals_desc.sum().item())
    if total <= 0.0:
        k = 1
    else:
        cum = torch.cumsum(eigvals_desc, dim=0) / total
        k = int((cum < tau).sum().item()) + 1
    k = max(k, 1)
    P_T = eigvecs_desc[:, :k].contiguous().to(torch.float32).to(device)
    info = {
        "k_task": int(k),
        "eig_top": eigvals_desc[: min(k, 8)].to(torch.float32).tolist(),
    }
    return P_T, info


def diagnose_at_window(
    *,
    w: int,
    z_ref: torch.Tensor,
    z_true: torch.Tensor,
    bank_topos: dict[str, PCNNBankTopology],
    model: HybridPCNNClassifier,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    sigma_obs: float,
    sigma_step: float,
    task_basis_n: int,
    task_basis_tau: float,
) -> dict[str, Any]:
    """Emit full-dim and task-projected Fisher / CRLB numbers for window w."""
    sigma_prior = sigma_step * ((w + 1) ** 0.5)
    tau_prior = 1.0 / (sigma_prior ** 2)  # scalar, applies to all dims

    drift_vec = (z_true - z_ref).detach()
    n_params = int(drift_vec.numel())

    # Task subspace at z_true(w) — the "where drift lives" basis.
    P_T, pt_info = compute_task_basis(
        model, val_x, val_y, z_true,
        n_samples=task_basis_n, tau=task_basis_tau,
    )
    k_T = int(P_T.shape[1])

    task_drift_l2 = float((P_T.T @ drift_vec.to(torch.float32)).norm().item())
    drift_l2 = float(drift_vec.norm().item())

    per_basis: dict[str, Any] = {}
    for name, topo in bank_topos.items():
        J_diag = diag_jacobian(topo, z_true)  # (n_params,)
        I_diag = (J_diag.pow(2) / (sigma_obs ** 2)).to(torch.float64)
        sigma_post_sq = 1.0 / (I_diag + tau_prior)
        sigma_post = sigma_post_sq.sqrt()

        # Likelihood dominance: #dims where I_ii > tau_prior.
        lik_dom_frac = float(((I_diag > tau_prior).to(torch.float32)).mean().item())

        # Full-dim predicted residual L2.
        full_resid_l2 = float(sigma_post_sq.sum().sqrt().item())

        # Task-subspace projection of Σ_post = diag(sigma_post²):
        #   (P_T^T Σ_post P_T)_kk = Σ_i (P_Tki)² σ_post_ii²
        P32 = P_T.to(torch.float32)
        sps32 = sigma_post_sq.to(torch.float32)
        # (k, n_params) * (n_params,) broadcast → (k, n_params) then sum over params
        task_post_diag = (P32.T.pow(2) * sps32.unsqueeze(0)).sum(dim=1)
        task_resid_l2 = float(task_post_diag.sum().sqrt().item())

        # Cal *could* recover iff task_resid_l2 << task_drift_l2.
        # Margin ratio < 1 is good (recovery possible).
        margin_ratio = task_resid_l2 / max(task_drift_l2, 1e-12)

        per_basis[name] = {
            "J_abs_mean": float(J_diag.abs().mean().item()),
            "J_abs_median": float(J_diag.abs().median().item()),
            "J_abs_max": float(J_diag.abs().max().item()),
            "I_diag_mean": float(I_diag.mean().item()),
            "I_diag_median": float(I_diag.median().item()),
            "tau_prior": float(tau_prior),
            "lik_dominant_frac": lik_dom_frac,
            "sigma_post_mean": float(sigma_post.mean().item()),
            "sigma_post_median": float(sigma_post.median().item()),
            "full_resid_predicted_l2": full_resid_l2,
            "task_resid_predicted_l2": task_resid_l2,
            "margin_ratio": margin_ratio,
        }

    return {
        "window": int(w),
        "sigma_prior": float(sigma_prior),
        "drift_l2": drift_l2,
        "task_drift_l2": task_drift_l2,
        "k_task": k_T,
        "top_eig": pt_info["eig_top"],
        "per_basis": per_basis,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=str, default="dataset_tmp")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--val-n", type=int, default=128,
                        help="samples for P_T gradient covariance (CPU affordable)")
    parser.add_argument("--task-basis-tau", type=float, default=0.95)
    parser.add_argument("--n-windows", type=int, default=50)
    parser.add_argument("--step-std-rad", type=float, default=0.03)
    parser.add_argument("--obs-sigma", type=float, default=0.01)
    parser.add_argument("--drift-seed-base", type=int, default=4242)
    parser.add_argument("--seed-idx", type=int, default=0,
                        help="matches sid in smoke_50w_methods (default 0)")
    parser.add_argument("--lambda-offset-nm", type=float, default=0.5)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    K = int(ckpt["kernel_size"])
    Cout = int(ckpt["out_channels"])
    n_classes = int(ckpt["n_classes"])

    topology = build_pcnn_conv_topology(
        in_channels=1, out_channels=Cout, kernel_size=K, padding=K // 2,
        device=device,
    )
    model = HybridPCNNClassifier(topology, n_classes=n_classes).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    z_ref = model.ideal_params.detach().clone().to(device)
    n_params = z_ref.numel()

    bank_topo_orig = PCNNBankTopology(
        n_weights=n_params,
        physics=topology.physics,
        lambda_grid_m=topology.lambda_grid_m.repeat(Cout).to(device),
    )
    shift = args.lambda_offset_nm * 1e-9
    bank_topo_shift = PCNNBankTopology(
        n_weights=n_params,
        physics=topology.physics,
        lambda_grid_m=(bank_topo_orig.lambda_grid_m + shift).contiguous(),
    )
    bank_topos = {"original": bank_topo_orig, "sign_breaking": bank_topo_shift}

    pretrain_seed = int(ckpt["pretrain_seed"])
    val_data = load_mnist_subset(
        args.dataset_root, train=True,
        n_samples=args.val_n, seed=pretrain_seed + 1,
    )
    val_x = val_data.x.to(device)
    val_y = val_data.y.to(device)

    # Reproduce the 50w drift trajectory with the same seed as the Nandi run.
    drift_rng = torch.Generator().manual_seed(args.drift_seed_base + args.seed_idx)
    traj = sample_brownian_drift(
        args.step_std_rad, n_params, args.n_windows, drift_rng
    ).to(device)

    print(f"CRLB diagnostic: K={K} Cout={Cout} n_params={n_params} device={device}")
    print(f"windows probed: {WINDOWS_PROBED}")
    print(f"σ_obs={args.obs_sigma:.4f}  σ_step={args.step_std_rad:.4f}  "
          f"Δλ={args.lambda_offset_nm:.2f} nm")

    windows_out = []
    for w in WINDOWS_PROBED:
        if w >= args.n_windows:
            continue
        z_true = z_ref + traj[w]
        row = diagnose_at_window(
            w=w,
            z_ref=z_ref, z_true=z_true,
            bank_topos=bank_topos,
            model=model,
            val_x=val_x, val_y=val_y,
            sigma_obs=args.obs_sigma,
            sigma_step=args.step_std_rad,
            task_basis_n=args.val_n,
            task_basis_tau=args.task_basis_tau,
        )
        windows_out.append(row)

        print(f"\n== w={w}  drift_l2={row['drift_l2']:.4f}  "
              f"task_drift={row['task_drift_l2']:.4f}  k_T={row['k_task']} ==")
        print(f"  σ_prior = {row['sigma_prior']:.4f}  "
              f"τ_prior = {row['per_basis']['original']['tau_prior']:.2f}")
        for name, pb in row["per_basis"].items():
            print(
                f"  [{name:14s}] "
                f"|J|̄={pb['J_abs_mean']:.2e}  "
                f"I_med={pb['I_diag_median']:.2e}  "
                f"lik_dom={pb['lik_dominant_frac']*100:5.1f}%  "
                f"σ_post̄={pb['sigma_post_mean']:.4f}  "
                f"task_resid={pb['task_resid_predicted_l2']:.4f}  "
                f"margin={pb['margin_ratio']:.3f}"
            )

    out = {
        "checkpoint": str(args.checkpoint),
        "architecture": ckpt["architecture"],
        "kernel_size": K,
        "out_channels": Cout,
        "n_params": int(n_params),
        "n_windows": int(args.n_windows),
        "step_std_rad": float(args.step_std_rad),
        "obs_sigma": float(args.obs_sigma),
        "lambda_offset_nm": float(args.lambda_offset_nm),
        "drift_seed_base": int(args.drift_seed_base),
        "seed_idx": int(args.seed_idx),
        "val_n": int(args.val_n),
        "task_basis_tau": float(args.task_basis_tau),
        "windows_probed": list(WINDOWS_PROBED),
        "windows": windows_out,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.output}")

    # Human-readable verdict table.
    print("\n=== Verdict: margin_ratio = task_resid / task_drift (≪1 good, ≳1 CRLB) ===")
    hdr = f"{'w':>3}  {'drift_T':>8}"
    for name in ("original", "sign_breaking"):
        hdr += f"  {'resid_'+name[:5]:>12}  {'margin_'+name[:5]:>12}"
    print(hdr)
    for r in windows_out:
        row = f"{r['window']:>3}  {r['task_drift_l2']:>8.4f}"
        for name in ("original", "sign_breaking"):
            pb = r["per_basis"][name]
            row += f"  {pb['task_resid_predicted_l2']:>12.4f}  {pb['margin_ratio']:>12.3f}"
        print(row)


if __name__ == "__main__":
    main()

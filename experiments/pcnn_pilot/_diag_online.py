"""Phase-1 online-filter diagnostics — runs the iekf-sign pipeline but saves
per-window ẑ, z_true, and computes:
  * A1 exact NIS/NEES (innovation-based, not just ||res||²/||σ||²)
  * A2 oracle-start variant (first window seeded with z_true)
  * A3 α_cross(P_T(ẑ), P_T(z_true)), also ⟨ẑ-z_ref, z_true-z_ref⟩ cosine

Writes a JSON of diagnostics and a .npz of the underlying z vectors.

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot._diag_online \
        --checkpoint outputs/pcnn_pilot_hybrid/classifier.pt \
        --output-dir outputs/pcnn_pilot_hybrid/opt_smoke/diag_online \
        --n-windows 30 --lambda-offset-nm 1.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.calibrator import build_pcnn_conv_topology
from src.calibrator.pcnn import PCNNBankTopology, pcnn_bank_weight_vector
from src.priors.pcnn_fabrication import build_pcnn_fabrication_prior
from src.tasks.classification.pcnn_mnist import HybridPCNNClassifier
from src.tasks.mnist_classification import load_mnist_subset, MNISTSubset, evaluate_accuracy

from experiments.pcnn_pilot.smoke_50w_methods import compute_task_basis


def _iekf_step(
    probe_bank_topo, z_true, prior_mean, prior_var, obs_sigma, obs_gen,
    n_iekf_iter=3, tol=1e-6,
):
    """Closed-form diagonal IEKF, returns (ẑ, post_var, F_obs, innovation_final, S_final, J_diag)."""
    device = z_true.device
    with torch.no_grad():
        F_true = pcnn_bank_weight_vector(probe_bank_topo, z_true)
        F_obs = F_true + obs_sigma * torch.randn(
            F_true.shape, generator=obs_gen, dtype=F_true.dtype, device=device,
        )
    z_lin = prior_mean.detach().clone()
    sigma2 = obs_sigma ** 2
    post_var = None
    J_diag = None
    for _ in range(n_iekf_iter):
        z_req = z_lin.detach().clone().requires_grad_(True)
        Fv = pcnn_bank_weight_vector(probe_bank_topo, z_req)
        (J_diag,) = torch.autograd.grad(Fv.sum(), z_req)
        F_pred = Fv.detach()
        J_diag = J_diag.detach()
        innov = F_obs - F_pred - J_diag * (prior_mean - z_lin)
        post_prec = (1.0 / prior_var) + J_diag.pow(2) / sigma2
        post_var = 1.0 / post_prec
        z_cand = prior_mean + post_var * J_diag * innov / sigma2
        delta = (z_cand - z_lin).abs().max().item()
        z_lin = z_cand.detach().clone()
        if delta < tol:
            break
    # Final innovation for NIS: y - h(ẑ), with S = J·P_post·Jᵀ + σ²I (diagonal form)
    with torch.no_grad():
        F_hat = pcnn_bank_weight_vector(probe_bank_topo, z_lin)
    innov_final = (F_obs - F_hat).detach()
    # S_diag for diagonal (since J_diag) : S_ii = J_ii² · post_var_ii + σ²
    S_diag = J_diag.pow(2) * post_var + sigma2
    return z_lin.detach(), post_var.detach(), F_obs.detach(), innov_final, S_diag, J_diag.detach()


def subspace_alignment(A: torch.Tensor, B: torch.Tensor) -> float:
    """α_cross = (1/min(kA,kB)) · Σ σ_i(A^T B) where A,B have orthonormal cols."""
    M = A.T @ B  # (kA, kB)
    sig = torch.linalg.svdvals(M)
    return float(sig.mean().item())


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na = torch.linalg.vector_norm(a)
    nb = torch.linalg.vector_norm(b)
    if na.item() * nb.item() == 0:
        return 0.0
    return float((a @ b).item() / (na.item() * nb.item()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=str, default="dataset_tmp")
    parser.add_argument("--n-windows", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--obs-sigma", type=float, default=0.01)
    parser.add_argument("--step-std-rad", type=float, default=0.03)
    parser.add_argument("--lambda-offset-nm", type=float, default=1.0)
    parser.add_argument("--val-n", type=int, default=256)
    parser.add_argument("--task-basis-batch", type=int, default=32)
    parser.add_argument("--task-basis-tau", type=float, default=0.90)
    parser.add_argument("--iekf-iter", type=int, default=3)
    parser.add_argument("--oracle-start", action="store_true", default=False,
                        help="A2: seed w=0 with z_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    K = int(ckpt["kernel_size"])
    Cout = int(ckpt["out_channels"])
    n_classes = int(ckpt["n_classes"])
    topology = build_pcnn_conv_topology(
        in_channels=1, out_channels=Cout, kernel_size=K, padding=K // 2,
    )
    model = HybridPCNNClassifier(topology, n_classes=n_classes, seed=int(ckpt["pretrain_seed"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    z_ref = model.ideal_params.detach().clone().to(device)
    n_params = int(z_ref.numel())
    fab_std = z_ref.new_full((1,), 0.183)
    # Build bank topo (single-λ, tiled across all rings as in smoke_50w_methods)
    bank_topo = PCNNBankTopology(
        n_weights=n_params,
        physics=topology.physics,
        lambda_grid_m=topology.lambda_grid_m.repeat(Cout).to(device).contiguous(),
    )
    # Probe bank (λ + Δλ)
    shift = args.lambda_offset_nm * 1e-9
    probe_bank_topo = PCNNBankTopology(
        n_weights=bank_topo.n_weights,
        physics=bank_topo.physics,
        lambda_grid_m=(bank_topo.lambda_grid_m + shift).contiguous(),
    )
    sigma_fab_used = 0.183

    pretrain_seed = int(ckpt["pretrain_seed"])
    test_data = load_mnist_subset(args.dataset_root, train=False, n_samples=2000, seed=pretrain_seed)
    val_data  = load_mnist_subset(args.dataset_root, train=True,  n_samples=args.val_n, seed=pretrain_seed+1)
    test_data = MNISTSubset(x=test_data.x.to(device), y=test_data.y.to(device))
    val_x = val_data.x.to(device); val_y = val_data.y.to(device)

    acc_oracle = float(evaluate_accuracy(model, test_data, z_ref))

    # Drift trajectory
    traj_gen = torch.Generator().manual_seed(args.seed * 1000 + 1)
    traj = []
    cur = torch.zeros(n_params, device=device)
    for _ in range(args.n_windows):
        cur = cur + args.step_std_rad * torch.randn(n_params, generator=traj_gen, device=device)
        traj.append(cur.clone())

    obs_gen = torch.Generator().manual_seed(args.seed * 1000 + 7)

    # State
    prev_post_mean = None
    prev_post_var  = None

    rows = []
    z_hat_list = []
    z_true_list = []
    innov_norm_list = []

    for w in range(args.n_windows):
        z_true_w = z_ref + traj[w]

        if prev_post_mean is None:
            if args.oracle_start:
                prior_mean = z_true_w.clone()
                prior_std = torch.full((n_params,), sigma_fab_used, device=device)
            else:
                prior_mean = z_ref.clone()
                prior_std = torch.full((n_params,), sigma_fab_used, device=device)
        else:
            floor_var = 1.0 * (args.step_std_rad ** 2)
            prior_var = (prev_post_var + args.step_std_rad ** 2).clamp_min(floor_var)
            prior_mean = prev_post_mean.clone()
            prior_std = prior_var.sqrt()

        z_hat, post_var, F_obs, innov, S_diag, J_diag = _iekf_step(
            probe_bank_topo=probe_bank_topo,
            z_true=z_true_w,
            prior_mean=prior_mean,
            prior_var=prior_std.pow(2),
            obs_sigma=args.obs_sigma,
            obs_gen=obs_gen,
            n_iekf_iter=args.iekf_iter,
        )
        post_std = post_var.sqrt()

        # NIS = innov^T S^-1 innov  (diag S)
        nis = float((innov.pow(2) / S_diag).sum().item())
        nis_dof = int(innov.numel())

        # NEES = (ẑ - z_true)^T P^-1 (ẑ - z_true)   (diag P)
        err = z_hat - z_true_w
        nees = float((err.pow(2) / post_var).sum().item())
        nees_dof = int(err.numel())

        # Subspace alignment:  need P_T(ẑ), P_T(z_true)
        P_T_hat, _ = compute_task_basis(model, val_x, val_y, z_hat, n_samples=args.task_basis_batch, tau=args.task_basis_tau)
        P_T_tru, _ = compute_task_basis(model, val_x, val_y, z_true_w, n_samples=args.task_basis_batch, tau=args.task_basis_tau)
        alpha = subspace_alignment(P_T_hat, P_T_tru)

        # Cosine of (ẑ-z_ref) vs (z_true-z_ref) = direction agreement
        cos_dir = cosine(z_hat - z_ref, z_true_w - z_ref)

        # Residual / drift magnitudes
        res_l2    = float(torch.linalg.vector_norm(err).item())
        drift_l2  = float(torch.linalg.vector_norm(traj[w]).item())
        hat_l2    = float(torch.linalg.vector_norm(z_hat - z_ref).item())
        post_std_mean = float(post_std.mean().item())

        rows.append({
            "w": w,
            "nis": nis, "nis_dof": nis_dof,
            "nees": nees, "nees_dof": nees_dof,
            "nis_per_dof": nis / max(nis_dof, 1),
            "nees_per_dof": nees / max(nees_dof, 1),
            "alpha_cross_P_T": alpha,
            "k_task_hat": int(P_T_hat.shape[1]),
            "k_task_true": int(P_T_tru.shape[1]),
            "cos_z_direction": cos_dir,
            "residual_l2": res_l2,
            "drift_l2": drift_l2,
            "hat_shift_l2": hat_l2,
            "post_std_mean": post_std_mean,
        })
        z_hat_list.append(z_hat.cpu().numpy())
        z_true_list.append(z_true_w.cpu().numpy())
        innov_norm_list.append(float(torch.linalg.vector_norm(innov).item()))

        print(f"w={w:>2}  NIS/dof={nis/nis_dof:.2f}  NEES/dof={nees/nees_dof:.2f}  "
              f"αP_T={alpha:.3f}  cos(dir)={cos_dir:+.3f}  res={res_l2:.3f}  drift={drift_l2:.3f}")

        prev_post_mean = z_hat.clone()
        prev_post_var  = post_var.clone()

    label = "oracle_start" if args.oracle_start else "normal_start"
    out = args.output_dir / f"diag_{label}.json"
    with open(out, "w") as f:
        json.dump({"args": vars(args) | {"output_dir": str(args.output_dir),
                                          "checkpoint": str(args.checkpoint)},
                   "oracle_acc": acc_oracle,
                   "sigma_fab_used": sigma_fab_used,
                   "rows": rows}, f, indent=2, default=str)
    np.savez(args.output_dir / f"diag_{label}_vectors.npz",
             z_hat=np.stack(z_hat_list), z_true=np.stack(z_true_list))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

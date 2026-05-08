"""Information-geometry decisive test: overlap between task-sensitive and
observation-identifiable subspaces.

Question this answers:
  Given identity-probe intensity observation at z_true(w=20), is the
  MNIST-sensitive subspace (top eigvectors of ∂²CE/∂z²) contained in
  the FIM null-space (unobservable directions)?

  If ρ_top large  → geometric mismatch; K=16 intensity-only CANNOT
                    reach oracle in principle (paper must reframe).
  If ρ_top small  → geometric alignment exists; remaining gap is
                    algorithmic (multi-start VI, etc.).

Decision rule:
  ρ_top ≤ 0.10: algorithmic ceiling — pursue multi-start fix.
  ρ_top ≥ 0.50: geometric ceiling — K=16 setup is not oracle-compatible;
                reframe §2.3 as identifiability-bounded calibration.
  0.10 < ρ_top < 0.50: hybrid — multi-start + widen K.

Computes at w=20 with z_true:
  FIM   = Jᵀ Σ_obs⁻¹ J      where J = ∂(|U E|²)/∂z, 256×240
  H_acc = ∂²CE/∂z²          via autograd, 240×240
  overlap[i,j] = <eigvec_H[i], eigvec_FIM[j]>²
  ρ_top(k)   = Σ_{i≤k_top, j≤(240−r)} overlap[i,j]   (i top H, j bottom FIM)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.calibrator.clements import (
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)
from src.tasks.mnist_classification import (
    HybridClementsClassifier,
    load_mnist_test_val_split,
)


def build_probe_bank(n_modes: int, kind: str) -> torch.Tensor:
    """Return probe bank as (n_modes, n_probes) complex64 (columns = probes).

    kind:
      'identity'       : N standard basis probes.  n_probes = N
      'phase_diverse'  : identity + (e_1+e_j)/√2 + (e_1+i·e_j)/√2 for j≥2.
                         n_probes = 3N−2 (= 46 at N=16).
                         Proposition 1: recovers U up to left-diag gauge D,
                         so |DUx|² = |Ux|² ∀ x.
    """
    if kind == "identity":
        return torch.eye(n_modes, dtype=torch.complex64)
    if kind == "phase_diverse":
        probes = [torch.eye(n_modes, dtype=torch.complex64)]  # N identity
        anchor = 0  # anchor index (e_1 in doc; zero-indexed here)
        for j in range(1, n_modes):
            e_a = torch.zeros(n_modes, dtype=torch.complex64)
            e_j = torch.zeros(n_modes, dtype=torch.complex64)
            e_a[anchor] = 1.0
            e_j[j] = 1.0
            plus_col = (e_a + e_j) / math.sqrt(2.0)
            quad_col = (e_a + 1j * e_j) / math.sqrt(2.0)
            probes.append(plus_col.unsqueeze(1))
            probes.append(quad_col.unsqueeze(1))
        return torch.cat(probes, dim=1)  # (N, 3N-2)
    raise ValueError(f"unknown probe kind {kind!r}")


def compute_jacobian_intensity(mesh, z, E_in):
    """J = ∂vec(|U(z)@E_in|²)/∂z at z. Shape (n_modes·n_probes, n_params)."""
    def f(z_):
        U = clements_unitary(mesh, z_)
        I = intensity_from_unitary(U, E_in)
        return I.reshape(-1)
    J = torch.autograd.functional.jacobian(f, z, create_graph=False, vectorize=True)
    return J


def compute_hessian_taskloss(model, z, x, y, batch_size=128):
    """H = ∂² mean_CE(val) / ∂z². Summed over mini-batches to control memory.

    Shape (n_params, n_params).
    """
    z_req = z.detach().clone().requires_grad_(False)
    n = x.shape[0]
    H_accum = torch.zeros(z_req.shape[0], z_req.shape[0], dtype=torch.float32)
    total_weight = 0
    for i in range(0, n, batch_size):
        xb = x[i:i + batch_size]
        yb = y[i:i + batch_size]
        b = xb.shape[0]

        def loss_fn(zz):
            logits = model(xb, params=zz)
            return F.cross_entropy(logits, yb, reduction="mean")

        H_b = torch.autograd.functional.hessian(
            loss_fn, z_req, create_graph=False, vectorize=True
        )
        H_accum = H_accum + H_b * float(b)
        total_weight += b
    return H_accum / float(total_weight)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path,
                    default=Path("outputs/task_recovery_hybrid_kscan/seed_000_K001.json"))
    ap.add_argument("--ckpt", type=Path,
                    default=Path("outputs/task_recovery_hybrid_dr/classifier.pt"))
    ap.add_argument("--dataset-root", type=Path, default=Path("/Users/fans/code/dataset"))
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--val-n", type=int, default=500,
                    help="MNIST val samples for Hessian (kept small for speed)")
    ap.add_argument("--n-modes", type=int, default=16)
    ap.add_argument("--sigma-read", type=float, default=0.02)
    ap.add_argument("--shot-coeff", type=float, default=4.0e-3)
    ap.add_argument("--rank-rel-tol", type=float, default=1.0e-6,
                    help="eigenvalue threshold for rank(FIM) = λ/λ_max > rel_tol")
    ap.add_argument("--k-top-list", type=int, nargs="+", default=[5, 10, 20, 40],
                    help="top-k eigenvectors of H_acc to include in ρ_top")
    ap.add_argument("--hess-batch", type=int, default=64)
    ap.add_argument("--probe-bank", type=str, default="identity",
                    choices=["identity", "phase_diverse"],
                    help="identity (K=N) or phase_diverse (K=3N-2)")
    args = ap.parse_args()

    # ---------------- load records, z_true ----------------
    with open(args.records, "r", encoding="utf-8") as f:
        recs = json.load(f)
    rec = next(r for r in recs if int(r["window"]) == args.window)
    z_true = torch.tensor(rec["z_true"], dtype=torch.float32)
    z_ref = torch.tensor(recs[0]["z_ref"], dtype=torch.float32)
    print(f"w={args.window}  ||z_true-z_ref||={float((z_true-z_ref).norm()):.4f}  "
          f"rms={float((z_true-z_ref).pow(2).mean().sqrt()):.4f}")

    mesh = build_clements_mesh(args.n_modes)

    # ---------------- Build probe bank ----------------
    E_in = build_probe_bank(args.n_modes, args.probe_bank)
    n_probes = E_in.shape[1]
    print(f"\n[probes] kind={args.probe_bank}  shape={tuple(E_in.shape)}  "
          f"n_observations = {args.n_modes * n_probes}")

    # ---------------- FIM at z_true ----------------
    print(f"\n[FIM] computing J = ∂I/∂z ...", flush=True)
    t0 = time.time()
    z_detached = z_true.detach().clone().requires_grad_(True)
    J = compute_jacobian_intensity(mesh, z_detached, E_in)
    print(f"      J shape={tuple(J.shape)}  wall={time.time()-t0:.1f}s")

    # Σ_obs diagonal: σ_read² + shot_coeff · I_clean  (shot variance)
    with torch.no_grad():
        U_true = clements_unitary(mesh, z_true)
        I_clean = intensity_from_unitary(U_true, E_in).reshape(-1)
    sigma2 = args.sigma_read ** 2 + args.shot_coeff * I_clean.clamp_min(0.0)
    print(f"      Σ_obs range: [{sigma2.min():.2e}, {sigma2.max():.2e}]")

    # FIM = Jᵀ diag(1/σ²) J
    W = 1.0 / sigma2  # (n_modes²,)
    FIM = (J.T * W) @ J  # (n_params, n_params)
    FIM = 0.5 * (FIM + FIM.T)
    lam_F, Q_F = torch.linalg.eigh(FIM)
    # ascending — flip so [0] is largest
    lam_F = lam_F.flip(0)
    Q_F = Q_F.flip(1)
    lam_F_max = float(lam_F[0])
    r_FIM = int((lam_F > args.rank_rel_tol * lam_F_max).sum().item())
    print(f"      rank(FIM) ({args.rank_rel_tol} rel) = {r_FIM}/{args.n_modes * args.n_modes * 1 if False else FIM.shape[0]}")
    print(f"      top-5 λ_FIM: {lam_F[:5].tolist()}")
    print(f"      bot-5 λ_FIM: {lam_F[-5:].tolist()}")

    # ---------------- Load classifier, val set ----------------
    print(f"\n[TASK] loading classifier ...", flush=True)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = HybridClementsClassifier(mesh, n_classes=int(ckpt["n_classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _, val = load_mnist_test_val_split(
        str(args.dataset_root),
        test_n=2000, val_n=args.val_n, seed=int(ckpt["pretrain_seed"]),
    )
    print(f"      val set: x={tuple(val.x.shape)}  y={tuple(val.y.shape)}")

    # ---------------- H_task at z_true on val ----------------
    print(f"\n[H_acc] computing Hessian of mean CE (this is the slow step) ...", flush=True)
    t0 = time.time()
    H_task = compute_hessian_taskloss(
        model, z_true, val.x, val.y, batch_size=args.hess_batch
    )
    print(f"       H shape={tuple(H_task.shape)}  wall={time.time()-t0:.1f}s")
    H_task = 0.5 * (H_task + H_task.T)
    lam_H, Q_H = torch.linalg.eigh(H_task)
    lam_H = lam_H.flip(0)
    Q_H = Q_H.flip(1)
    # Only positive eigenvalues matter for "sensitivity" — negative eigvals
    # of a CE Hessian at non-minimum point just mean locally concave directions.
    # We use |λ_H| ordering.
    lam_H_abs = lam_H.abs()
    order = torch.argsort(lam_H_abs, descending=True)
    lam_H_sorted = lam_H[order]
    Q_H_sorted = Q_H[:, order]
    print(f"      top-5 |λ_H|: {lam_H_sorted[:5].tolist()}")
    print(f"      ||H||_F = {float(H_task.norm()):.4f}")

    # ---------------- Overlap matrix ----------------
    # overlap[i, j] = <Q_H_sorted[:, i], Q_F[:, j]>² — both n_params-long vectors
    # i: index into H eigvectors by |λ| descending
    # j: index into F eigvectors by λ descending (so last columns = null space)
    M = Q_H_sorted.T @ Q_F  # (n_params, n_params)
    overlap = M.pow(2)
    # sanity: rows and columns each sum to 1
    row_sum_check = overlap.sum(dim=1)
    col_sum_check = overlap.sum(dim=0)
    print(f"      overlap row-sum range [{row_sum_check.min():.4f}, {row_sum_check.max():.4f}]"
          f"  (should all be ≈ 1)")

    # ρ_top(k_top) = fraction of top-k_top H eigvec energy lying in FIM null-space
    # FIM null-space = columns j = r_FIM ... n_params-1  (smallest eigvalues)
    n_params = FIM.shape[0]
    null_cols = slice(r_FIM, n_params)  # bottom (n_params - r_FIM) cols
    rho_per_k = {}
    for k_top in args.k_top_list:
        # sum overlap over H-rows 0..k_top-1 and F-cols in null_cols, divided by k_top
        # (average fraction per top H eigvec that sits in F null-space)
        rho = float(overlap[:k_top, null_cols].sum().item() / max(k_top, 1))
        rho_per_k[str(k_top)] = rho
        print(f"      ρ_top({k_top:3d}) = {rho:.4f}   "
              f"(avg over top-{k_top} H-eigvecs of their energy in FIM null-space "
              f"[{r_FIM}..{n_params-1}])")

    # Per-direction cumulative alignment chart (top-40 H eigvecs)
    print(f"\n      per-top-k(H) → FIM-null energy profile:")
    print(f"      {'k':>3}  {'λ_H/λ_H[0]':>10}  {'energy_in_null':>14}  {'energy_in_obs':>13}")
    for i in range(min(40, n_params)):
        null_frac = float(overlap[i, null_cols].sum().item())
        obs_frac = float(overlap[i, :r_FIM].sum().item())
        lam_ratio = float(lam_H_sorted[i] / lam_H_sorted[0])
        print(f"      {i:3d}  {lam_ratio:>10.3e}  {null_frac:>14.4f}  {obs_frac:>13.4f}")

    # ---------------- Decision ----------------
    # Primary metric: ρ_top(10) — average of top-10 H eigvecs' energy in FIM null
    rho_primary = rho_per_k.get("10", rho_per_k[str(args.k_top_list[0])])
    if rho_primary >= 0.50:
        verdict = ("GEOMETRIC CEILING — task-sensitive subspace is largely "
                   "unobservable from K=16 intensity probes. §2.3 cannot reach "
                   "oracle acc at K=16; reframe or widen K.")
    elif rho_primary <= 0.10:
        verdict = ("ALGORITHMIC CEILING — task-sensitive subspace is observable. "
                   "Gap to oracle is optimization/posterior-mean bias; "
                   "multi-start VI viable.")
    else:
        verdict = ("HYBRID — partial mismatch. multi-start alone insufficient; "
                   "also needs K widening or task-aware probe design.")

    print(f"\n=== VERDICT ===")
    print(f"rank(FIM, rel {args.rank_rel_tol}) = {r_FIM}/{n_params}")
    print(f"ρ_top(10) = {rho_primary:.4f}")
    print(f"{verdict}")

    out = {
        "window": args.window,
        "z_true_vs_ref_rms": float((z_true - z_ref).pow(2).mean().sqrt().item()),
        "rank_FIM": r_FIM,
        "n_params": n_params,
        "lam_FIM_top5": lam_F[:5].tolist(),
        "lam_FIM_bot5": lam_F[-5:].tolist(),
        "lam_H_top5_signed": lam_H_sorted[:5].tolist(),
        "H_frobenius": float(H_task.norm().item()),
        "rho_per_k_top": rho_per_k,
        "verdict": verdict,
        "params": {
            "sigma_read": args.sigma_read,
            "shot_coeff": args.shot_coeff,
            "rank_rel_tol": args.rank_rel_tol,
            "val_n": args.val_n,
        },
    }
    out_path = args.records.parent / f"diag_fim_vs_hess_offline_w{args.window:03d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

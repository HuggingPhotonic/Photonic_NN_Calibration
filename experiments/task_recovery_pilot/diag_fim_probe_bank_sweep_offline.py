"""Sweep FIM / ρ_top across probe banks — tests Proposition 1 of the math doc.

Rationale
---------
Previous FIM diagnostic (identity-16) found ρ_top(10)=0.153 — 15% of task-
sensitive energy in the FIM null-space, a geometric ceiling on oracle recovery.

Math doc §3 claims that with 3N−2 anchor-based phase-diverse probes:
    {e_j}_{j=1..N}  ∪  {(e_1+e_j)/√2}_{j=2..N}  ∪  {(e_1+ie_j)/√2}_{j=2..N}
one can recover U to output-phase gauge (Û = D·U), and since |D·U·x|² = |U·x|²
for all x, task-relevant operator is fully identifiable.

If true, rank(FIM) should jump from 116 to ~224 (=240-16, since 16 output
phases remain a true gauge degree of freedom), and ρ_top should → 0.

We compare three banks at matched noise level:
    identity-16       baseline (K=16)
    adjacent-46       our existing pair-sum + quadrature extended to K=46
                      (adjacent pairs: e_i + {1,i}·e_{i+1})
    anchor-46         Proposition 1's exact form (anchor pairs: e_1 + {1,i}·e_j)

Decision
--------
  anchor-46 ρ_top(10) < 0.02 AND rank ≥ 220 → Proposition 1 validated;
    §2.3 framing becomes "phase-diverse probes achieve operator identifiability"
  anchor-46 ρ_top(10) > 0.05 → Proposition 1 insufficient; need task-aware design
  adjacent-46 matches anchor-46 → anchor choice irrelevant, only phase-diversity
    matters
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.calibrator.clements import build_clements_mesh, clements_unitary
from src.tasks.mnist_classification import (
    HybridClementsClassifier,
    load_mnist_test_val_split,
)


# ---- Probe banks (each returns a (K, N) complex matrix, rows = probes) ----

def build_identity(n: int) -> torch.Tensor:
    return torch.eye(n, dtype=torch.complex64)


def build_anchor_phase_diverse(n: int) -> torch.Tensor:
    """Proposition 1: {e_j} ∪ {(e_1+e_j)/√2} ∪ {(e_1+i·e_j)/√2} for j=2..N.
    Total = N + 2(N−1) = 3N−2 probes.
    """
    probes = [torch.eye(n, dtype=torch.complex64)]
    sqrt2 = 2 ** 0.5
    e1 = torch.zeros(n, dtype=torch.complex64); e1[0] = 1.0
    real_pairs = []
    quad_pairs = []
    for j in range(1, n):
        ej = torch.zeros(n, dtype=torch.complex64); ej[j] = 1.0
        real_pairs.append((e1 + ej) / sqrt2)
        quad_pairs.append((e1 + 1j * ej) / sqrt2)
    return torch.cat([probes[0], torch.stack(real_pairs), torch.stack(quad_pairs)], dim=0)


def build_adjacent_phase_diverse(n: int) -> torch.Tensor:
    """Adjacent-pair analogue: {e_j} ∪ {(e_i+e_{i+1})/√2} ∪ {(e_i+i·e_{i+1})/√2}.
    Matches K=46 budget with our existing diag_adaptive_probe construction
    (extended beyond K=16). Tests whether anchor choice matters vs just
    phase diversity.
    """
    probes = [torch.eye(n, dtype=torch.complex64)]
    sqrt2 = 2 ** 0.5
    real_pairs = []
    quad_pairs = []
    for i in range(n - 1):
        ei = torch.zeros(n, dtype=torch.complex64); ei[i] = 1.0
        ej = torch.zeros(n, dtype=torch.complex64); ej[i + 1] = 1.0
        real_pairs.append((ei + ej) / sqrt2)
        quad_pairs.append((ei + 1j * ej) / sqrt2)
    return torch.cat([probes[0], torch.stack(real_pairs), torch.stack(quad_pairs)], dim=0)


PROBE_BANKS = {
    "identity-16":  build_identity,
    "anchor-46":    build_anchor_phase_diverse,
    "adjacent-46":  build_adjacent_phase_diverse,
}


# ---- Forward model & Jacobian ----

def intensity_from_probes(mesh, z, probes):
    """Given probes (K, N) complex, compute I = |probes @ U(z).T|² ∈ (K, N)."""
    U = clements_unitary(mesh, z)
    out = probes @ U.T  # (K, N) complex
    return out.real.pow(2) + out.imag.pow(2)  # (K, N) real


def compute_jacobian_intensity(mesh, z, probes):
    """J = ∂vec(I)/∂z at z. Shape (K·N, n_params)."""
    def f(z_):
        I = intensity_from_probes(mesh, z_, probes)
        return I.reshape(-1)
    return torch.autograd.functional.jacobian(f, z, create_graph=False, vectorize=True)


# ---- Task Hessian (re-uses pattern from diag_fim_vs_task_hessian_offline) ----

def compute_hessian_taskloss(model, z, x, y, batch_size=64):
    z_req = z.detach().clone().requires_grad_(False)
    n = x.shape[0]
    H_accum = torch.zeros(z_req.shape[0], z_req.shape[0], dtype=torch.float32)
    total_weight = 0
    for i in range(0, n, batch_size):
        xb, yb = x[i:i + batch_size], y[i:i + batch_size]
        b = xb.shape[0]
        def loss_fn(zz):
            return F.cross_entropy(model(xb, params=zz), yb, reduction="mean")
        H_b = torch.autograd.functional.hessian(loss_fn, z_req, vectorize=True)
        H_accum = H_accum + H_b * float(b)
        total_weight += b
    return H_accum / float(total_weight)


# ---- Main diagnostic ----

def analyze_bank(mesh, z_true, probes, sigma_read, shot_coeff, Q_H_sorted,
                 rank_rel_tol, k_top_list, n_params):
    t0 = time.time()
    z_req = z_true.detach().clone().requires_grad_(True)
    J = compute_jacobian_intensity(mesh, z_req, probes)
    with torch.no_grad():
        I_clean = intensity_from_probes(mesh, z_true, probes).reshape(-1)
    sigma2 = sigma_read ** 2 + shot_coeff * I_clean.clamp_min(0.0)
    W = 1.0 / sigma2
    FIM = (J.T * W) @ J
    FIM = 0.5 * (FIM + FIM.T)
    lam_F, Q_F = torch.linalg.eigh(FIM)
    lam_F = lam_F.flip(0); Q_F = Q_F.flip(1)
    lam_F_max = float(lam_F[0])
    r = int((lam_F > rank_rel_tol * lam_F_max).sum().item())
    M = Q_H_sorted.T @ Q_F
    overlap = M.pow(2)
    null_cols = slice(r, n_params)
    rho = {}
    for k in k_top_list:
        rho[str(k)] = float(overlap[:k, null_cols].sum().item() / max(k, 1))
    wall = time.time() - t0
    return {
        "n_probes": probes.shape[0],
        "J_shape": list(J.shape),
        "rank_FIM": r,
        "lam_FIM_top5": lam_F[:5].tolist(),
        "lam_FIM_bot5": lam_F[-5:].tolist(),
        "rho_per_k_top": rho,
        "wall_s": wall,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path,
                    default=Path("outputs/task_recovery_hybrid_kscan/seed_000_K001.json"))
    ap.add_argument("--ckpt", type=Path,
                    default=Path("outputs/task_recovery_hybrid_dr/classifier.pt"))
    ap.add_argument("--dataset-root", type=Path, default=Path("/Users/fans/code/dataset"))
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--val-n", type=int, default=500)
    ap.add_argument("--n-modes", type=int, default=16)
    ap.add_argument("--sigma-read", type=float, default=0.02)
    ap.add_argument("--shot-coeff", type=float, default=4.0e-3)
    ap.add_argument("--rank-rel-tol", type=float, default=1.0e-6)
    ap.add_argument("--k-top-list", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--banks", type=str, nargs="+",
                    default=["identity-16", "anchor-46", "adjacent-46"],
                    choices=list(PROBE_BANKS.keys()))
    args = ap.parse_args()

    with open(args.records, "r", encoding="utf-8") as f:
        recs = json.load(f)
    rec = next(r for r in recs if int(r["window"]) == args.window)
    z_true = torch.tensor(rec["z_true"], dtype=torch.float32)
    z_ref = torch.tensor(recs[0]["z_ref"], dtype=torch.float32)
    print(f"w={args.window}  rms(z_true-z_ref)={float((z_true-z_ref).pow(2).mean().sqrt()):.4f}")

    mesh = build_clements_mesh(args.n_modes)
    n_params = mesh.n_params

    # ---- Compute H_task ONCE — probe-bank independent ----
    print(f"\n[H_acc] computing task Hessian ONCE (independent of probe bank) ...", flush=True)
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
    t0 = time.time()
    H_task = compute_hessian_taskloss(model, z_true, val.x, val.y)
    print(f"        H_task shape={tuple(H_task.shape)}  wall={time.time()-t0:.1f}s")
    H_task = 0.5 * (H_task + H_task.T)
    lam_H, Q_H = torch.linalg.eigh(H_task)
    lam_H = lam_H.flip(0); Q_H = Q_H.flip(1)
    order = torch.argsort(lam_H.abs(), descending=True)
    Q_H_sorted = Q_H[:, order]
    lam_H_sorted = lam_H[order]
    print(f"        top-5 |λ_H|: {lam_H_sorted[:5].tolist()}")

    # ---- Sweep probe banks ----
    results = {}
    print(f"\n=== probe-bank sweep ===")
    print(f"{'bank':>16} {'K':>4} {'rank':>5}/{'d':<4} {'ρ(5)':>7} {'ρ(10)':>7} "
          f"{'ρ(20)':>7} {'ρ(40)':>7} {'λ_F[0]':>10} {'λ_F[-1]':>11}")
    for bank_name in args.banks:
        probes = PROBE_BANKS[bank_name](args.n_modes)
        res = analyze_bank(
            mesh, z_true, probes, args.sigma_read, args.shot_coeff,
            Q_H_sorted, args.rank_rel_tol, args.k_top_list, n_params,
        )
        results[bank_name] = res
        k_probes = probes.shape[0]
        print(f"{bank_name:>16} {k_probes:>4} {res['rank_FIM']:>5}/{n_params:<4} "
              f"{res['rho_per_k_top']['5']:>7.4f} {res['rho_per_k_top']['10']:>7.4f} "
              f"{res['rho_per_k_top']['20']:>7.4f} {res['rho_per_k_top']['40']:>7.4f} "
              f"{res['lam_FIM_top5'][0]:>10.1f} {res['lam_FIM_bot5'][-1]:>11.2e}")

    # ---- Decision ----
    print(f"\n=== VERDICT ===")
    if "anchor-46" in results:
        a = results["anchor-46"]
        rho10 = a["rho_per_k_top"]["10"]
        rank = a["rank_FIM"]
        if rho10 < 0.02 and rank >= 220:
            verdict = (f"PROPOSITION 1 VALIDATED: anchor-46 gives rank={rank}/240, "
                       f"ρ_top(10)={rho10:.4f}. §2.3 framing = phase-diverse probe "
                       f"protocol achieves operator identifiability.")
        elif rho10 < 0.05:
            verdict = (f"PARTIAL SUCCESS: anchor-46 gives rank={rank}, ρ_top(10)={rho10:.4f}. "
                       f"Geometric ceiling largely removed but not to zero — consider "
                       f"task-aware probe design (math doc §4).")
        else:
            verdict = (f"PROPOSITION 1 INSUFFICIENT: anchor-46 still gives ρ_top(10)={rho10:.4f}. "
                       f"Phase diversity alone is not enough; Fisher-optimal task-aware "
                       f"design needed.")
        print(verdict)

    # Compare adjacent-46 vs anchor-46: does anchor choice matter?
    if "anchor-46" in results and "adjacent-46" in results:
        a = results["anchor-46"]["rho_per_k_top"]["10"]
        b = results["adjacent-46"]["rho_per_k_top"]["10"]
        if abs(a - b) < 0.01:
            print(f"\nANCHOR CHOICE IRRELEVANT: anchor ρ={a:.4f} ≈ adjacent ρ={b:.4f}. "
                  f"What matters is phase-diversity, not anchor structure.")
        else:
            print(f"\nANCHOR CHOICE MATTERS: anchor ρ={a:.4f} vs adjacent ρ={b:.4f}. "
                  f"Use {'anchor' if a < b else 'adjacent'}.")

    out = {
        "window": args.window,
        "n_params": n_params,
        "val_n": args.val_n,
        "lam_H_top5_signed": lam_H_sorted[:5].tolist(),
        "H_frobenius": float(H_task.norm().item()),
        "banks": results,
        "verdict": verdict if "anchor-46" in results else None,
    }
    out_path = args.records.parent / f"diag_fim_probe_bank_sweep_w{args.window:03d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

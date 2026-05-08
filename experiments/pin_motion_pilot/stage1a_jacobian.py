"""Stage 1a - static Jacobian diagnostic for PIN motion forward at z_ref.

Mirrors the analyses in
  - memo `project_mrr_signed_hybrid_jacobian_2026-04-23` (MRR: eff-rank 106/1024, κ=4.6e9)
  - memo `project_multi_probe_rank_ceiling_2026-04-23` (probes don't lift rank)
  - memo `project_three_methods_triangulated` (Clements: rank 43/240)

and reports whether PIN motion shares the info-theoretic bottleneck seen
on static architectures. This is a cheap pre-VI gate: if rank(J) on
motion is catastrophically low, Stage 1b VI will not help and we should
reconsider probe design before spending the VI budget.

Metric conventions (same as the above memos):
  rank_90pct      = number of singular values to reach 90 % of total energy
  rank_99pct      = same, for 99 % energy
  rank_1em6       = count of singular values >= 1e-6 * sigma_max (numerical)
  kappa           = sigma_max / sigma_min_nonzero
  per-block split = re-run SVD on J[:, 0:n_mzi] and J[:, n_mzi:n_total]

Outputs
-------
  logs/pin_motion_pilot/stage1a_jacobian_action{action}.json
  logs/pin_motion_pilot/stage1a_jacobian_action{action}_svals.npy  (all singular values)
"""

from __future__ import annotations

import argparse
import json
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

YAN_REPO = Path("/Users/fans/code/PIN_code/pose_generate")


def _load_val_batch(action_num: int, batch_size: int, seed: int) -> torch.Tensor:
    """Draw `batch_size` (past+future) context pairs from the action's dataset.

    Each row has shape (20, 24) matching the model input, assembled the same
    way the refinement loop in generate.py does (4 past + 4 future frames,
    skipping the middle target frame).  Returns a float32 tensor [B, 20, 24].
    """
    from dataset import Pose  # noqa: E402 (Yan's pose_generate/dataset.py)

    ds = Pose(action_num=action_num, input_frames=8)
    rng = np.random.default_rng(seed)
    n = len(ds)
    idx = rng.choice(n, size=min(batch_size, n), replace=False)
    samples = [ds[int(i)][0] for i in idx]
    batch = torch.stack(samples, dim=0).float()
    return batch


def _singular_values(J: np.ndarray) -> np.ndarray:
    """Return the full singular-value spectrum, sorted descending."""
    # J may be (M, N); use economy SVD.
    s = np.linalg.svd(J, compute_uv=False)
    return np.sort(s)[::-1]


def _rank_stats(s: np.ndarray) -> dict:
    s = np.asarray(s)
    total_energy = float((s ** 2).sum())
    if total_energy <= 0:
        return {
            "sigma_max": 0.0,
            "sigma_min_nonzero": 0.0,
            "rank_90pct": 0,
            "rank_99pct": 0,
            "rank_1em6": 0,
            "kappa": float("inf"),
            "total_energy": 0.0,
        }
    cum = np.cumsum(s ** 2) / total_energy
    r90 = int(np.searchsorted(cum, 0.90) + 1)
    r99 = int(np.searchsorted(cum, 0.99) + 1)
    s_max = float(s[0])
    thresh = max(s_max * 1e-6, np.finfo(s.dtype).eps)
    rnum = int((s >= thresh).sum())
    nz = s[s > 0]
    s_min_nz = float(nz.min()) if nz.size else 0.0
    kappa = s_max / s_min_nz if s_min_nz > 0 else float("inf")
    return {
        "sigma_max": s_max,
        "sigma_min_nonzero": s_min_nz,
        "rank_90pct": r90,
        "rank_99pct": r99,
        "rank_1em6": rnum,
        "kappa": kappa,
        "total_energy": total_energy,
    }


def compute_batched_jacobian(
    model: torch.nn.Module,
    z_ref: torch.Tensor,
    x_batch: torch.Tensor,
    spec,
) -> np.ndarray:
    """Compute J_b = dy_b / dz at z=z_ref for each sample b.

    Uses reverse-mode autograd because y has 60 dims per sample whereas z
    has ~11 088 dims. Returns a numpy array of shape (B * 60, n_total).
    """
    B = x_batch.shape[0]
    n_z = z_ref.numel()
    out_dim = 60  # 20 joints * 3 coords
    J_full = np.zeros((B * out_dim, n_z), dtype=np.float64)

    z_var = z_ref.detach().clone().double().requires_grad_(True)

    for b in range(B):
        x_b = x_batch[b : b + 1].detach()
        y = pin_motion_flat_forward(model, z_var, x_b, spec).reshape(-1)
        if y.numel() != out_dim:
            raise ValueError(f"Unexpected output dim {y.numel()}, expected {out_dim}.")
        for k in range(out_dim):
            grad = torch.autograd.grad(
                y[k], z_var, retain_graph=(k < out_dim - 1), create_graph=False
            )[0]
            J_full[b * out_dim + k, :] = grad.detach().cpu().double().numpy()
        if (b + 1) % 4 == 0 or b == B - 1:
            print(f"[stage1a] jacobian {b + 1}/{B} samples done")
    return J_full


def run_stage1a(
    action_num: int = 1,
    batch_size: int = 16,
    seed: int = 10835,
    device: str = "cpu",
) -> dict:
    print(f"[stage1a] device={device} torch={torch.__version__}")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = load_yan_motion_model(action_num=action_num, device=device)
    spec = build_pin_motion_spec(model)
    z_ref = pin_motion_pack(model, spec)
    print(f"[stage1a] spec: {spec}")

    x_batch = _load_val_batch(action_num, batch_size, seed)
    print(f"[stage1a] val batch shape={tuple(x_batch.shape)}")

    t0 = time.time()
    J = compute_batched_jacobian(model, z_ref, x_batch.to(device), spec)
    t_jac = time.time() - t0
    print(f"[stage1a] Jacobian computed in {t_jac:.1f}s, shape={J.shape}")

    t0 = time.time()
    s_full = _singular_values(J)
    t_svd_full = time.time() - t0
    stats_full = _rank_stats(s_full)
    print(
        f"[stage1a] SVD(full) {t_svd_full:.1f}s: "
        f"rank_90={stats_full['rank_90pct']}/{min(J.shape)}  "
        f"kappa={stats_full['kappa']:.2e}"
    )

    # Per-block split
    n_mzi = spec.n_mzi
    J_mzi = J[:, :n_mzi]
    J_nl = J[:, n_mzi:]
    s_mzi = _singular_values(J_mzi)
    s_nl = _singular_values(J_nl)
    stats_mzi = _rank_stats(s_mzi)
    stats_nl = _rank_stats(s_nl)

    # Paper-memo style: what fraction of the total J-energy lives in each block?
    e_mzi = float((s_mzi ** 2).sum())
    e_nl = float((s_nl ** 2).sum())
    e_total = e_mzi + e_nl
    frac_mzi = e_mzi / e_total if e_total > 0 else 0.0
    frac_nl = e_nl / e_total if e_total > 0 else 0.0

    return {
        "action_num": action_num,
        "batch_size": int(x_batch.shape[0]),
        "seed": seed,
        "device": device,
        "spec_n_mzi": spec.n_mzi,
        "spec_n_nl": spec.n_nl,
        "spec_n_total": spec.n_total,
        "jacobian_shape": list(J.shape),
        "jacobian_seconds": t_jac,
        "svd_full_seconds": t_svd_full,
        "full": stats_full,
        "mzi": stats_mzi,
        "nl": stats_nl,
        "block_energy_fraction_mzi": frac_mzi,
        "block_energy_fraction_nl": frac_nl,
        "_svals_full_path": None,
    }, s_full, s_mzi, s_nl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=10835)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    t_all = time.time()
    result, s_full, s_mzi, s_nl = run_stage1a(
        action_num=args.action,
        batch_size=args.batch,
        seed=args.seed,
        device=args.device,
    )
    result["wall_seconds"] = time.time() - t_all

    log_dir = WORKTREE / "logs" / "pin_motion_pilot"
    log_dir.mkdir(parents=True, exist_ok=True)
    svals_path = log_dir / f"stage1a_jacobian_action{args.action}_svals.npz"
    np.savez(svals_path, s_full=s_full, s_mzi=s_mzi, s_nl=s_nl)
    result["_svals_full_path"] = str(svals_path)

    out_path = log_dir / f"stage1a_jacobian_action{args.action}.json"
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=2)

    f = result["full"]
    m = result["mzi"]
    n = result["nl"]
    print("\n[stage1a] === Rank diagnostic ===")
    print(
        f"  full J {tuple(result['jacobian_shape'])}:  "
        f"rank90={f['rank_90pct']}  rank99={f['rank_99pct']}  "
        f"rank(1e-6)={f['rank_1em6']}  kappa={f['kappa']:.2e}  "
        f"sigma_max={f['sigma_max']:.3e}"
    )
    print(
        f"  MZI block [:, 0:{result['spec_n_mzi']}]:  "
        f"rank90={m['rank_90pct']}  rank99={m['rank_99pct']}  "
        f"kappa={m['kappa']:.2e}  energy_frac={result['block_energy_fraction_mzi']:.3f}"
    )
    print(
        f"  NL  block [:, {result['spec_n_mzi']}:]:  "
        f"rank90={n['rank_90pct']}  rank99={n['rank_99pct']}  "
        f"kappa={n['kappa']:.2e}  energy_frac={result['block_energy_fraction_nl']:.3f}"
    )
    print(f"[stage1a] report written: {out_path}")
    print(f"[stage1a] svals written: {svals_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

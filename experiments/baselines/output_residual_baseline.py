"""Software baseline: output-residual ridge regression — OFFLINE post-processor.

Re-uses z_uncal trajectories already present in the canonical FAB seed_*.json
files. For each (seed, window), loads z_uncal, runs the network forward
through both the deployed (drifted) state and the pre-deployment reference
state, fits a closed-form ridge regression in logit space using K probe
images, applies it to the test set, and reports the corrected accuracy.

This is the architecture-agnostic SOFTWARE BASELINE the paper claims
superiority over: it operates entirely at the network output, has no
hidden-state inference, no VI, no posterior, no closed-loop control.

Why offline: the drift trajectory in canonical FAB and the drift trajectory
this baseline experiences are identical (the controller doesn't act on z
in this baseline either, so z_true = z_uncal in both arms). Using the
canonical z_uncal makes this a strict PAIRED comparison vs FAB.

Output: per-seed JSON with schema compatible with run.py's per-window record.
Saves to a separate dir so canonical FAB outputs are untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


# ─────────────────────────────────────────────────────────────────────────
# Ridge regression in logit space (closed form)
# ─────────────────────────────────────────────────────────────────────────
def fit_ridge(
    y_drifted: torch.Tensor,
    y_pre: torch.Tensor,
    lam: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """y_pre ≈ A·y_drifted + b. Closed-form L2-regularised OLS."""
    K, D = y_drifted.shape
    assert y_pre.shape == (K, D)
    X = torch.cat([y_drifted, torch.ones(K, 1, dtype=y_drifted.dtype)], dim=1)
    R = torch.eye(D + 1, dtype=y_drifted.dtype) * lam
    R[-1, -1] = 0.0
    W = torch.linalg.solve(X.T @ X + R, X.T @ y_pre)
    return W[:D, :].T, W[D, :]


def apply_residual(y, A, b):
    return y @ A.T + b


# ─────────────────────────────────────────────────────────────────────────
# Model + data loading (mirror run.py's dispatch)
# ─────────────────────────────────────────────────────────────────────────
def load_model_and_data(canonical_seed_record: dict, config_yaml: Path):
    """Re-instantiate the classifier + load Fashion-MNIST same as run.py."""
    import yaml
    from experiments.task_recovery_pilot.run import _TOPOLOGY_REGISTRY
    from src.tasks.mnist_classification import load_mnist_test_val_split

    cfg = yaml.safe_load(open(config_yaml))
    ckpt_path = REPO / cfg["pretrain_output"]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    n_modes = int(cfg["mesh"]["n_modes"])
    arch = ckpt["architecture"]
    task_cfg = cfg["task"]
    topo = _TOPOLOGY_REGISTRY[arch]
    mesh = topo["mesh_builder"](n_modes)
    n_classes = int(task_cfg.get("n_classes", 10))
    model = topo["classifier_cls"](mesh, n_classes=n_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    pretrain_seed = int(ckpt["pretrain_seed"])
    dataset_kind = str(task_cfg.get("dataset", "fashion_mnist"))
    test_data, val_data = load_mnist_test_val_split(
        task_cfg["dataset_root"],
        test_n=int(task_cfg["test_n"]),
        val_n=int(task_cfg.get("val_n", 200)),
        seed=pretrain_seed,
        dataset_kind=dataset_kind,
    )
    z_ref = model.ideal_params.detach().clone()
    return model, test_data, val_data, z_ref


# ─────────────────────────────────────────────────────────────────────────
# Per-seed evaluation
# ─────────────────────────────────────────────────────────────────────────
def process_seed(canonical_path: Path, config_yaml: Path, out_path: Path,
                 n_probes: int, ridge_lambda: float):
    canonical = json.loads(canonical_path.read_text())
    if not isinstance(canonical, list):
        raise ValueError(f"unexpected schema in {canonical_path}")
    n_windows = len(canonical)
    if n_windows == 0:
        raise ValueError(f"empty record in {canonical_path}")

    model, test_data, val_data, z_ref = load_model_and_data(canonical[0], config_yaml)

    # Sanity: z_ref agreement
    z_ref_canonical = torch.tensor(canonical[0]["z_ref"], dtype=z_ref.dtype)
    if not torch.allclose(z_ref, z_ref_canonical, atol=1e-5):
        print(f"  [warn] z_ref differs by {torch.linalg.norm(z_ref - z_ref_canonical).item():.4e}; using canonical")
        z_ref = z_ref_canonical

    seed = int(canonical[0]["seed"])
    rng = np.random.default_rng(seed * 13 + 1)
    probe_idx = rng.choice(len(val_data), size=n_probes, replace=False)
    probe_x = val_data.x[probe_idx]

    with torch.no_grad():
        y_probe_pre = model(probe_x, params=z_ref)

    records = []
    for w_idx, c_rec in enumerate(canonical):
        z_uncal = torch.tensor(c_rec["z_uncal"], dtype=z_ref.dtype)
        with torch.no_grad():
            y_probe_drifted = model(probe_x, params=z_uncal)
            logits_oracle = model(test_data.x, params=z_ref)
            logits_drifted = model(test_data.x, params=z_uncal)
        A, b = fit_ridge(y_probe_drifted, y_probe_pre, lam=ridge_lambda)
        logits_corrected = apply_residual(logits_drifted, A, b)

        acc_oracle = float((logits_oracle.argmax(-1) == test_data.y).float().mean())
        acc_uncal = float((logits_drifted.argmax(-1) == test_data.y).float().mean())
        acc_cal = float((logits_corrected.argmax(-1) == test_data.y).float().mean())
        denom = acc_oracle - acc_uncal
        recovery = float((acc_cal - acc_uncal) / denom) if abs(denom) > 1e-6 else float("nan")

        rec = {
            "window": int(c_rec["window"]),
            "seed": seed,
            "K": 1,
            "acc_oracle": acc_oracle,
            "acc_uncal": acc_uncal,
            "acc_cal": acc_cal,
            "recovery_ratio": recovery,
            "rms_residual": float(torch.linalg.norm(z_uncal - z_ref).item() / np.sqrt(z_ref.numel())),
            "z_ref": z_ref.tolist(),
            "z_uncal": z_uncal.tolist(),
            "z_true": z_uncal.tolist(),
            "z_cal": z_uncal.tolist(),
            "controller": "output_residual_ridge",
            "ridge_lambda": float(ridge_lambda),
            "n_probes": int(n_probes),
            "residual_A_frobenius_norm": float(torch.linalg.norm(A).item()),
            "residual_b_norm": float(torch.linalg.norm(b).item()),
            "transition": "brownian",
            "mode": "output_residual_ridge",
            "drift_mode": c_rec.get("drift_mode", "brownian"),
            "cal_applied": True,
            "cal_cadence_K": 1,
            "converged": True,
            "steps": 0,
            "control_cumulative": [0.0] * z_ref.numel(),
            "control_cumulative_rms": 0.0,
            "control_increment_rms": 0.0,
            "gain_star": 0.0,
            "safety_floor_used": False,
            "posterior_mean": None,
            "posterior_std": None,
            "posterior_std_raw": None,
            "fid_cal": None,
            "fid_uncal": None,
        }
        records.append(rec)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, indent=2))
    return records


# ─────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canonical-dir", type=Path, required=True,
                   help="Directory containing canonical FAB seed_*.json files. "
                   "Drift trajectories are read from these (z_uncal per window).")
    p.add_argument("--config", type=Path, required=True,
                   help="The same yaml config used by the canonical FAB run.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-probes", type=int, default=46,
                   help="Probe budget per window. Default 46 = anchor_46 size.")
    p.add_argument("--ridge-lambda", type=float, default=1e-2)
    p.add_argument("--seed-glob", type=str, default="seed_*.json",
                   help="Glob pattern under canonical-dir for seed files.")
    args = p.parse_args()

    canonical_files = sorted(args.canonical_dir.glob(args.seed_glob))
    if not canonical_files:
        print(f"No files matching {args.canonical_dir / args.seed_glob}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(canonical_files)} canonical seed files")
    print(f"K_probes={args.n_probes}  ridge_lambda={args.ridge_lambda}")

    all_summary = []
    for f in canonical_files:
        seed_id = f.stem
        out_path = args.out_dir / f"{seed_id}.json"
        if out_path.exists():
            try:
                d = json.loads(out_path.read_text())
                if isinstance(d, list) and len(d) >= 50:
                    print(f"  [{seed_id}] already done — skipping")
                    all_summary.append(d)
                    continue
            except Exception:
                pass

        t0 = time.time()
        print(f"  [{seed_id}] starting...")
        records = process_seed(f, args.config, out_path, args.n_probes, args.ridge_lambda)
        elapsed = time.time() - t0
        terminal = records[-1]
        print(f"  [{seed_id}] done in {elapsed:.1f}s  "
              f"acc_cal[w=49]={terminal['acc_cal']:.3f} "
              f"vs uncal={terminal['acc_uncal']:.3f} "
              f"vs oracle={terminal['acc_oracle']:.3f}  "
              f"recov={terminal['recovery_ratio']:+.3f}")
        all_summary.append(records)

    print(f"\nWrote {len(all_summary)} per-seed files to {args.out_dir}/")


if __name__ == "__main__":
    main()

"""Pre-train the PURE (photonic-dominated) Clements MNIST classifier.

Architecture: 0 electronic trainable params; 240 photonic phases (θ, φ).
    DCT-16 (fixed) → complex field → Clements mesh (trainable) → |·|² →
    fixed grouping (16→10) → softmax.

Output checkpoint mirrors the encoder-version pretrain.py layout so that
§2.3 deployment run.py can consume it with no code change:
    - state_dict (only ideal_params + frozen buffers)
    - ideal_params (θ*, φ*)
    - config sha256
    - metadata for audit
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

from src.calibrator.clements import build_clements_mesh
from src.tasks.mnist_classification import (
    PureClementsClassifier,
    evaluate_accuracy,
    load_mnist_subset,
    train_classifier,
)


def _config_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output-path", type=Path, default=None,
        help="Override cfg['pretrain_output'] — write checkpoint here.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    ckpt_path = (
        args.output_path if args.output_path is not None
        else Path(cfg["pretrain_output"])
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    pretrain_seed = int(cfg.get("rng", {}).get("pretrain_prime", 31337))
    torch.manual_seed(pretrain_seed)

    mesh = build_clements_mesh(cfg["mesh"]["n_modes"])
    task_cfg = cfg["task"]
    init_theta_mean = float(task_cfg.get("init_theta_mean", 0.0))
    init_phi_mean = float(task_cfg.get("init_phi_mean", 0.0))
    theta_anchor_lambda = float(task_cfg.get("theta_anchor_lambda", 0.0))
    drift_robust_theta_std = float(task_cfg.get("drift_robust_theta_std", 0.0))
    drift_robust_phi_std = float(task_cfg.get("drift_robust_phi_std", 0.0))
    n_classes = int(task_cfg.get("n_classes", 10))

    model = PureClementsClassifier(
        mesh,
        n_classes=n_classes,
        init_theta_mean=init_theta_mean,
        init_phi_mean=init_phi_mean,
    )

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"architecture: PureClementsClassifier  "
        f"n_modes={mesh.n_modes}  n_classes={n_classes}\n"
        f"trainable params: {total_trainable} (all photonic, 0 electronic)\n"
        f"init_theta_mean={init_theta_mean:.4f}  "
        f"init_phi_mean={init_phi_mean:.4f}  "
        f"theta_anchor_lambda={theta_anchor_lambda:.4g}  "
        f"drift_robust_theta_std={drift_robust_theta_std:.4g}  "
        f"drift_robust_phi_std={drift_robust_phi_std:.4g}"
    )

    train_data = load_mnist_subset(
        task_cfg["dataset_root"],
        train=True,
        n_samples=int(task_cfg["train_n"]),
        seed=pretrain_seed,
    )
    test_data = load_mnist_subset(
        task_cfg["dataset_root"],
        train=False,
        n_samples=int(task_cfg["test_n"]),
        seed=pretrain_seed,
    )
    print(f"train_n={len(train_data)}  test_n={len(test_data)}")

    acc_pre = evaluate_accuracy(model, test_data, model.ideal_params)
    print(f"pre-train test acc: {acc_pre:.3f}  (random baseline ≈ 1/{n_classes})")

    stopping = dict(task_cfg.get("pretrain_stopping", {}) or {})
    losses = train_classifier(
        model,
        train_data,
        epochs=int(task_cfg["pretrain_epochs"]),
        lr=float(task_cfg["pretrain_lr"]),
        batch_size=int(task_cfg["pretrain_batch_size"]),
        seed=pretrain_seed,
        theta_anchor_lambda=theta_anchor_lambda,
        drift_robust_theta_std=drift_robust_theta_std,
        drift_robust_phi_std=drift_robust_phi_std,
        min_epochs=int(stopping.get("min_epochs", 0)),
        convergence_window=int(stopping.get("convergence_window", 0)),
        convergence_rel_threshold=float(stopping.get("convergence_rel_threshold", 0.0)),
        convergence_patience=int(stopping.get("convergence_patience", 1)),
        progress=True,
    )
    print(f"  stopped after {len(losses)} epochs (hard cap {int(task_cfg['pretrain_epochs'])})")

    acc_post = evaluate_accuracy(model, test_data, model.ideal_params)
    print(f"post-train test acc (ideal): {acc_post:.3f}")

    ckpt = {
        "state_dict": model.state_dict(),
        "architecture": "PureClementsClassifier",
        "config_path": str(args.config),
        "config_sha256": _config_sha256(args.config),
        "resolved_config": cfg,
        "mesh_n_modes": mesh.n_modes,
        "n_classes": n_classes,
        "accuracy_ideal": float(acc_post),
        "train_losses": [float(x) for x in losses],
        "pretrain_seed": pretrain_seed,
        "init_theta_mean": float(init_theta_mean),
        "init_phi_mean": float(init_phi_mean),
        "theta_anchor_lambda": float(theta_anchor_lambda),
        "drift_robust_theta_std": float(drift_robust_theta_std),
        "drift_robust_phi_std": float(drift_robust_phi_std),
        "pretrain_stopping": stopping,
        "epochs_used": int(len(losses)),
        "total_trainable": int(total_trainable),
        "photonic_trainable": int(mesh.n_params),
        "electronic_trainable": int(total_trainable - mesh.n_params),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
    }
    torch.save(ckpt, ckpt_path)
    print(f"wrote {ckpt_path}")


if __name__ == "__main__":
    main()

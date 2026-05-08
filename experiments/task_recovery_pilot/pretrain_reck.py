"""Pre-train the HYBRID (photonic-majority) Reck MNIST classifier.

Architecture: 160+10 electronic (Linear(16, 10)) + 240 photonic (mesh phases)
= 410 trainable, 58.5% photonic.  Identical split to the Clements hybrid
pretrain — Reck's triangular schedule has the same N(N-1)/2 MZIs for N=16,
so the photonic count is preserved.

    DCT-16 (fixed) → complex field → Reck mesh (trainable) → |·|² →
    Linear(16, 10) (trainable) → logits.

Matches the PureClements / HybridClements pretrain interface so the §2.3
deployment pipeline (run.py) consumes the checkpoint with a single
architecture-string dispatch.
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

from src.calibrator.reck import build_reck_mesh
from src.tasks.mnist_classification import (
    HybridReckClassifier,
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
    parser.add_argument(
        "--resume", action="store_true",
        help="Load state_dict from ckpt_path and continue training.",
    )
    parser.add_argument(
        "--additional-epochs", type=int, default=None,
        help="When --resume, hard cap for additional epochs (overrides cfg pretrain_epochs).",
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

    mesh = build_reck_mesh(cfg["mesh"]["n_modes"])
    task_cfg = cfg["task"]
    init_theta_mean = float(task_cfg.get("init_theta_mean", 0.0))
    init_phi_mean = float(task_cfg.get("init_phi_mean", 0.0))
    theta_anchor_lambda = float(task_cfg.get("theta_anchor_lambda", 0.0))
    drift_robust_theta_std = float(task_cfg.get("drift_robust_theta_std", 0.0))
    drift_robust_phi_std = float(task_cfg.get("drift_robust_phi_std", 0.0))
    n_classes = int(task_cfg.get("n_classes", 10))

    model = HybridReckClassifier(
        mesh,
        n_classes=n_classes,
        init_theta_mean=init_theta_mean,
        init_phi_mean=init_phi_mean,
    )

    prev_losses: list[float] = []
    prev_epochs = 0
    if args.resume:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"--resume but {ckpt_path} missing")
        prev = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(prev["state_dict"])
        prev_losses = [float(x) for x in prev.get("train_losses", [])]
        prev_epochs = int(prev.get("epochs_used", len(prev_losses)))
        prev_acc = float(prev.get("accuracy_ideal", float("nan")))
        print(
            f"resumed from {ckpt_path}: "
            f"prev_epochs={prev_epochs}  prev_acc={prev_acc:.3f}  "
            f"last_loss={prev_losses[-1]:.4f}"
        )

    photonic_trainable = int(mesh.n_params)
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    electronic_trainable = total_trainable - photonic_trainable
    print(
        f"architecture: HybridReckClassifier  "
        f"n_modes={mesh.n_modes}  n_classes={n_classes}\n"
        f"trainable params: {total_trainable} total "
        f"({photonic_trainable} photonic + {electronic_trainable} electronic, "
        f"{photonic_trainable/total_trainable:.1%} photonic)\n"
        f"init_theta_mean={init_theta_mean:.4f}  "
        f"init_phi_mean={init_phi_mean:.4f}  "
        f"theta_anchor_lambda={theta_anchor_lambda:.4g}  "
        f"drift_robust_theta_std={drift_robust_theta_std:.4g}  "
        f"drift_robust_phi_std={drift_robust_phi_std:.4g}"
    )

    dataset_kind = str(task_cfg.get("dataset", "mnist"))
    train_data = load_mnist_subset(
        task_cfg["dataset_root"],
        train=True,
        n_samples=int(task_cfg["train_n"]),
        seed=pretrain_seed,
        dataset_kind=dataset_kind,
    )
    test_data = load_mnist_subset(
        task_cfg["dataset_root"],
        train=False,
        n_samples=int(task_cfg["test_n"]),
        seed=pretrain_seed,
        dataset_kind=dataset_kind,
    )
    print(f"dataset={dataset_kind}")
    print(f"train_n={len(train_data)}  test_n={len(test_data)}")

    acc_pre = evaluate_accuracy(model, test_data, model.ideal_params)
    print(f"pre-train test acc: {acc_pre:.3f}  (random baseline ≈ 1/{n_classes})")

    stopping = dict(task_cfg.get("pretrain_stopping", {}) or {})
    hard_cap = (
        int(args.additional_epochs) if args.resume and args.additional_epochs is not None
        else int(task_cfg["pretrain_epochs"])
    )
    train_seed = pretrain_seed + (prev_epochs if args.resume else 0)
    new_losses = train_classifier(
        model,
        train_data,
        epochs=hard_cap,
        lr=float(task_cfg["pretrain_lr"]),
        batch_size=int(task_cfg["pretrain_batch_size"]),
        seed=train_seed,
        theta_anchor_lambda=theta_anchor_lambda,
        drift_robust_theta_std=drift_robust_theta_std,
        drift_robust_phi_std=drift_robust_phi_std,
        min_epochs=int(stopping.get("min_epochs", 0)),
        convergence_window=int(stopping.get("convergence_window", 0)),
        convergence_rel_threshold=float(stopping.get("convergence_rel_threshold", 0.0)),
        convergence_patience=int(stopping.get("convergence_patience", 1)),
        progress=True,
    )
    losses = prev_losses + new_losses
    print(
        f"  stopped after {len(new_losses)} new epochs "
        f"(total {len(losses)}, hard cap {hard_cap})"
    )

    acc_post = evaluate_accuracy(model, test_data, model.ideal_params)
    print(f"post-train test acc (ideal): {acc_post:.3f}")

    ckpt = {
        "state_dict": model.state_dict(),
        "architecture": "HybridReckClassifier",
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
        "epochs_added_this_run": int(len(new_losses)),
        "resumed_from_prev_epochs": int(prev_epochs),
        "total_trainable": int(total_trainable),
        "photonic_trainable": int(photonic_trainable),
        "electronic_trainable": int(electronic_trainable),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
    }
    torch.save(ckpt, ckpt_path)
    print(f"wrote {ckpt_path}")


if __name__ == "__main__":
    main()

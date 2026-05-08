"""Pre-train the HYBRID (photonic-dominated + linear readout) MRR-bank classifier.

Architecture: 256 photonic θ (ring heaters, trainable) + ~170 electronic
(Linear(16, 10) weights + biases).  60.1% photonic, matches
HybridClementsClassifier's 58.5% photonic split.

Flow:
    DCT-k (fixed) → |·|² → unit-power normalise → MRR bank forward
    (trainable θ) → Linear(rows, n_classes) → softmax.

Pre-train convergence is ASSERTED: if post-train test accuracy on the
held-out 2000-sample split is below ``task.target_accuracy`` (default
0.80), the script raises and does NOT write a checkpoint. This
prevents a malformed early-stopped ckpt from feeding the §2.3 runner.

Usage:
    PYTHONPATH=. python -m experiments.mrr_pilot.pretrain_hybrid \
        --config experiments/mrr_pilot/config_mrr_hybrid_n16.yaml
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

from src.calibrator import MRRPhysicsConfig, build_mrr_bank_topology
from src.tasks.mnist_classification import (
    HybridMRRBankClassifier,
    evaluate_accuracy,
    load_mnist_subset,
    train_classifier,
)


def _config_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _physics_from_cfg(mrr_cfg: dict[str, Any]) -> MRRPhysicsConfig:
    if not mrr_cfg:
        return MRRPhysicsConfig()
    return MRRPhysicsConfig(**mrr_cfg)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output-path", type=Path, default=None,
        help="Override cfg['pretrain_output'] — write checkpoint here.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from existing checkpoint at cfg['pretrain_output'].",
    )
    parser.add_argument(
        "--additional-epochs", type=int, default=None,
        help="With --resume: override cfg['task']['pretrain_epochs'] and run "
             "this many additional epochs from the resumed state.",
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

    mrr_cfg = cfg["mrr"]
    rows = int(mrr_cfg["rows"])
    cols = int(mrr_cfg["cols"])
    physics = _physics_from_cfg(mrr_cfg.get("physics", {}))
    topo_gen = torch.Generator().manual_seed(pretrain_seed)
    topology = build_mrr_bank_topology(
        rows=rows, cols=cols, physics=physics, generator=topo_gen
    )

    task_cfg = cfg["task"]
    init_theta_mean = float(task_cfg.get("init_theta_mean", 0.0))
    n_classes = int(task_cfg.get("n_classes", 10))
    target_accuracy = float(task_cfg.get("target_accuracy", 0.80))

    model = HybridMRRBankClassifier(
        topology,
        n_classes=n_classes,
        init_theta_mean=init_theta_mean,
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

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    photonic_trainable = model.ideal_params.numel()
    electronic_trainable = total_trainable - photonic_trainable
    print(
        f"architecture: HybridMRRBankClassifier  "
        f"rows={rows} cols={cols} n_classes={n_classes}\n"
        f"trainable params: {total_trainable} "
        f"({photonic_trainable} photonic + {electronic_trainable} electronic, "
        f"{photonic_trainable/total_trainable:.1%} photonic)\n"
        f"target_accuracy={target_accuracy:.2f}  "
        f"init_theta_mean={init_theta_mean:.4f}\n"
        f"physics: detuning_scale_nm={physics.detuning_scale_nm}  "
        f"fsr_nm={physics.fsr_nm}  Q={physics.q_factor}"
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
        min_epochs=int(stopping.get("min_epochs", 0)),
        convergence_window=int(stopping.get("convergence_window", 0)),
        convergence_rel_threshold=float(stopping.get("convergence_rel_threshold", 0.0)),
        convergence_patience=int(stopping.get("convergence_patience", 1)),
        progress=True,
    )
    losses = prev_losses + [float(x) for x in new_losses]
    epochs_used = prev_epochs + len(new_losses)
    print(f"  stopped after {epochs_used} total epochs (this-run: {len(new_losses)}; hard cap {hard_cap})")

    acc_post = evaluate_accuracy(model, test_data, model.ideal_params)
    print(f"post-train test acc (ideal): {acc_post:.3f}  target={target_accuracy:.2f}")

    if acc_post < target_accuracy:
        raise RuntimeError(
            f"Convergence gate failed: acc_post={acc_post:.4f} < "
            f"target_accuracy={target_accuracy:.4f}. "
            f"No checkpoint written to {ckpt_path}. "
            f"Options: (1) increase pretrain_epochs, "
            f"(2) tighten convergence_rel_threshold / increase convergence_patience, "
            f"(3) lower pretrain_lr, or (4) escalate architecture "
            f"(cascaded MRR bank / larger head). "
            f"Last 10 epoch losses: {[f'{x:.4f}' for x in losses[-10:]]}"
        )

    ckpt = {
        "state_dict": model.state_dict(),
        "architecture": "HybridMRRBankClassifier",
        "config_path": str(args.config),
        "config_sha256": _config_sha256(args.config),
        "resolved_config": cfg,
        "rows": rows,
        "cols": cols,
        "n_classes": n_classes,
        "physics": {
            "q_factor": physics.q_factor,
            "center_wavelength_nm": physics.center_wavelength_nm,
            "fsr_nm": physics.fsr_nm,
            "channel_span_nm": physics.channel_span_nm,
            "t_min": physics.t_min,
            "t_max": physics.t_max,
            "detuning_scale_nm": physics.detuning_scale_nm,
            "linewidth_scale": physics.linewidth_scale,
            "thermal_crosstalk_strength": physics.thermal_crosstalk_strength,
            "thermal_crosstalk_decay": physics.thermal_crosstalk_decay,
            "row_path_loss_db": physics.row_path_loss_db,
            "col_path_loss_db": physics.col_path_loss_db,
            "detector_gain_mean": physics.detector_gain_mean,
            "detector_gain_std": physics.detector_gain_std,
            "input_power_scale": physics.input_power_scale,
        },
        "accuracy_ideal": float(acc_post),
        "target_accuracy": float(target_accuracy),
        "train_losses": [float(x) for x in losses],
        "pretrain_seed": pretrain_seed,
        "init_theta_mean": float(init_theta_mean),
        "pretrain_stopping": stopping,
        "epochs_used": int(epochs_used),
        "total_trainable": int(total_trainable),
        "photonic_trainable": int(photonic_trainable),
        "electronic_trainable": int(electronic_trainable),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
    }
    torch.save(ckpt, ckpt_path)
    print(f"wrote {ckpt_path}  (passed ≥{target_accuracy:.2f} gate)")


if __name__ == "__main__":
    main()

"""Pre-train the SIGNED HYBRID (photonic-dominated, dual-bank signed) MRR classifier.

Architecture: HybridSignedMRRClassifier — two signed MRR layers (pos/neg
banks with photodetected difference) plus a tiny electronic encoder
(DCT-k → Linear(k², mrr_in_dim) + softplus + normalise) and two small
biases.  Photonic share 60.6% at mrr_in_dim=16, hidden=32, k=8, matches
HybridClementsClassifier's 58.5% photonic split.

Flow:
    x → DCT-k (fixed) → Linear(k², mrr_in_dim) + softplus + unit-power
    → mrr_bank_forward_signed(topology_A, θ_a_pos, θ_a_neg) + bias_a
    → ReLU
    → mrr_bank_forward_signed(topology_B, θ_b_pos, θ_b_neg) + bias_b

Pre-train convergence is ASSERTED: if post-train test accuracy on the
held-out 2000-sample split is below ``task.target_accuracy`` (default
0.80), the script raises and does NOT write a checkpoint. This
prevents a malformed early-stopped ckpt from feeding the §2.3 runner.

Usage:
    PYTHONPATH=. python -m experiments.mrr_pilot.pretrain_signed_hybrid \
        --config experiments/mrr_pilot/config_mrr_signed_hybrid_n16.yaml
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
    HybridSignedMRRClassifier,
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
    # Topology A: (rows_a × cols_a) = (hidden_dim × mrr_in_dim).
    # Topology B: (rows_b × cols_b) = (n_classes × hidden_dim).
    rows_a = int(mrr_cfg["rows_a"])
    cols_a = int(mrr_cfg["cols_a"])
    rows_b = int(mrr_cfg["rows_b"])
    cols_b = int(mrr_cfg["cols_b"])
    if cols_b != rows_a:
        raise ValueError(
            f"mrr.cols_b ({cols_b}) must equal mrr.rows_a ({rows_a}) — fc2 "
            "input dim must match fc1 output dim."
        )
    physics = _physics_from_cfg(mrr_cfg.get("physics", {}))
    gen_a = torch.Generator().manual_seed(pretrain_seed)
    gen_b = torch.Generator().manual_seed(pretrain_seed + 1)
    topology_a = build_mrr_bank_topology(
        rows=rows_a, cols=cols_a, physics=physics, generator=gen_a
    )
    topology_b = build_mrr_bank_topology(
        rows=rows_b, cols=cols_b, physics=physics, generator=gen_b
    )

    task_cfg = cfg["task"]
    n_classes = int(task_cfg.get("n_classes", 10))
    target_accuracy = float(task_cfg.get("target_accuracy", 0.80))
    init_theta_mean = float(task_cfg.get("init_theta_mean", 0.0))
    init_std = float(task_cfg.get("init_std", 0.3))
    mrr_in_dim = int(task_cfg.get("mrr_in_dim", cols_a))
    dct_k_side = int(task_cfg.get("dct_k_side", 8))
    power_floor = float(task_cfg.get("power_floor", 0.01))

    if mrr_in_dim != cols_a:
        raise ValueError(
            f"task.mrr_in_dim ({mrr_in_dim}) must equal mrr.cols_a ({cols_a})"
        )
    if rows_b != n_classes:
        raise ValueError(
            f"mrr.rows_b ({rows_b}) must equal task.n_classes ({n_classes})"
        )

    model = HybridSignedMRRClassifier(
        topology_a,
        topology_b,
        n_classes=n_classes,
        mrr_in_dim=mrr_in_dim,
        dct_k_side=dct_k_side,
        power_floor=power_floor,
        init_theta_mean=init_theta_mean,
        init_std=init_std,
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
        f"architecture: HybridSignedMRRClassifier  "
        f"rows_a={rows_a} cols_a={cols_a}  rows_b={rows_b} cols_b={cols_b}  "
        f"n_classes={n_classes}\n"
        f"trainable params: {total_trainable} "
        f"({photonic_trainable} photonic + {electronic_trainable} electronic, "
        f"{photonic_trainable/total_trainable:.1%} photonic)\n"
        f"calibration state: fc1={model.n_params_fc1}  fc2={model.n_params_fc2}  "
        f"(fc2 treated as frozen hardware for §2.3)\n"
        f"target_accuracy={target_accuracy:.2f}  "
        f"init_theta_mean={init_theta_mean:.4f}  init_std={init_std:.3f}\n"
        f"physics: detuning_scale_nm={physics.detuning_scale_nm}  "
        f"fsr_nm={physics.fsr_nm}  Q={physics.q_factor}"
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
    print(f"dataset={dataset_kind}  train_n={len(train_data)}  test_n={len(test_data)}")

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
            f"(3) raise init_std (0.3 worked in port-consistency smoke), "
            f"(4) lower pretrain_lr. "
            f"Last 10 epoch losses: {[f'{x:.4f}' for x in losses[-10:]]}"
        )

    ckpt = {
        "state_dict": model.state_dict(),
        "architecture": "HybridSignedMRRClassifier",
        "config_path": str(args.config),
        "config_sha256": _config_sha256(args.config),
        "resolved_config": cfg,
        "rows_a": rows_a,
        "cols_a": cols_a,
        "rows_b": rows_b,
        "cols_b": cols_b,
        "n_classes": n_classes,
        "dataset": dataset_kind,
        "mrr_in_dim": mrr_in_dim,
        "dct_k_side": dct_k_side,
        "power_floor": power_floor,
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
        "init_std": float(init_std),
        "pretrain_stopping": stopping,
        "epochs_used": int(epochs_used),
        "total_trainable": int(total_trainable),
        "photonic_trainable": int(photonic_trainable),
        "electronic_trainable": int(electronic_trainable),
        "n_params_fc1": int(model.n_params_fc1),
        "n_params_fc2": int(model.n_params_fc2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
    }
    torch.save(ckpt, ckpt_path)
    print(f"wrote {ckpt_path}  (passed ≥{target_accuracy:.2f} gate)")


if __name__ == "__main__":
    main()

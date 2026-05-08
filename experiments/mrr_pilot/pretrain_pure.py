"""Pre-train the PURE (photonic-dominated) MRR-bank MNIST classifier.

Architecture: 0 electronic trainable params; rows·cols photonic heater θ.
    DCT-k (fixed) → |·|² → unit-power normalise → MRR bank forward
    (trainable θ) → fixed rows→n_classes grouping → softmax.

Output checkpoint mirrors the Clements/Reck pretrain layout so that the
§2.3 deployment runner (experiments/mrr_pilot/run.py) can consume it
with no architectural branching:
    - state_dict  (ideal_params only — topology is rebuilt from config)
    - config sha256 for audit
    - metadata (n_rows, n_cols, n_classes, physics constants, accuracy)

Usage:
    PYTHONPATH=. python -m experiments.mrr_pilot.pretrain_pure \
        --config experiments/mrr_pilot/config_mrr_pure_n16.yaml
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
    PureMRRBankClassifier,
    evaluate_accuracy,
    load_mnist_subset,
    train_classifier,
)


def _config_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _physics_from_cfg(mrr_cfg: dict[str, Any]) -> MRRPhysicsConfig:
    """Build MRRPhysicsConfig from cfg['mrr']['physics'] dict, using dataclass defaults for absent keys."""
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
    logit_gain = float(task_cfg.get("logit_gain", 20.0))

    model = PureMRRBankClassifier(
        topology,
        n_classes=n_classes,
        init_theta_mean=init_theta_mean,
        logit_gain=logit_gain,
    )

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    photonic_trainable = model.ideal_params.numel()
    electronic_trainable = total_trainable - photonic_trainable
    print(
        f"architecture: PureMRRBankClassifier  "
        f"rows={rows} cols={cols} n_classes={n_classes}\n"
        f"trainable params: {total_trainable} "
        f"({photonic_trainable} photonic + {electronic_trainable} electronic, "
        f"{photonic_trainable/total_trainable:.1%} photonic)\n"
        f"init_theta_mean={init_theta_mean:.4f}  logit_gain={logit_gain:.1f}\n"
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
    losses = train_classifier(
        model,
        train_data,
        epochs=int(task_cfg["pretrain_epochs"]),
        lr=float(task_cfg["pretrain_lr"]),
        batch_size=int(task_cfg["pretrain_batch_size"]),
        seed=pretrain_seed,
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
        "architecture": "PureMRRBankClassifier",
        "config_path": str(args.config),
        "config_sha256": _config_sha256(args.config),
        "resolved_config": cfg,
        "rows": rows,
        "cols": cols,
        "n_classes": n_classes,
        "logit_gain": logit_gain,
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
        "train_losses": [float(x) for x in losses],
        "pretrain_seed": pretrain_seed,
        "init_theta_mean": float(init_theta_mean),
        "pretrain_stopping": stopping,
        "epochs_used": int(len(losses)),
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

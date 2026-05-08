"""Pre-train the SIGNED HYBRID MRR Reconstructor (B1: fc1 only + Linear head).

Architecture: HybridSignedMRRReconstructor — single calibrated signed MRR
bank (fc1 = 32×16 dual-bank → 1024 photonic θ) feeding a Linear(32, 784)
decoder head + reshape to (B,1,28,28). Loss is MSE on pixels in [0,1];
metrics are RMSE / PSNR / SSIM.

The 1024-θ calibration target is bit-identical to the §2.3 classification
ablation (HybridSignedMRRClassifier ckpt at outputs/mrr_pilot_signed_hybrid),
so SignedMRRBankCalibrator + IEKF + composite-labels + theta_offset hold
unchanged. Only the metric (and the pretrain loss) changes.

Convergence gate: post-train val RMSE must be < cfg['task']['target_rmse']
(default 0.20 ≈ 13.9 dB PSNR on Fashion-MNIST 16-mode bottleneck — same
ceiling as Clements 16-mode recon). No checkpoint is written below the
gate.

Usage:
    PYTHONPATH=. python -m experiments.mrr_pilot.pretrain_signed_hybrid_recon \
        --config experiments/mrr_pilot/config_mrr_signed_hybrid_n16_recon_pretrain.yaml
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
from src.tasks.mnist_classification import load_mnist_subset
from src.tasks.mnist_reconstruction import (
    HybridSignedMRRReconstructor,
    evaluate_reconstruction,
    train_reconstructor,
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
        help="With --resume: override cfg['task']['pretrain_epochs'].",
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
    rows_a = int(mrr_cfg["rows_a"])
    cols_a = int(mrr_cfg["cols_a"])
    physics = _physics_from_cfg(mrr_cfg.get("physics", {}))
    gen_a = torch.Generator().manual_seed(pretrain_seed)
    topology_a = build_mrr_bank_topology(
        rows=rows_a, cols=cols_a, physics=physics, generator=gen_a
    )

    task_cfg = cfg["task"]
    image_size = int(task_cfg.get("image_size", 28))
    target_rmse = float(task_cfg.get("target_rmse", 0.20))
    init_theta_mean = float(task_cfg.get("init_theta_mean", 0.0))
    init_std = float(task_cfg.get("init_std", 0.02))
    mrr_in_dim = int(task_cfg.get("mrr_in_dim", cols_a))
    dct_k_side = int(task_cfg.get("dct_k_side", 8))
    power_floor = float(task_cfg.get("power_floor", 0.01))
    if mrr_in_dim != cols_a:
        raise ValueError(
            f"task.mrr_in_dim ({mrr_in_dim}) must equal mrr.cols_a ({cols_a})"
        )

    aux_n_classes = int(task_cfg.get("aux_n_classes", 0))
    aux_classification_weight = float(task_cfg.get("aux_classification_weight", 0.0))
    model = HybridSignedMRRReconstructor(
        topology_a,
        image_size=image_size,
        mrr_in_dim=mrr_in_dim,
        dct_k_side=dct_k_side,
        power_floor=power_floor,
        init_theta_mean=init_theta_mean,
        init_std=init_std,
        aux_n_classes=aux_n_classes,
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
        prev_rmse = float(prev.get("val_rmse_ideal", float("nan")))
        print(
            f"resumed from {ckpt_path}: prev_epochs={prev_epochs}  "
            f"prev_rmse={prev_rmse:.4f}  last_loss={prev_losses[-1]:.5f}"
        )

    photonic_trainable = model.ideal_params.numel()
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    electronic_trainable = total_trainable - photonic_trainable
    print(
        f"architecture: HybridSignedMRRReconstructor  "
        f"rows_a={rows_a} cols_a={cols_a}  image_size={image_size}\n"
        f"trainable: {total_trainable} ({photonic_trainable} photonic + "
        f"{electronic_trainable} electronic, "
        f"{photonic_trainable/total_trainable:.1%} photonic)\n"
        f"calibration state: fc1={model.n_params_fc1}\n"
        f"target_rmse={target_rmse:.3f}  init_theta_mean={init_theta_mean:.4f}  "
        f"init_std={init_std:.3f}\n"
        f"physics: detuning_scale_nm={physics.detuning_scale_nm}  "
        f"fsr_nm={physics.fsr_nm}  Q={physics.q_factor}"
    )

    dataset_kind = str(task_cfg.get("dataset", "fashion_mnist"))
    train_data = load_mnist_subset(
        task_cfg["dataset_root"],
        train=True,
        n_samples=int(task_cfg["train_n"]),
        seed=pretrain_seed,
        dataset_kind=dataset_kind,
    )
    val_data = load_mnist_subset(
        task_cfg["dataset_root"],
        train=False,
        n_samples=int(task_cfg["test_n"]),
        seed=pretrain_seed,
        dataset_kind=dataset_kind,
    )
    print(f"dataset={dataset_kind}  train_n={len(train_data)}  test_n={len(val_data)}")

    pre = evaluate_reconstruction(model, val_data, params=model.ideal_params)
    print(
        f"pre-train val: rmse={pre['rmse']:.4f}  psnr={pre['psnr']:.2f} dB  "
        f"ssim={pre['ssim']:.3f}"
    )

    stopping = dict(task_cfg.get("pretrain_stopping", {}) or {})
    hard_cap = (
        int(args.additional_epochs) if args.resume and args.additional_epochs is not None
        else int(task_cfg["pretrain_epochs"])
    )

    def _prog(ep: int, info: dict) -> None:
        if "train_loss" in info:
            print(
                f"  [ep {ep:4d}] train_mse={info['train_loss']:.5f}  "
                f"val_rmse={info.get('val_rmse', float('nan')):.4f}  "
                f"val_psnr={info.get('val_psnr', float('nan')):.2f} dB  "
                f"val_ssim={info.get('val_ssim', float('nan')):.3f}",
                flush=True,
            )
        elif info.get("stopped_early"):
            print(
                f"  [ep {ep:4d}] converged: rel_impr={info['rel_impr']:.4g}",
                flush=True,
            )

    meta = train_reconstructor(
        model,
        train_data,
        val_data,
        epochs=hard_cap,
        lr=float(task_cfg["pretrain_lr"]),
        batch_size=int(task_cfg["pretrain_batch_size"]),
        min_epochs=int(stopping.get("min_epochs", 0)),
        convergence_window=int(stopping.get("convergence_window", 40)),
        convergence_rel_threshold=float(stopping.get("convergence_rel_threshold", 5.0e-3)),
        convergence_patience=int(stopping.get("convergence_patience", 2)),
        log_every=int(stopping.get("log_every", 20)),
        progress_hook=_prog,
        aux_classification_weight=aux_classification_weight,
    )
    new_losses = [float(x) for x in meta["train_losses"]]
    losses = prev_losses + new_losses
    print(
        f"  stopped after {len(new_losses)} new epochs "
        f"(total {len(losses)}, hard cap {hard_cap})"
    )

    post = evaluate_reconstruction(model, val_data, params=model.ideal_params)
    print(
        f"post-train val (ideal): rmse={post['rmse']:.4f}  "
        f"psnr={post['psnr']:.2f} dB  ssim={post['ssim']:.3f}"
    )
    aux_val_acc = float("nan")
    if aux_n_classes > 0 and meta.get("aux_classification_active"):
        with torch.no_grad():
            logits = model.forward_logits(val_data.x)
            aux_val_acc = float((logits.argmax(dim=-1) == val_data.y).float().mean().item())
        print(f"post-train val (ideal aux clf): top-1 acc = {aux_val_acc:.4f}")

    if post["rmse"] >= target_rmse:
        raise RuntimeError(
            f"Convergence gate failed: val_rmse={post['rmse']:.4f} >= "
            f"target_rmse={target_rmse:.4f}. No ckpt written to {ckpt_path}. "
            f"Last 10 epoch losses: {[f'{x:.5f}' for x in losses[-10:]]}"
        )

    ckpt = {
        "state_dict": model.state_dict(),
        "architecture": "HybridSignedMRRReconstructor",
        "config_path": str(args.config),
        "config_sha256": _config_sha256(args.config),
        "resolved_config": cfg,
        "rows_a": rows_a,
        "cols_a": cols_a,
        "image_size": image_size,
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
        "val_rmse_ideal": float(post["rmse"]),
        "val_psnr_ideal": float(post["psnr"]),
        "val_ssim_ideal": float(post["ssim"]),
        "target_rmse": float(target_rmse),
        "aux_n_classes": int(aux_n_classes),
        "aux_classification_weight": float(aux_classification_weight),
        "aux_val_acc_ideal": float(aux_val_acc),
        "train_losses": [float(x) for x in losses],
        "pretrain_seed": pretrain_seed,
        "init_theta_mean": float(init_theta_mean),
        "init_std": float(init_std),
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

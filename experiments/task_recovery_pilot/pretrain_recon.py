"""Pre-train the HYBRID (photonic-majority) reconstruction (autoencoder).

Architecture (Clements variant):
    DCT-16 (fixed) → complex field → Clements mesh (trainable, 240) →
    |·|² → Linear(16, 784) (trainable head) → reshape → (B,1,28,28)

Matches the classifier pre-train interface so the §2.3 deployment pipeline
(run_recon.py) can consume the checkpoint with no architectural branching.
Unlike the classifier:
  - loss is MSE on pixels
  - eval reports RMSE / PSNR / SSIM
  - `n_classes` slot in the config is repurposed as `image_size²` by the
    Reconstructor constructor — configs should NOT set n_classes here.

CLI mirrors pretrain_hybrid.py (--config, --output-path, --resume,
--additional-epochs). Selects Clements vs Reck from
cfg['mesh'].get('topology', 'clements').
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
from src.calibrator.reck import build_reck_mesh
from src.tasks.mnist_classification import load_mnist_subset
from src.tasks.mnist_reconstruction import (
    HybridClementsReconstructor,
    HybridReckReconstructor,
    evaluate_reconstruction,
    train_reconstructor,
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

    topology = str(cfg["mesh"].get("topology", "clements")).lower()
    n_modes = int(cfg["mesh"]["n_modes"])
    if topology == "clements":
        mesh = build_clements_mesh(n_modes)
        ModelCls = HybridClementsReconstructor
        arch_name = "HybridClementsReconstructor"
    elif topology == "reck":
        mesh = build_reck_mesh(n_modes)
        ModelCls = HybridReckReconstructor
        arch_name = "HybridReckReconstructor"
    else:
        raise ValueError(
            f"mesh.topology must be 'clements' or 'reck'; got {topology!r}"
        )

    task_cfg = cfg["task"]
    image_size = int(task_cfg.get("image_size", 28))
    init_theta_mean = float(task_cfg.get("init_theta_mean", 0.0))
    init_phi_mean = float(task_cfg.get("init_phi_mean", 0.0))

    model = ModelCls(
        mesh,
        image_size=image_size,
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
        prev_rmse = float(prev.get("val_rmse_ideal", float("nan")))
        prev_psnr = float(prev.get("val_psnr_ideal", float("nan")))
        print(
            f"resumed from {ckpt_path}: "
            f"prev_epochs={prev_epochs}  prev_rmse={prev_rmse:.4f}  "
            f"prev_psnr={prev_psnr:.2f} dB  "
            f"last_loss={prev_losses[-1]:.4f}"
        )

    photonic_trainable = int(mesh.n_params)
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    electronic_trainable = total_trainable - photonic_trainable
    print(
        f"architecture: {arch_name}  "
        f"n_modes={mesh.n_modes}  image_size={image_size}  "
        f"(decoder head: Linear({mesh.n_modes}, {image_size*image_size}))\n"
        f"trainable params: {total_trainable} total "
        f"({photonic_trainable} photonic + {electronic_trainable} electronic, "
        f"{photonic_trainable/total_trainable:.1%} photonic)\n"
        f"init_theta_mean={init_theta_mean:.4f}  "
        f"init_phi_mean={init_phi_mean:.4f}"
    )

    dataset_kind = str(task_cfg.get("dataset", "mnist"))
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
    print(f"dataset={dataset_kind}")
    print(f"train_n={len(train_data)}  test_n={len(val_data)}")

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

    ckpt = {
        "state_dict": model.state_dict(),
        "architecture": arch_name,
        "topology": topology,
        "config_path": str(args.config),
        "config_sha256": _config_sha256(args.config),
        "resolved_config": cfg,
        "mesh_n_modes": mesh.n_modes,
        "image_size": image_size,
        "val_rmse_ideal": float(post["rmse"]),
        "val_psnr_ideal": float(post["psnr"]),
        "val_ssim_ideal": float(post["ssim"]),
        "train_losses": [float(x) for x in losses],
        "pretrain_seed": pretrain_seed,
        "init_theta_mean": float(init_theta_mean),
        "init_phi_mean": float(init_phi_mean),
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

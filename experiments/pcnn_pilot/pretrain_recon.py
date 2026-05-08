"""Pre-train the HYBRID PCNN reconstructor (K=7, image-reconstruction head).

Architecture: HybridPCNNReconstructor
  - Photonic: K=7 PCNN conv, Cin=1, Cout=64  → 3136 photonic detunes
  - Activation/Pool: tanh + AdaptiveAvgPool2d(1)             (0 params)
  - Decoder: nn.Linear(Cout, 784)                            (≈51k electronic)

Trainable split: 3136 photonic / ~50,960 electronic — photonic is ≈ 6 %.
This is by design (mirrors HybridClementsReconstructor): the §2.3 calibration
loop only acts on ``ideal_params`` (the photonic detunes), so calibration
remains a pure photonic contrast even though the decoder head dominates
trainable count.

Convergence: train_reconstructor's val_rmse-based early stop. Gate is on
``final_val_rmse ≤ args.target_rmse``; default 0.16 is permissive (Clements
on MNIST plateaus around 0.13). If above gate, raises and writes no
checkpoint.

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot.pretrain_recon \
        --train-n 20000 --val-n 2000 --epochs 200 --lr 3e-3 \
        --output-path outputs/pcnn_pilot_hybrid_recon/classifier.pt
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.calibrator import build_pcnn_conv_topology
from src.tasks.mnist_classification import load_mnist_subset
from src.tasks.mnist_reconstruction import (
    HybridPCNNReconstructor,
    evaluate_reconstruction,
    train_reconstructor,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default="dataset_tmp")
    parser.add_argument("--dataset-kind", type=str, default="mnist",
                        help="mnist | fashion_mnist")
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--train-n", type=int, default=20000)
    parser.add_argument("--val-n", type=int, default=2000)
    parser.add_argument("--kernel-size", type=int, default=7)
    parser.add_argument("--out-channels", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=28)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=31337)
    parser.add_argument("--target-rmse", type=float, default=0.16,
                        help="convergence-gate ceiling on val_rmse")
    parser.add_argument("--min-epochs", type=int, default=100)
    parser.add_argument("--convergence-window", type=int, default=40)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    pad = args.kernel_size // 2
    topology = build_pcnn_conv_topology(
        in_channels=1,
        out_channels=args.out_channels,
        kernel_size=args.kernel_size,
        padding=pad,
    )
    model = HybridPCNNReconstructor(
        topology, image_size=args.image_size, seed=args.seed
    )

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    photonic_trainable = model.ideal_params.numel()
    electronic_trainable = total_trainable - photonic_trainable
    print(
        f"architecture: HybridPCNNReconstructor  "
        f"K={args.kernel_size} Cout={args.out_channels} image_size={args.image_size}\n"
        f"trainable params: {total_trainable} "
        f"({photonic_trainable} photonic + {electronic_trainable} electronic, "
        f"{photonic_trainable/total_trainable:.1%} photonic)\n"
        f"target_rmse={args.target_rmse:.4f}  seed={args.seed}  "
        f"dataset={args.dataset_kind}"
    )

    train_data = load_mnist_subset(
        args.dataset_root, train=True, n_samples=args.train_n, seed=args.seed,
        dataset_kind=args.dataset_kind,
    )
    val_data = load_mnist_subset(
        args.dataset_root, train=False, n_samples=args.val_n, seed=args.seed + 1,
        dataset_kind=args.dataset_kind,
    )
    print(f"train_n={len(train_data)}  val_n={len(val_data)}")

    pre = evaluate_reconstruction(model, val_data)
    print(f"pre-train val: rmse={pre['rmse']:.4f}  psnr={pre['psnr']:.2f}  ssim={pre['ssim']:.4f}")

    def _hook(ep: int, info: dict) -> None:
        if "val_rmse" in info:
            print(
                f"  epoch {ep:>4}/{args.epochs}  "
                f"train_loss={info['train_loss']:.4f}  "
                f"val_rmse={info['val_rmse']:.4f}  "
                f"psnr={info['val_psnr']:.2f}  ssim={info['val_ssim']:.4f}"
            )
        elif info.get("stopped_early"):
            print(f"  stopped early at epoch {ep}: rel_impr={info['rel_impr']:.5f}")

    meta = train_reconstructor(
        model,
        train_data,
        val_data,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        min_epochs=args.min_epochs,
        convergence_window=args.convergence_window,
        log_every=args.log_every,
        progress_hook=_hook,
    )
    final = evaluate_reconstruction(model, val_data)
    print(
        f"post-train val: rmse={final['rmse']:.4f}  psnr={final['psnr']:.2f}  "
        f"ssim={final['ssim']:.4f}  target_rmse={args.target_rmse:.4f}  "
        f"epochs_trained={meta['epochs_trained']}  best_epoch={meta['best_val_epoch']}"
    )

    if final["rmse"] > args.target_rmse:
        raise RuntimeError(
            f"Convergence gate failed: val_rmse={final['rmse']:.4f} > "
            f"target={args.target_rmse:.4f}. No checkpoint written."
        )

    ckpt = {
        "state_dict": model.state_dict(),
        "architecture": "HybridPCNNReconstructor",
        "kernel_size": args.kernel_size,
        "out_channels": args.out_channels,
        "image_size": args.image_size,
        "n_classes": args.image_size * args.image_size,  # for registry parity
        "accuracy_ideal": float(final["psnr"]),  # legacy slot, store PSNR for sanity
        "val_rmse": float(final["rmse"]),
        "val_psnr": float(final["psnr"]),
        "val_ssim": float(final["ssim"]),
        "best_val_rmse": float(meta["best_val_rmse"]),
        "best_val_epoch": int(meta["best_val_epoch"]),
        "target_rmse": float(args.target_rmse),
        "train_losses": [float(x) for x in meta["train_losses"]],
        "val_rmse_log": [(int(e), float(v)) for e, v in meta["val_rmse_log"]],
        "epochs_used": int(meta["epochs_trained"]),
        "pretrain_seed": args.seed,
        "total_trainable": int(total_trainable),
        "photonic_trainable": int(photonic_trainable),
        "electronic_trainable": int(electronic_trainable),
        "dataset_kind": args.dataset_kind,
        "train_n": int(args.train_n),
        "val_n": int(args.val_n),
        "lr": float(args.lr),
        "batch_size": int(args.batch_size),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
    }
    torch.save(ckpt, args.output_path)
    print(f"wrote {args.output_path}  (passed val_rmse ≤{args.target_rmse:.4f} gate)")


if __name__ == "__main__":
    main()

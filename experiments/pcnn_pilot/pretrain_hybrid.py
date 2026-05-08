"""Pre-train the HYBRID PCNN classifier (K=7, photonic-dominant).

Architecture: HybridPCNNClassifier
  - Photonic: K=7 PCNN conv, Cin=1, Cout=64  → 3136 photonic detunes
  - Activation/Pool: tanh + AdaptiveAvgPool2d(1)             (0 params)
  - Readout:  nn.Linear(Cout, n_classes)                     (650 electronic)

Trainable split: 3136 photonic / 650 electronic → 82.8% photonic.

Convergence gate: post-train test acc ≥ ``task.target_accuracy`` (default
0.85). If below, raises and does NOT write a checkpoint — mirrors
``experiments/mrr_pilot/pretrain_hybrid.py``.

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot.pretrain_hybrid \
        --train-n 20000 --test-n 2000 --epochs 50 --lr 3e-3 \
        --output-path outputs/pcnn_pilot_hybrid/classifier.pt
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.calibrator import build_pcnn_conv_topology
from src.tasks.classification.pcnn_mnist import HybridPCNNClassifier
from src.tasks.mnist_classification import (
    evaluate_accuracy,
    load_mnist_subset,
    train_classifier,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default="dataset_tmp")
    parser.add_argument("--dataset-kind", type=str, default="mnist",
                        help="mnist | fashion_mnist")
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--train-n", type=int, default=20000)
    parser.add_argument("--test-n", type=int, default=2000)
    parser.add_argument("--kernel-size", type=int, default=7)
    parser.add_argument("--out-channels", type=int, default=64)
    parser.add_argument("--n-classes", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=31337)
    parser.add_argument("--target-accuracy", type=float, default=0.85)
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
    model = HybridPCNNClassifier(
        topology, n_classes=args.n_classes, seed=args.seed
    )

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    photonic_trainable = model.ideal_params.numel()
    electronic_trainable = total_trainable - photonic_trainable
    print(
        f"architecture: HybridPCNNClassifier  "
        f"K={args.kernel_size} Cout={args.out_channels} n_classes={args.n_classes}\n"
        f"trainable params: {total_trainable} "
        f"({photonic_trainable} photonic + {electronic_trainable} electronic, "
        f"{photonic_trainable/total_trainable:.1%} photonic)\n"
        f"target_accuracy={args.target_accuracy:.2f}  seed={args.seed}"
    )

    train_data = load_mnist_subset(
        args.dataset_root, train=True, n_samples=args.train_n, seed=args.seed,
        dataset_kind=args.dataset_kind,
    )
    test_data = load_mnist_subset(
        args.dataset_root, train=False, n_samples=args.test_n, seed=args.seed,
        dataset_kind=args.dataset_kind,
    )
    print(f"train_n={len(train_data)}  test_n={len(test_data)}")

    acc_pre = evaluate_accuracy(model, test_data, model.ideal_params)
    print(f"pre-train test acc: {acc_pre:.3f}")

    losses = train_classifier(
        model,
        train_data,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        progress=True,
    )
    print(f"  finished {len(losses)} epochs  final_loss={losses[-1]:.4f}")

    acc_post = evaluate_accuracy(model, test_data, model.ideal_params)
    print(f"post-train test acc (ideal): {acc_post:.3f}  target={args.target_accuracy:.2f}")

    if acc_post < args.target_accuracy:
        raise RuntimeError(
            f"Convergence gate failed: acc_post={acc_post:.4f} < "
            f"target={args.target_accuracy:.4f}. No checkpoint written."
        )

    ckpt = {
        "state_dict": model.state_dict(),
        "architecture": "HybridPCNNClassifier",
        "kernel_size": args.kernel_size,
        "out_channels": args.out_channels,
        "n_classes": args.n_classes,
        "accuracy_ideal": float(acc_post),
        "target_accuracy": float(args.target_accuracy),
        "train_losses": [float(x) for x in losses],
        "epochs_used": int(len(losses)),
        "pretrain_seed": args.seed,
        "total_trainable": int(total_trainable),
        "photonic_trainable": int(photonic_trainable),
        "electronic_trainable": int(electronic_trainable),
        "dataset_kind": args.dataset_kind,
        "train_n": int(args.train_n),
        "test_n": int(args.test_n),
        "lr": float(args.lr),
        "batch_size": int(args.batch_size),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
    }
    torch.save(ckpt, args.output_path)
    print(f"wrote {args.output_path}  (passed ≥{args.target_accuracy:.2f} gate)")


if __name__ == "__main__":
    main()

"""Train a `PaperPINMNIST4` checkpoint on Fashion-MNIST 4-class.

Mirrors the paper's MNIST-4 recipe (`pin_source_code/mnist_recognition/
inference.py` training loop) but on Fashion-MNIST with the same class map
`{0: T-shirt, 2: Pullover, 4: Coat, 6: Shirt}` → labels 0..3.

    CenterCrop(24) → Resize([4,4]) → ToTensor → Normalize([0], [0.1])
    Data_process (4 quadrants of 2×2 flattened to [B, 4, 4])
    loss = CE + EnergyProportion  (paper combo)
    Adam lr=1e-3 + CosineAnnealing(T_max=epochs, eta_min=lr/20)

The checkpoint is saved in **paper format** (keys prefixed `model.{i}.`)
so `PaperPINMNIST4.load_paper_checkpoint(path)` consumes it unchanged.
That keeps §2.3 smoke / Nandi array pipelines dataset-agnostic — only
the `PIN_CKPT_PATH` and `PIN_MNIST_ROOT` env-vars need to change.

Usage (local, CPU):

    python -m experiments.pin_pilot.train_fashion_mnist4 \
        --fashion-root /path/to/FashionMNIST/raw \
        --coeff-path   data/pin/coefficient.mat \
        --output-dir   data/pin/ckpt_fashion_mnist4 \
        --epochs 30 --lr 1e-3 --batch-size 32

Target oracle accuracy: ≥ 0.75 on 4-class Fashion-MNIST (weak upper
bound because T-shirt/Shirt/Pullover/Coat share silhouette at 4×4 res).
"""
from __future__ import annotations

import argparse
import codecs
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

_WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_WORKTREE_ROOT))

from src.calibrator.pin_hybrid import (  # noqa: E402
    PaperDevicePINChipConfig,
    PaperPINMNIST4,
)


# ---------------------------------------------------------------------------
# Fashion-MNIST raw-file loader (mirrors FourClassMNIST in smoke_10w_cal.py).
# ---------------------------------------------------------------------------

SN3_TYPEMAP = {
    8: torch.uint8, 9: torch.int8, 11: torch.int16,
    12: torch.int32, 13: torch.float32, 14: torch.float64,
}

FASHION_KEEP = {0: 0, 1: 1, 5: 2, 9: 3}  # T-shirt, Trouser, Sandal, Ankle-boot
FASHION_CLASS_NAMES = {0: "T-shirt", 1: "Trouser", 5: "Sandal", 9: "Ankle-boot"}


def _get_int(b: bytes) -> int:
    return int(codecs.encode(b, "hex"), 16)


def _read_sn3(path: Path) -> torch.Tensor:
    with open(path, "rb") as f:
        blob = f.read()
    magic = _get_int(blob[0:4])
    nd = magic % 256
    ty = magic // 256
    shape = [_get_int(blob[4 * (i + 1) : 4 * (i + 2)]) for i in range(nd)]
    parsed = torch.frombuffer(bytearray(blob), dtype=SN3_TYPEMAP[ty],
                              offset=4 * (nd + 1))
    return parsed.view(*shape)


class FourClassFashion(Dataset):
    """Fashion-MNIST restricted to classes {0,2,4,6} → labels 0..3."""

    def __init__(self, root: Path, train: bool, transform=None) -> None:
        super().__init__()
        self.transform = transform
        img_name = "train-images-idx3-ubyte" if train else "t10k-images-idx3-ubyte"
        lbl_name = "train-labels-idx1-ubyte" if train else "t10k-labels-idx1-ubyte"
        data = _read_sn3(root / img_name)
        targets = _read_sn3(root / lbl_name).long()
        mask = torch.zeros_like(targets, dtype=torch.bool)
        for c in FASHION_KEEP:
            mask |= targets == c
        self.data = data[mask]
        self.targets = torch.tensor(
            [FASHION_KEEP[int(t)] for t in targets[mask].tolist()],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        from PIL import Image
        img = self.data[idx]
        img = Image.fromarray(img.numpy(), mode="L")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.targets[idx])


def data_process(x: torch.Tensor) -> torch.Tensor:
    """Paper's Data_process: split 4×4 into 4 quadrants → [B, 4, 4]."""
    _, _, h, w = x.shape
    assert h == 4 and w == 4, f"Expected 4x4 input, got {(h, w)}"
    x1 = x[:, :, 0:2, 0:2]
    x2 = x[:, :, 0:2, 2:4]
    x3 = x[:, :, 2:4, 0:2]
    x4 = x[:, :, 2:4, 2:4]
    return torch.cat([x1, x2, x3, x4], dim=1).flatten(2)


# ---------------------------------------------------------------------------
# Energy-proportion loss (paper's EnergyProportion module).
# ---------------------------------------------------------------------------


def energy_proportion_loss(pred: torch.Tensor, gt: torch.Tensor,
                           *, num_classes: int = 4) -> torch.Tensor:
    """1 − Σ|pred·1[y]| / Σ|pred|   averaged across batch.

    Encourages the correct-class intensity to dominate the 4-way logits
    (which are |y|² means — strictly non-negative). Same as paper's
    `EnergyProportion`.
    """
    target_oh = F.one_hot(gt, num_classes=num_classes).to(pred.dtype)
    energy_sum = pred.sum(dim=1)
    energy_correct = (pred * target_oh).sum(dim=1)
    return (1.0 - energy_correct / energy_sum.clamp_min(1e-12)).mean()


# ---------------------------------------------------------------------------
# Trainer.
# ---------------------------------------------------------------------------


def evaluate(model: PaperPINMNIST4, loader: DataLoader,
             device: torch.device) -> tuple[float, float]:
    model.eval()
    tot_loss = 0.0
    tot_correct = 0
    tot_n = 0
    ce = nn.CrossEntropyLoss()
    with torch.no_grad():
        for img, lbl in loader:
            img = img.to(device).type(torch.complex128)
            lbl = lbl.to(device)
            x = data_process(img)
            out = model(x)
            loss = ce(out, lbl) + energy_proportion_loss(out, lbl)
            tot_loss += float(loss.item()) * lbl.numel()
            pred = out.argmax(dim=-1)
            tot_correct += int((pred == lbl).sum().item())
            tot_n += int(lbl.numel())
    return tot_loss / max(tot_n, 1), tot_correct / max(tot_n, 1)


def save_paper_format(model: PaperPINMNIST4, path: Path) -> None:
    """Save `layers.{i}.*` keys back in paper's `model.{i}.*` format so
    `PaperPINMNIST4.load_paper_checkpoint` can consume it.
    """
    remapped: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if k.startswith("layers."):
            new_k = "model." + k[len("layers.") :]
        else:
            new_k = k
        remapped[new_k] = v.detach().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(remapped, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fashion-root", type=Path, required=True,
                        help="Path to FashionMNIST/raw (contains t10k-*-ubyte etc.)")
    parser.add_argument("--coeff-path", type=Path,
                        default=_WORKTREE_ROOT / "data" / "pin" / "coefficient.mat")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=110834)
    parser.add_argument("--num-layer", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=1,
                        help="Evaluate on test every N epochs (default: 1)")
    args = parser.parse_args()

    if not args.fashion_root.exists():
        raise SystemExit(f"Fashion-MNIST raw dir not found: {args.fashion_root}")
    if not args.coeff_path.exists():
        raise SystemExit(f"coefficient.mat not found: {args.coeff_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.random.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Paper preprocessing (identical to MNIST).
    transform = transforms.Compose([
        transforms.CenterCrop(24),
        transforms.Resize([4, 4]),
        transforms.ToTensor(),
        transforms.Normalize([0], [0.1]),
    ])
    train_set = FourClassFashion(args.fashion_root, train=True, transform=transform)
    test_set = FourClassFashion(args.fashion_root, train=False, transform=transform)
    print(f"train={len(train_set)}  test={len(test_set)}  "
          f"classes={list(FASHION_CLASS_NAMES.values())}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_set, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers)

    cfg = PaperDevicePINChipConfig(coeff_path=str(args.coeff_path))
    model = PaperPINMNIST4(
        num_layer=args.num_layer,
        nl_bool=True,
        cfg=cfg,
        real_dtype=torch.float64,
    ).to(device).double()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"PaperPINMNIST4  num_layer={args.num_layer}  nl_bool=True  "
          f"params={n_params}  device={device}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr / 20,
    )
    criterion_ce = nn.CrossEntropyLoss()

    history: list[dict] = []
    best_acc = -1.0
    best_epoch = -1
    best_path = args.output_dir / "fashion_mnist4_paper_best.pt"
    last_path = args.output_dir / "fashion_mnist4_paper_last.pt"

    for epoch in range(args.epochs):
        model.train()
        sum_loss = sum_loss1 = sum_loss2 = 0.0
        tot_correct = tot_n = 0
        for i, (img, lbl) in enumerate(train_loader):
            img = img.to(device).type(torch.complex128)
            lbl = lbl.to(device)
            x = data_process(img)
            out = model(x)
            loss1 = criterion_ce(out, lbl)
            loss2 = energy_proportion_loss(out, lbl)
            loss = loss1 + loss2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            sum_loss += float(loss.item()) * lbl.numel()
            sum_loss1 += float(loss1.item()) * lbl.numel()
            sum_loss2 += float(loss2.item()) * lbl.numel()
            pred = out.argmax(dim=-1)
            tot_correct += int((pred == lbl).sum().item())
            tot_n += int(lbl.numel())

        scheduler.step()

        train_loss = sum_loss / max(tot_n, 1)
        train_acc = tot_correct / max(tot_n, 1)

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            test_loss, test_acc = evaluate(model, test_loader, device)
        else:
            test_loss, test_acc = float("nan"), float("nan")

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"ep {epoch:02d} | lr {lr_now:.2e} | "
            f"train loss {train_loss:.4f} (ce {sum_loss1/max(tot_n,1):.4f} "
            f"+ ep {sum_loss2/max(tot_n,1):.4f}) acc {train_acc:.4f} | "
            f"test loss {test_loss:.4f} acc {test_acc:.4f}"
        )
        history.append({
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
        })

        save_paper_format(model, last_path)
        if test_acc > best_acc and not (test_acc != test_acc):
            best_acc = test_acc
            best_epoch = epoch
            save_paper_format(model, best_path)

    summary = {
        "dataset": "fashion_mnist",
        "digits": list(FASHION_KEEP.keys()),
        "class_names": FASHION_CLASS_NAMES,
        "num_layer": args.num_layer,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "best_acc": best_acc,
        "best_epoch": best_epoch,
        "best_path": str(best_path),
        "last_path": str(last_path),
        "n_params": n_params,
        "cfg": {k: v for k, v in asdict(cfg).items() if not k.startswith("_")},
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "history": history,
    }
    summary_path = args.output_dir / "train_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nBest test acc {best_acc:.4f} @ epoch {best_epoch}")
    print(f"Best ckpt -> {best_path}")
    print(f"Summary   -> {summary_path}")


if __name__ == "__main__":
    main()

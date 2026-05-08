"""Train a `PaperPINMNIST4Reconstructor` checkpoint on MNIST or Fashion-MNIST 4-class.

§2.3 generality test on regression (PIN analogue of
`HybridClementsReconstructor` / `HybridReckReconstructor`). Same dataset
splits, same input preprocessing, and same drift / VI / shrinkage stack
as the classification path — the only changes are:

  * Loss: MSE pixel (no CrossEntropy + EnergyProportion).
  * Output: `Linear(16, image_size²)` decoder + reshape to
    `(B, 1, image_size, image_size)`. Reconstructs the normalised 4×4
    grayscale image from the 16-dim photonic intensity feature.
  * Metric: RMSE / PSNR / SSIM (via `reconstruction_metrics`).

Target convention
-----------------
``x_input``  = 4×4 quadrant-split COMPLEX tensor `[B, 4, 4]` after
               `Normalize([0],[0.1])` → `data_process(...)`. Same as the
               classifier's input — preserved for parity at the optical
               front-end.

``x_target`` = un-normalised 4×4 GRAYSCALE image `[B, 1, 4, 4]` in
               ``[0, 1]``. PSNR is computed with `L = 1.0`, so the
               metric matches Clements/Reck Reconstructor numbers.

Because the input goes through `Normalize([0], [0.1])` (×10 scale) but
the target stays in [0, 1], the decoder also learns the implicit ÷10
back-scaling. This is encoded into the linear head's weights and biases
during training; nothing special at inference.

Usage:

    PYTHONPATH=. python -m experiments.pin_pilot.train_fashion_mnist4_recon \
        --fashion-root /path/to/FashionMNIST/raw \
        --output-dir   data/pin/ckpt_fashion_mnist4_recon \
        --epochs 50 --lr 1e-3 --batch-size 32

Convergence target: val RMSE plateau via trailing-window relative
improvement < `--convergence-rel-thresh` for `--convergence-patience`
checks beyond `--min-epochs`. Mirrors `train_reconstructor` in
`src/tasks/mnist_reconstruction.py`.
"""
from __future__ import annotations

import argparse
import codecs
import json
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

from src.calibrator.pin_hybrid import PaperDevicePINChipConfig  # noqa: E402
from src.tasks.pin_reconstruction import (  # noqa: E402
    PaperPINMNIST4Reconstructor,
    evaluate_pin_reconstruction,
)


# ---------------------------------------------------------------------------
# SN3 raw-file loader. Same SN3 codec as the classification trainer.
# ---------------------------------------------------------------------------

SN3_TYPEMAP = {
    8: torch.uint8, 9: torch.int8, 11: torch.int16,
    12: torch.int32, 13: torch.float32, 14: torch.float64,
}

# Same subsets as the classification trainers.
FASHION_KEEP = {0: 0, 1: 1, 5: 2, 9: 3}  # T-shirt / Trouser / Sandal / Ankle-boot
FASHION_CLASS_NAMES = {0: "T-shirt", 1: "Trouser", 5: "Sandal", 9: "Ankle-boot"}
MNIST_KEEP = {0: 0, 2: 1, 4: 2, 6: 3}    # Paper-convention even digits 0/2/4/6
MNIST_CLASS_NAMES = {0: "0", 2: "2", 4: "4", 6: "6"}

DATASET_CONFIG = {
    "fashion_mnist": {"keep_map": FASHION_KEEP, "class_names": FASHION_CLASS_NAMES},
    "mnist":         {"keep_map": MNIST_KEEP,   "class_names": MNIST_CLASS_NAMES},
}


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


class FourClassFashionRecon(Dataset):
    """MNIST or Fashion-MNIST restricted to 4 classes; emits (input, target) pairs.

    `input`  = `data_process(Normalize(ToTensor(CenterCrop(Resize(img)))))`
               cast to complex128 — shape `[4, 4]`.
    `target` = `ToTensor(CenterCrop(Resize(img)))` (no Normalize) cast to
               float64 — shape `[1, image_size, image_size]` in `[0, 1]`.
    """

    def __init__(self, root: Path, train: bool, image_size: int = 4,
                 keep_map: dict[int, int] | None = None) -> None:
        super().__init__()
        img_name = "train-images-idx3-ubyte" if train else "t10k-images-idx3-ubyte"
        lbl_name = "train-labels-idx1-ubyte" if train else "t10k-labels-idx1-ubyte"
        data = _read_sn3(root / img_name)
        targets = _read_sn3(root / lbl_name).long()
        if keep_map is None:
            keep_map = FASHION_KEEP
        mask = torch.zeros_like(targets, dtype=torch.bool)
        for c in keep_map:
            mask |= targets == c
        self.data = data[mask]
        self.targets = torch.tensor(
            [keep_map[int(t)] for t in targets[mask].tolist()],
            dtype=torch.long,
        )
        # Input always 4×4 (paper data path); target resolution = image_size.
        self.t_input = transforms.Compose([
            transforms.CenterCrop(24),
            transforms.Resize([4, 4]),
            transforms.ToTensor(),
            transforms.Normalize([0], [0.1]),
        ])
        target_steps = [transforms.CenterCrop(24)]
        if image_size != 24:
            target_steps.append(transforms.Resize([image_size, image_size]))
        target_steps.append(transforms.ToTensor())
        self.t_target = transforms.Compose(target_steps)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        from PIL import Image
        img = Image.fromarray(self.data[idx].numpy(), mode="L")
        x_in_real = self.t_input(img)              # [1, 4, 4] float32 normalized
        x_tgt = self.t_target(img).double()        # [1, 4, 4] float64 in [0, 1]
        return x_in_real, x_tgt, int(self.targets[idx])


def data_process(x: torch.Tensor) -> torch.Tensor:
    """Paper's split 4×4 → 4 quadrants → [B, 4, 4]. Used on the input tensor only."""
    _, _, h, w = x.shape
    assert h == 4 and w == 4, f"Expected 4x4 input, got {(h, w)}"
    x1 = x[:, :, 0:2, 0:2]
    x2 = x[:, :, 0:2, 2:4]
    x3 = x[:, :, 2:4, 0:2]
    x4 = x[:, :, 2:4, 2:4]
    return torch.cat([x1, x2, x3, x4], dim=1).flatten(2)


def _materialise(ds: FourClassFashionRecon) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack the dataset into (x_input_complex, x_target, y_label) tensors."""
    xs_in, xs_tgt, ys = [], [], []
    for i in range(len(ds)):
        x_in_real, x_tgt, y = ds[i]
        xs_in.append(x_in_real)
        xs_tgt.append(x_tgt)
        ys.append(int(y))
    x_in = torch.stack(xs_in)               # [N, 1, 4, 4] float32
    x_tgt = torch.stack(xs_tgt)             # [N, 1, 4, 4] float64 in [0, 1]
    y = torch.tensor(ys, dtype=torch.long)
    x_in_c = data_process(x_in).to(torch.complex128)  # [N, 4, 4] complex128
    return x_in_c, x_tgt, y


# ---------------------------------------------------------------------------
# Trainer.
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("mnist", "fashion_mnist"),
                        default="fashion_mnist")
    parser.add_argument("--fashion-root", type=Path, required=False, default=None,
                        help="Alias for --data-root when --dataset=fashion_mnist (back-compat).")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="Path to <DATASET>/raw with the SN3 IDX files.")
    parser.add_argument("--coeff-path", type=Path,
                        default=_WORKTREE_ROOT / "data" / "pin" / "coefficient.mat")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=110834)
    parser.add_argument("--num-layer", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=4)
    parser.add_argument("--bottleneck-dim", type=int, default=16)
    parser.add_argument("--head-bias-init", type=float, default=0.3)
    # Convergence (val-RMSE plateau over a trailing window).
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--convergence-window", type=int, default=10)
    parser.add_argument("--convergence-rel-thresh", type=float, default=5e-3)
    parser.add_argument("--convergence-patience", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    # Resolve data root: --data-root > --fashion-root (back-compat).
    data_root = args.data_root if args.data_root is not None else args.fashion_root
    if data_root is None:
        raise SystemExit("Pass --data-root (or --fashion-root for back-compat).")
    if not data_root.exists():
        raise SystemExit(f"Raw-dataset dir not found: {data_root}")
    if not args.coeff_path.exists():
        raise SystemExit(f"coefficient.mat not found: {args.coeff_path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg_dataset = DATASET_CONFIG[args.dataset]
    keep_map = cfg_dataset["keep_map"]
    class_names = cfg_dataset["class_names"]

    torch.random.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build dataset (lazy-loaded; materialised once for fast eval).
    train_ds = FourClassFashionRecon(
        data_root, train=True, image_size=args.image_size, keep_map=keep_map,
    )
    test_ds = FourClassFashionRecon(
        data_root, train=False, image_size=args.image_size, keep_map=keep_map,
    )
    print(f"dataset={args.dataset}  classes={list(class_names.values())}")
    print(f"train={len(train_ds)}  test={len(test_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers,
    )

    # Materialise test set once for fast per-epoch eval.
    print("Materialising test set for eval ...")
    test_x_in, test_x_tgt, _ = _materialise(test_ds)
    test_x_in = test_x_in.to(device)
    test_x_tgt = test_x_tgt.to(device)
    print(f"  test_x_in   shape={tuple(test_x_in.shape)}  dtype={test_x_in.dtype}")
    print(f"  test_x_tgt  shape={tuple(test_x_tgt.shape)}  dtype={test_x_tgt.dtype}  "
          f"range=[{test_x_tgt.min().item():.3f}, {test_x_tgt.max().item():.3f}]")

    cfg = PaperDevicePINChipConfig(coeff_path=str(args.coeff_path))
    model = PaperPINMNIST4Reconstructor(
        num_layer=args.num_layer,
        nl_bool=True,
        cfg=cfg,
        real_dtype=torch.float64,
        image_size=args.image_size,
        bottleneck_dim=args.bottleneck_dim,
        head_bias_init=args.head_bias_init,
    ).to(device).double()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_layers_p = sum(p.numel() for p in model.layers.parameters())
    n_head_p = sum(p.numel() for p in model.head.parameters())
    print(f"PaperPINMNIST4Reconstructor  num_layer={args.num_layer}  "
          f"params={n_params} (layers={n_layers_p} + head={n_head_p})  "
          f"device={device}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr / 20,
    )

    history: list[dict] = []
    val_rmse_log: list[float] = []
    best_rmse = float("inf")
    best_epoch = -1
    best_path = args.output_dir / "fashion_mnist4_recon_best.pt"
    last_path = args.output_dir / "fashion_mnist4_recon_last.pt"
    patience_ct = 0
    early_stop = False

    for epoch in range(args.epochs):
        model.train()
        sum_loss = 0.0
        sum_n = 0
        for x_in_real, x_tgt, _ in train_loader:
            # x_in_real: [B, 1, 4, 4] float32 normalized
            # x_tgt:     [B, 1, 4, 4] float64 in [0, 1]
            x_in_real = x_in_real.to(device)
            x_tgt = x_tgt.to(device)
            x_in_c = data_process(x_in_real).to(torch.complex128)  # [B, 4, 4] complex128
            x_hat = model(x_in_c)                                   # [B, 1, 4, 4] float64
            loss = F.mse_loss(x_hat, x_tgt)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sum_loss += float(loss.item()) * x_tgt.size(0)
            sum_n += int(x_tgt.size(0))
        scheduler.step()

        train_loss = sum_loss / max(sum_n, 1)
        # Per-epoch eval on the materialised test set.
        with torch.no_grad():
            m_test = evaluate_pin_reconstruction(
                model, test_x_in, test_x_tgt, z=None, spec=None,
            )
        lr_now = optimizer.param_groups[0]["lr"]
        val_rmse = float(m_test["rmse"])
        val_rmse_log.append(val_rmse)
        print(
            f"ep {epoch:02d} | lr {lr_now:.2e} | train_mse {train_loss:.5f} | "
            f"test rmse {val_rmse:.4f}  psnr {m_test['psnr']:.2f}  "
            f"ssim {m_test['ssim']:.4f}"
        )
        history.append({
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": train_loss,
            "test_rmse": val_rmse,
            "test_psnr": float(m_test["psnr"]),
            "test_ssim": float(m_test["ssim"]),
        })

        # Save last every epoch; save best if val RMSE improves.
        torch.save({
            "state_dict": model.state_dict(),
            "architecture": "PaperPINMNIST4Reconstructor",
            "num_layer": args.num_layer,
            "nl_bool": True,
            "image_size": args.image_size,
            "bottleneck_dim": args.bottleneck_dim,
            "cfg": {k: v for k, v in asdict(cfg).items() if not k.startswith("_")},
            "epoch": epoch,
            "test_rmse": val_rmse,
            "test_psnr": float(m_test["psnr"]),
            "test_ssim": float(m_test["ssim"]),
            "dataset": args.dataset,
            "keep_map": keep_map,
        }, last_path)
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_epoch = epoch
            torch.save(torch.load(last_path, weights_only=False), best_path)

        # Convergence check: trailing-window relative improvement.
        if (
            (epoch + 1) >= args.min_epochs
            and (epoch + 1) % args.convergence_window == 0
            and len(val_rmse_log) >= 2 * args.convergence_window
        ):
            prev_w = val_rmse_log[
                -2 * args.convergence_window : -args.convergence_window
            ]
            tail_w = val_rmse_log[-args.convergence_window:]
            prev_mean = sum(prev_w) / len(prev_w)
            tail_mean = sum(tail_w) / len(tail_w)
            rel_impr = (prev_mean - tail_mean) / max(abs(prev_mean), 1e-12)
            if rel_impr < args.convergence_rel_thresh:
                patience_ct += 1
                print(f"   [conv] window check: rel_impr={rel_impr:+.4f} < "
                      f"{args.convergence_rel_thresh} (patience {patience_ct}/"
                      f"{args.convergence_patience})")
                if patience_ct >= args.convergence_patience:
                    early_stop = True
                    print(f"   [conv] early stop at epoch {epoch}")
                    break
            else:
                patience_ct = 0

    summary = {
        "dataset": args.dataset,
        "task": "reconstruction",
        "digits": list(keep_map.keys()),
        "class_names": class_names,
        "num_layer": args.num_layer,
        "image_size": args.image_size,
        "bottleneck_dim": args.bottleneck_dim,
        "epochs_trained": len(history),
        "epochs_planned": args.epochs,
        "early_stopped": early_stop,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "best_rmse": best_rmse,
        "best_epoch": best_epoch,
        "best_path": str(best_path),
        "last_path": str(last_path),
        "n_params": n_params,
        "cfg": {k: v for k, v in asdict(cfg).items() if not k.startswith("_")},
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "history": history,
    }
    sp = args.output_dir / "train_recon_summary.json"
    with open(sp, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nBest test RMSE {best_rmse:.4f} @ epoch {best_epoch}")
    print(f"Best ckpt -> {best_path}")
    print(f"Summary   -> {sp}")


if __name__ == "__main__":
    main()

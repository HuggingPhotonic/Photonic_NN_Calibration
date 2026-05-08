"""Smoke test: DCT front-end + signed-dual-bank MRR classifier.

Rationale: the verbatim `mrr_bank_cross_clean_twin.MRRCrossbarClassifier`
runs a learned MLP encoder (Linear(784,32)+GELU+Linear(32,16)+Softplus)
which contributes ~25.6k electronic parameters — leaving only 1664
photonic θ for ~6% photonic share. The Clements/Reck Hybrid baselines
are ~58.5% photonic, so clean_twin-as-is is not apples-to-apples.

This variant replaces the learned MLP encoder with a FIXED 16-d DCT
low-freq block + magnitude + unit-power normalisation (the same encoder
HybridMRRBankClassifier / HybridClementsClassifier / HybridReckClassifier
use). The only trainable photonic state is the heater θ inside the
positive/negative MRR crossbars; the single Linear readout is omitted
entirely (fc2 emits 10-dim logits directly). Trainable split:
  photonic  = 2·(16·32) + 2·(32·10) = 1664  (ring heaters)
  electronic= 32 + 10                 = 42   (layer biases)
  → 97.5% photonic.

Goal: check whether ≥0.80 MNIST test accuracy is reachable without the
learned encoder. If yes, this is the "photonic-dominant clean_twin"
architecture to port into src/. If not, we need a different path
(Option A port-as-is or Option C lower-target).

Usage:
    python experiments/mrr_pilot/smoke_clean_twin_dct.py \
        [--epochs 60] [--hidden-dim 32] [--lr 1e-3]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

PAPER_REPO = Path("/Users/fans/code/Photonic neural network deployment reliability")
if str(PAPER_REPO) not in sys.path:
    sys.path.insert(0, str(PAPER_REPO))

from baseline_architectures.mrr_bank_cross_clean_twin import PhotonicLinearSigned  # noqa: E402
from baseline_architectures.mrr_bank_cross import (  # noqa: E402
    BackwardCorrectionConfig,
    MRRPhysicsConfig,
)

DATASET_ROOT = "/Users/fans/code/dataset"


def _make_dct2d_basis(image_size: int, k: int) -> torch.Tensor:
    """(k*k, image_size*image_size) orthonormal 2D DCT-II low-freq basis."""
    n = torch.arange(image_size, dtype=torch.float64)
    basis1d = torch.zeros(k, image_size, dtype=torch.float64)
    for f in range(k):
        alpha = (
            math.sqrt(1.0 / image_size) if f == 0 else math.sqrt(2.0 / image_size)
        )
        basis1d[f] = alpha * torch.cos(
            math.pi * (2.0 * n + 1.0) * f / (2.0 * image_size)
        )
    basis2d = torch.zeros(k * k, image_size * image_size, dtype=torch.float64)
    for u in range(k):
        for v in range(k):
            basis2d[u * k + v] = torch.outer(basis1d[u], basis1d[v]).flatten()
    return basis2d.to(torch.float32)


class DCTMRRCrossbarClassifier(nn.Module):
    """Fixed DCT encoder + dual-bank signed MRR mixing (no MLP encoder).

    forward:
        x:[B,1,28,28] → flatten → DCT-16 → |·|² → +floor → unit-power·16
          → ReLU(fc1(·))  [signed MRR 16→32]
          → fc2(·)        [signed MRR 32→10]  ⇒ logits
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 32,
        dct_k_side: int = 4,
        image_size: int = 28,
        power_floor: float = 0.01,
        signed_weight_init_scale: float = 0.15,
        physics: MRRPhysicsConfig | None = None,
        backward_corr: BackwardCorrectionConfig | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.dct_k_side = int(dct_k_side)
        self.n_features = self.dct_k_side * self.dct_k_side
        self.image_size = int(image_size)
        self.power_floor = float(power_floor)
        self.register_buffer(
            "dct_basis",
            _make_dct2d_basis(self.image_size, self.dct_k_side),
        )
        self.register_buffer(
            "power_floor_vec",
            torch.full((self.n_features,), self.power_floor, dtype=torch.float32),
            persistent=False,
        )
        self.fc1 = PhotonicLinearSigned(
            self.n_features, self.hidden_dim, bias=True,
            physics=physics, backward_corr=backward_corr, device=device,
            signed_weight_init_scale=float(signed_weight_init_scale),
        )
        self.fc2 = PhotonicLinearSigned(
            self.hidden_dim, 10, bias=True,
            physics=physics, backward_corr=backward_corr, device=device,
            signed_weight_init_scale=float(signed_weight_init_scale),
        )

    def _image_to_features(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(1)
        coeffs = x_flat @ self.dct_basis.T
        intensity = coeffs.pow(2)
        intensity = intensity + self.power_floor_vec.unsqueeze(0).to(intensity.device)
        norm = intensity.sum(dim=1, keepdim=True).clamp_min(1e-12)
        intensity = intensity / norm * float(self.n_features)
        return intensity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._image_to_features(x)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def make_loaders(train_n: int, test_n: int, batch_size: int, seed: int):
    tfm = transforms.Compose([transforms.ToTensor()])
    full_train = datasets.MNIST(DATASET_ROOT, train=True, download=False, transform=tfm)
    full_test = datasets.MNIST(DATASET_ROOT, train=False, download=False, transform=tfm)
    g = torch.Generator().manual_seed(seed)
    tr_idx = torch.randperm(len(full_train), generator=g)[:train_n].tolist()
    te_idx = torch.randperm(len(full_test), generator=g)[:test_n].tolist()
    tr = Subset(full_train, tr_idx)
    te = Subset(full_test, te_idx)
    tr_loader = DataLoader(
        tr, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    te_loader = DataLoader(te, batch_size=256, shuffle=False)
    return tr_loader, te_loader


def eval_accuracy(model: nn.Module, loader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            correct += (logits.argmax(dim=-1) == yb).sum().item()
            total += xb.size(0)
    return correct / max(total, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden-dim", type=int, default=32)
    ap.add_argument("--dct-k-side", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--train-n", type=int, default=10000)
    ap.add_argument("--test-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=31337)
    ap.add_argument("--target-accuracy", type=float, default=0.80)
    ap.add_argument("--init-scale", type=float, default=0.15)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    physics = MRRPhysicsConfig()
    backward_corr = BackwardCorrectionConfig()
    model = DCTMRRCrossbarClassifier(
        hidden_dim=args.hidden_dim,
        dct_k_side=args.dct_k_side,
        power_floor=0.01,
        signed_weight_init_scale=args.init_scale,
        physics=physics,
        backward_corr=backward_corr,
        device=device,
    ).to(device)

    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    photonic = 0
    for layer in [model.fc1, model.fc2]:
        photonic += layer.crossbar_pos.theta.numel()
        photonic += layer.crossbar_neg.theta.numel()
    electronic = total - photonic
    print(f"architecture: DCTMRRCrossbarClassifier  hidden={args.hidden_dim}  dct_k={args.dct_k_side**2}")
    print(f"params: total={total}  photonic={photonic}  electronic={electronic}  "
          f"photonic_pct={photonic/total*100:.1f}%")

    tr_loader, te_loader = make_loaders(
        args.train_n, args.test_n, args.batch_size, args.seed
    )
    print(f"train_n={args.train_n}  test_n={args.test_n}")

    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ce = nn.CrossEntropyLoss()

    acc_pre = eval_accuracy(model, te_loader, device)
    print(f"pre-train test acc: {acc_pre:.4f}  (random ≈ 0.10)")

    start = time.time()
    best_acc = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        n = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = ce(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            loss_sum += loss.item() * xb.size(0)
            n += xb.size(0)
        tr_loss = loss_sum / max(n, 1)
        te_acc = eval_accuracy(model, te_loader, device)
        best_acc = max(best_acc, te_acc)
        elapsed = time.time() - start
        print(
            f"  epoch {ep:3d}/{args.epochs}  train_loss={tr_loss:.4f}  "
            f"test_acc={te_acc:.4f}  best={best_acc:.4f}  elapsed={elapsed:.0f}s"
        )
        if te_acc >= args.target_accuracy:
            print(f"  *** hit target_accuracy={args.target_accuracy:.2f} at epoch {ep} ***")

    final_acc = eval_accuracy(model, te_loader, device)
    print(f"\nfinal test acc: {final_acc:.4f}   best: {best_acc:.4f}   "
          f"target: {args.target_accuracy:.2f}")
    gate_pass = best_acc >= args.target_accuracy
    print(f"gate {'PASS' if gate_pass else 'FAIL'}: "
          f"best_acc={best_acc:.4f} {'≥' if gate_pass else '<'} "
          f"target_accuracy={args.target_accuracy:.2f}")


if __name__ == "__main__":
    main()

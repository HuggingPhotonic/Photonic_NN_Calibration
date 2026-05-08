"""Smoke test: DCT-64 + small Linear encoder + signed-dual-bank MRR classifier.

Option E: "photonic-dominant clean_twin". Compared to v1/v2 pure-DCT:

    v1/v2  DCT-16 → signed-MRR                 97.5% photonic, capped ≤0.62
    E      DCT-64 → Lin(64,16)+Softplus        60.6% photonic, targets ≥0.80
              → signed-MRR (16→32) → (32→10)

The small learned linear head gives signed-MRR layers an informative
basis, while keeping electronic count low enough to match Clements/Reck
Hybrid's ~58.5% photonic split.

Params:
    DCT-64                                : 0 trainable
    Linear(64, 16) + bias                 : 64*16 + 16 = 1040 electronic
    fc1 signed-MRR (16 → 32)              : 2*(16*32) = 1024 photonic
                                          + 32 bias electronic
    fc2 signed-MRR (32 → 10)              : 2*(32*10) = 640  photonic
                                          + 10 bias electronic
    TOTAL                                 : 2746   (1664 photonic, 1082 electronic)
    photonic fraction                     : 60.6%

Usage:
    python experiments/mrr_pilot/smoke_clean_twin_hybrid.py [--epochs 100]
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


class HybridPhotonicDominantMRRClassifier(nn.Module):
    """DCT-k² preprocessor + small learned encoder + signed-dual MRR mixing."""

    def __init__(
        self,
        *,
        hidden_dim: int = 32,
        mrr_in_dim: int = 16,
        dct_k_side: int = 8,
        image_size: int = 28,
        power_floor: float = 0.01,
        signed_weight_init_scale: float = 0.15,
        physics: MRRPhysicsConfig | None = None,
        backward_corr: BackwardCorrectionConfig | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.mrr_in_dim = int(mrr_in_dim)
        self.dct_k_side = int(dct_k_side)
        self.dct_dim = self.dct_k_side * self.dct_k_side
        self.image_size = int(image_size)
        self.power_floor = float(power_floor)

        self.register_buffer(
            "dct_basis",
            _make_dct2d_basis(self.image_size, self.dct_k_side),
        )
        self.encoder_linear = nn.Linear(self.dct_dim, self.mrr_in_dim)
        self.register_buffer(
            "power_floor_vec",
            torch.full((self.mrr_in_dim,), self.power_floor, dtype=torch.float32),
            persistent=False,
        )
        self.fc1 = PhotonicLinearSigned(
            self.mrr_in_dim, self.hidden_dim, bias=True,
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
        encoded = F.softplus(self.encoder_linear(coeffs))
        encoded = encoded + self.power_floor_vec.unsqueeze(0).to(encoded.device)
        norm = encoded.sum(dim=1, keepdim=True).clamp_min(1e-12)
        encoded = encoded / norm * float(self.mrr_in_dim)
        return encoded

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
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--hidden-dim", type=int, default=32)
    ap.add_argument("--mrr-in-dim", type=int, default=16)
    ap.add_argument("--dct-k-side", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--train-n", type=int, default=10000)
    ap.add_argument("--test-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=31337)
    ap.add_argument("--target-accuracy", type=float, default=0.80)
    ap.add_argument("--init-scale", type=float, default=0.3)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    physics = MRRPhysicsConfig()
    backward_corr = BackwardCorrectionConfig()
    model = HybridPhotonicDominantMRRClassifier(
        hidden_dim=args.hidden_dim,
        mrr_in_dim=args.mrr_in_dim,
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
    print(
        f"architecture: HybridPhotonicDominantMRRClassifier  "
        f"hidden={args.hidden_dim}  mrr_in={args.mrr_in_dim}  dct={args.dct_k_side**2}"
    )
    print(
        f"params: total={total}  photonic={photonic}  electronic={electronic}  "
        f"photonic_pct={photonic/total*100:.1f}%"
    )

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

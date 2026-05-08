"""Smoke test: HybridSignedMRRClassifier (our in-repo forward).

Confirms that swapping the paper-repo PhotonicLinearSigned for our own
`mrr_bank_forward_signed` still reaches ≥0.80 on MNIST under the same
hyperparameters as `smoke_clean_twin_hybrid.py`. This is the port-
consistency gate: if this FAILS, calibration is meaningless because the
forward model disagrees with the pretrained weights.
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.calibrator import MRRPhysicsConfig, build_mrr_bank_topology
from src.tasks import HybridSignedMRRClassifier

DATASET_ROOT = "/Users/fans/code/dataset"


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


def eval_accuracy(model, loader, device):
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


def main():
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
    ap.add_argument("--init-std", type=float, default=0.3)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    physics = MRRPhysicsConfig()
    g_a = torch.Generator().manual_seed(args.seed)
    g_b = torch.Generator().manual_seed(args.seed + 1)
    topo_a = build_mrr_bank_topology(
        rows=args.hidden_dim, cols=args.mrr_in_dim, physics=physics, generator=g_a,
    )
    topo_b = build_mrr_bank_topology(
        rows=10, cols=args.hidden_dim, physics=physics, generator=g_b,
    )
    model = HybridSignedMRRClassifier(
        topo_a, topo_b,
        n_classes=10, mrr_in_dim=args.mrr_in_dim, dct_k_side=args.dct_k_side,
        power_floor=0.01, init_std=args.init_std,
    ).to(device)

    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    photonic = model.ideal_params.numel()
    electronic = total - photonic
    print(f"architecture: HybridSignedMRRClassifier (our forward)")
    print(f"params: total={total}  photonic={photonic}  electronic={electronic}  "
          f"photonic_pct={photonic/total*100:.1f}%")
    print(f"fc1 state dim (to calibrate): {model.n_params_fc1}  "
          f"fc2 state dim (frozen): {model.n_params_fc2}")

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

    final_acc = eval_accuracy(model, te_loader, device)
    print(f"\nfinal test acc: {final_acc:.4f}   best: {best_acc:.4f}   "
          f"target: {args.target_accuracy:.2f}")
    gate_pass = best_acc >= args.target_accuracy
    print(f"gate {'PASS' if gate_pass else 'FAIL'}: "
          f"best_acc={best_acc:.4f} {'≥' if gate_pass else '<'} "
          f"target_accuracy={args.target_accuracy:.2f}")


if __name__ == "__main__":
    main()

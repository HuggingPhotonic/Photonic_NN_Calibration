#!/usr/bin/env python3
"""§2.3 — measured G_T eigen-rank for MRR + PIN classifiers.

Replaces the externally-estimated rank values in
`section23_rank_vs_fabweak.py` with directly-measured ones, using the
same metric (G_T = E[∇L ∇Lᵀ] eigen-rank @ 90% energy) as for Clem/Reck.
This eliminates the "mixed metrics" caveat in the headline mechanism plot.

Outputs JSON with measured ranks + summary stats; updates the rank-vs-FAB-Weak
plot to use these consistent measurements.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import sys; sys.path.insert(0, str(Path.cwd()))


def gradient_covariance(model, val_data, z_ref: torch.Tensor, n_samples: int = 128):
    """Standard G_T = E_x[∇L(x;z_ref) ∇L(x;z_ref)^⊤] for any classifier
    that supports `model(x, params=z)` returning logits."""
    xs = val_data.x[:n_samples]
    ys = val_data.y[:n_samples]
    n_params = int(z_ref.numel())
    G = torch.zeros(n_params, n_params, dtype=torch.float64)
    for j in range(xs.size(0)):
        z = z_ref.detach().clone().to(torch.float32).requires_grad_(True)
        logits = model(xs[j : j + 1], params=z)
        loss = F.cross_entropy(logits, ys[j : j + 1])
        (g,) = torch.autograd.grad(loss, z)
        g64 = g.detach().to(torch.float64).view(-1, 1)
        G += g64 @ g64.T
    return G / max(int(xs.size(0)), 1)


def rank_at_energy(eigvals: np.ndarray, frac: float = 0.90) -> int:
    """Number of eigenvalues whose cumulative sum reaches `frac` of total."""
    eigvals = np.sort(eigvals.clip(min=0))[::-1]
    if eigvals.sum() <= 0:
        return 1
    cum = np.cumsum(eigvals) / eigvals.sum()
    return int(np.searchsorted(cum, frac)) + 1


# --------------------------------------------------------------------------
# MRR signed-hybrid Fashion classifier
# --------------------------------------------------------------------------

def measure_mrr_fashion():
    print("\n=== MRR signed-hybrid Fashion classifier ===")
    import experiments.mrr_pilot.run as run_mrr
    from src.tasks.mnist_classification import (
        HybridSignedMRRClassifier, load_mnist_test_val_split,
    )
    from src.calibrator.mrr_bank import build_mrr_bank_topology

    ckpt_path = "outputs/mrr_pilot_signed_hybrid_fashion/classifier.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    physics = run_mrr._physics_from_dict(ckpt["physics"])
    gen_a = torch.Generator().manual_seed(int(ckpt["pretrain_seed"]))
    gen_b = torch.Generator().manual_seed(int(ckpt["pretrain_seed"]) + 1)
    topology_a = build_mrr_bank_topology(
        rows=int(ckpt["rows_a"]), cols=int(ckpt["cols_a"]),
        physics=physics, generator=gen_a,
    )
    topology_b = build_mrr_bank_topology(
        rows=int(ckpt["rows_b"]), cols=int(ckpt["cols_b"]),
        physics=physics, generator=gen_b,
    )
    model = HybridSignedMRRClassifier(
        topology_a, topology_b,
        n_classes=int(ckpt["n_classes"]),
        mrr_in_dim=int(ckpt["mrr_in_dim"]),
        dct_k_side=int(ckpt["dct_k_side"]),
        power_floor=float(ckpt.get("power_floor", 0.01)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    z_ref = model.ideal_params.detach().clone()

    test_data, val_data = load_mnist_test_val_split(
        "/Users/fans/code/dataset",
        test_n=200, val_n=128,
        seed=int(ckpt.get("pretrain_seed", 31337)),
        dataset_kind="fashion_mnist",
    )

    print(f"  n_params = {z_ref.numel()}, computing G_T on n=128 val samples...")
    G = gradient_covariance(model, val_data, z_ref, n_samples=128)
    eigvals = torch.linalg.eigvalsh(G).clamp_min(0).cpu().numpy()
    rank90 = rank_at_energy(eigvals, 0.90)
    rank95 = rank_at_energy(eigvals, 0.95)
    print(f"  rank @ 90% = {rank90} / {z_ref.numel()} = {rank90/z_ref.numel():.4f}")
    print(f"  rank @ 95% = {rank95} / {z_ref.numel()} = {rank95/z_ref.numel():.4f}")
    return {
        "arch": "MRR-signed-hybrid",
        "dataset": "fashion_mnist",
        "n_params": int(z_ref.numel()),
        "rank_90": int(rank90),
        "rank_95": int(rank95),
        "frac_90": float(rank90 / z_ref.numel()),
        "frac_95": float(rank95 / z_ref.numel()),
        "eigvals_top16": [float(v) for v in sorted(eigvals)[::-1][:16]],
    }


# --------------------------------------------------------------------------
# PIN 4-class hybrid Fashion classifier
# --------------------------------------------------------------------------

def measure_pin_fashion():
    print("\n=== PIN 4-class hybrid Fashion classifier ===")
    import os
    from pathlib import Path as _Path
    from torchvision import transforms
    from experiments.pin_pilot.smoke_10w_cal import (
        FourClassMNIST, DATASET_KEEP_MAPS, COEFF_PATH, _materialise,
        pin_flat_forward, pin_pack_params,
    )
    from src.calibrator.pin_hybrid import PaperDevicePINChipConfig, PaperPINMNIST4

    ckpt_path = _Path("data/pin/ckpt_fashion_mnist4/fashion_mnist4_paper_best.pt")
    data_root = _Path("/Users/fans/code/dataset/FashionMNIST/raw")
    if not ckpt_path.exists() or not data_root.exists() or not COEFF_PATH.exists():
        raise FileNotFoundError(f"missing one of: ckpt={ckpt_path.exists()}, data={data_root.exists()}, coeff={COEFF_PATH.exists()}")

    cfg = PaperDevicePINChipConfig(coeff_path=str(COEFF_PATH))
    model = PaperPINMNIST4(num_layer=2, nl_bool=True, cfg=cfg, real_dtype=torch.float64)
    model.load_paper_checkpoint(ckpt_path, strict=True)
    model.eval().double()

    z_ref, spec = pin_pack_params(model)
    z_ref = z_ref.detach().clone()
    n_total = spec.n_total

    transform = transforms.Compose(
        [transforms.CenterCrop(24), transforms.Resize([4, 4]),
         transforms.ToTensor(), transforms.Normalize([0], [0.1])]
    )
    keep_map = DATASET_KEEP_MAPS["fashion_mnist"]
    test_set = FourClassMNIST(data_root, train=False, transform=transform, keep_map=keep_map)
    x_all, y_all = _materialise(test_set)
    n_use = min(128, x_all.shape[0])
    x = x_all[:n_use].double()
    y = y_all[:n_use]

    print(f"  n_params = {n_total}, computing G_T on n={n_use} val samples...")
    G = torch.zeros(n_total, n_total, dtype=torch.float64)
    for j in range(x.size(0)):
        z = z_ref.detach().clone().requires_grad_(True)
        logits = pin_flat_forward(model, z, x[j : j + 1], spec)
        loss = F.cross_entropy(logits, y[j : j + 1])
        (g,) = torch.autograd.grad(loss, z)
        g64 = g.detach().to(torch.float64).view(-1, 1)
        G += g64 @ g64.T
    G = G / max(int(x.size(0)), 1)
    eigvals = torch.linalg.eigvalsh(G).clamp_min(0).cpu().numpy()
    rank90 = rank_at_energy(eigvals, 0.90)
    rank95 = rank_at_energy(eigvals, 0.95)
    print(f"  rank @ 90% = {rank90} / {n_total} = {rank90/n_total:.4f}")
    print(f"  rank @ 95% = {rank95} / {n_total} = {rank95/n_total:.4f}")
    return {
        "arch": "PIN-hybrid-4class",
        "dataset": "fashion_mnist",
        "n_params": int(n_total),
        "rank_90": int(rank90),
        "rank_95": int(rank95),
        "frac_90": float(rank90 / n_total),
        "frac_95": float(rank95 / n_total),
        "eigvals_top16": [float(v) for v in sorted(eigvals)[::-1][:16]],
    }


def main():
    summary = {}
    try:
        summary["mrr_fashion"] = measure_mrr_fashion()
    except Exception as e:
        print(f"MRR measurement FAILED: {e}")
        summary["mrr_fashion"] = {"error": str(e)}
    try:
        summary["pin_fashion"] = measure_pin_fashion()
    except Exception as e:
        print(f"PIN measurement FAILED: {e}")
        summary["pin_fashion"] = {"error": str(e)}

    out = Path("docs/section23_mrr_pin_measured_rank.json")
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out}")
    print("\nSummary:")
    for k, v in summary.items():
        if "error" in v:
            print(f"  {k}: ERROR {v['error']}")
        else:
            print(f"  {k}: rank@90={v['rank_90']}/{v['n_params']} ({v['frac_90']:.4f}), rank@95={v['rank_95']}/{v['n_params']} ({v['frac_95']:.4f})")


if __name__ == "__main__":
    main()

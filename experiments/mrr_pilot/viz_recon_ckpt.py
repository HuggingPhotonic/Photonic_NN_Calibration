"""Visualise reconstructions from the v2 signed-hybrid MRR Reconstructor ckpt.

Loads outputs/mrr_pilot_signed_hybrid_recon/reconstructor.pt, runs the model
on a handful of Fashion-MNIST val samples (oracle θ, no drift, no cal), and
saves a 2-row figure: [ground truth] / [reconstruction] with per-sample
RMSE/PSNR/SSIM annotated.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml

from src.calibrator import MRRPhysicsConfig, build_mrr_bank_topology
from src.tasks.mnist_classification import load_mnist_subset
from src.tasks.mnist_reconstruction import (
    HybridSignedMRRReconstructor,
    psnr,
    rmse,
    ssim,
)


CKPT = Path("outputs/mrr_pilot_signed_hybrid_recon/reconstructor.pt")
CFG = Path("experiments/mrr_pilot/config_mrr_signed_hybrid_n16_recon_pretrain.yaml")
OUT = Path("outputs/mrr_pilot_signed_hybrid_recon/viz_recon_v2.png")
N_SHOW = 8


def main() -> None:
    cfg = yaml.safe_load(CFG.read_text())
    mrr_cfg = cfg["mrr"]
    physics = MRRPhysicsConfig(**mrr_cfg.get("physics", {}))
    seed = int(cfg.get("rng", {}).get("pretrain_prime", 31337))
    gen_a = torch.Generator().manual_seed(seed)
    topology_a = build_mrr_bank_topology(
        rows=int(mrr_cfg["rows_a"]),
        cols=int(mrr_cfg["cols_a"]),
        physics=physics,
        generator=gen_a,
    )

    task_cfg = cfg["task"]
    model = HybridSignedMRRReconstructor(
        topology_a,
        image_size=int(task_cfg.get("image_size", 28)),
        mrr_in_dim=int(task_cfg.get("mrr_in_dim", mrr_cfg["cols_a"])),
        dct_k_side=int(task_cfg.get("dct_k_side", 8)),
        power_floor=float(task_cfg.get("power_floor", 0.01)),
        init_theta_mean=float(task_cfg.get("init_theta_mean", 0.0)),
        init_std=float(task_cfg.get("init_std", 0.3)),
    )
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])
    model.eval()

    val = load_mnist_subset(
        task_cfg["dataset_root"],
        train=False,
        n_samples=int(task_cfg["test_n"]),
        seed=seed,
        dataset_kind=str(task_cfg.get("dataset", "fashion_mnist")),
    )

    x_batch = val.x[:N_SHOW]  # (N, 1, 28, 28)
    ys = [int(val.y[i].item()) for i in range(N_SHOW)]

    with torch.no_grad():
        x_hat = model(x_batch).clamp(0.0, 1.0)

    rmses = [rmse(x_hat[i:i+1], x_batch[i:i+1]).item() for i in range(N_SHOW)]
    psnrs = [psnr(x_hat[i:i+1], x_batch[i:i+1]).item() for i in range(N_SHOW)]
    ssims = [ssim(x_hat[i:i+1], x_batch[i:i+1]).item() for i in range(N_SHOW)]

    classes = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]

    fig, axes = plt.subplots(2, N_SHOW, figsize=(N_SHOW * 1.6, 3.5))
    for i in range(N_SHOW):
        axes[0, i].imshow(x_batch[i, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(classes[ys[i]], fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].imshow(x_hat[i, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title(
            f"r={rmses[i]:.3f}\n{psnrs[i]:.1f}dB  s={ssims[i]:.2f}",
            fontsize=8,
        )
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("ground truth", fontsize=10)
    axes[1, 0].set_ylabel("MRR recon", fontsize=10)

    mean_rmse = sum(rmses) / len(rmses)
    mean_psnr = sum(psnrs) / len(psnrs)
    mean_ssim = sum(ssims) / len(ssims)
    fig.suptitle(
        f"Signed-hybrid MRR reconstructor v2 (oracle θ, no drift) — "
        f"Fashion-MNIST val: mean RMSE={mean_rmse:.4f}, "
        f"PSNR={mean_psnr:.2f} dB, SSIM={mean_ssim:.3f}",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140)
    print(f"wrote {OUT}")
    print(f"mean RMSE={mean_rmse:.4f}  PSNR={mean_psnr:.2f} dB  SSIM={mean_ssim:.3f}")


if __name__ == "__main__":
    main()

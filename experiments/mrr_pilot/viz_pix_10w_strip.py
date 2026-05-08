"""3-row [frozen | cal | oracle] reconstruction strip at terminal window.

Requires z-dump from run.py: set DUMP_Z_DIR=... before running run_recon
to save (z_frozen_full, z_cal_full, z_ref_full) per window as .pt.

Outputs `outputs/mrr_recon_smoke_pix_10w/viz_recon_strip_w<W>.png`:
  row 0: ground truth (for reader orientation)
  row 1: frozen (closed-loop, no cal) — shows drift damage
  row 2: cal (pixel-composite IEKF)   — shows calibration recovery
  row 3: oracle (z_ref)               — architecture ceiling
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.calibrator import MRRPhysicsConfig, build_mrr_bank_topology
from src.tasks.mnist_classification import load_mnist_subset
from src.tasks.mnist_reconstruction import (
    HybridSignedMRRReconstructor,
    psnr,
    rmse,
)


RESULT_DIR = Path("outputs/mrr_recon_pixproj_local_strip")
Z_DIR = RESULT_DIR / "z_dump"
CKPT = Path("outputs/mrr_pilot_signed_hybrid_recon/reconstructor.pt")
PRETRAIN_CFG = Path(
    "experiments/mrr_pilot/config_mrr_signed_hybrid_n16_recon_pretrain.yaml"
)
N_SHOW = 8
TARGET_W = 9  # terminal window
TARGET_SEED = 0  # M1 seed 0 was best on Nandi (rec_last 75.7%)


def _build_model() -> tuple[HybridSignedMRRReconstructor, int]:
    cfg = yaml.safe_load(PRETRAIN_CFG.read_text())
    mrr_cfg = cfg["mrr"]
    task_cfg = cfg["task"]
    physics = MRRPhysicsConfig(**mrr_cfg.get("physics", {}))
    seed = int(cfg.get("rng", {}).get("pretrain_prime", 31337))
    gen_a = torch.Generator().manual_seed(seed)
    topology_a = build_mrr_bank_topology(
        rows=int(mrr_cfg["rows_a"]),
        cols=int(mrr_cfg["cols_a"]),
        physics=physics,
        generator=gen_a,
    )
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
    return model, seed


def _load_dataset(seed: int):
    cfg = yaml.safe_load(PRETRAIN_CFG.read_text())
    task_cfg = cfg["task"]
    return load_mnist_subset(
        task_cfg["dataset_root"],
        train=False,
        n_samples=int(task_cfg["test_n"]),
        seed=seed,
        dataset_kind=str(task_cfg.get("dataset", "fashion_mnist")),
    )


@torch.no_grad()
def _reconstruct(
    model: HybridSignedMRRReconstructor, x: torch.Tensor, params: torch.Tensor
) -> torch.Tensor:
    return model(x, params=params).clamp(0.0, 1.0)


def main() -> None:
    # Find a dump pt for target seed/window
    pattern = f"seed{TARGET_SEED:03d}_*_w{TARGET_W:02d}.pt"
    files = sorted(Z_DIR.glob(pattern))
    if not files:
        raise SystemExit(
            f"No z-dump found for {pattern} in {Z_DIR}. "
            "Re-run with DUMP_Z_DIR set."
        )
    dump_path = files[0]
    print(f"Loading {dump_path.name}")
    data = torch.load(dump_path, map_location="cpu", weights_only=False)
    z_frozen = data["z_frozen_full"]
    z_cal = data["z_cal_full"]
    z_ref = data["z_ref_full"]
    floor = data.get("floor_fired", False)

    model, seed = _build_model()
    ds = _load_dataset(seed)
    x = ds.x[:N_SHOW]
    ys = [int(ds.y[i].item()) for i in range(N_SHOW)]

    classes = [
        "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
        "Sandal", "Shirt", "Sneaker", "Bag", "Boot",
    ]

    # Run 3 variants
    x_frozen = _reconstruct(model, x, z_frozen)
    x_cal = _reconstruct(model, x, z_cal)
    x_oracle = _reconstruct(model, x, z_ref)

    def mean_metrics(pred, tgt):
        r = float(rmse(pred, tgt).item())
        p = float(psnr(pred, tgt).item())
        return r, p

    r_fr, p_fr = mean_metrics(x_frozen, x)
    r_cal, p_cal = mean_metrics(x_cal, x)
    r_or, p_or = mean_metrics(x_oracle, x)

    fig, axes = plt.subplots(4, N_SHOW, figsize=(N_SHOW * 1.5, 6.0))
    row_labels = [
        ("ground truth", None),
        (f"frozen (no cal)\nRMSE={r_fr:.3f} · PSNR={p_fr:.1f}dB", x_frozen),
        (f"cal (pixel IEKF)\nRMSE={r_cal:.3f} · PSNR={p_cal:.1f}dB", x_cal),
        (f"oracle (ceiling)\nRMSE={r_or:.3f} · PSNR={p_or:.1f}dB", x_oracle),
    ]

    for row, (label, imgs) in enumerate(row_labels):
        for col in range(N_SHOW):
            ax = axes[row, col]
            if imgs is None:
                ax.imshow(x[col, 0].numpy(), cmap="gray", vmin=0, vmax=1)
                if row == 0:
                    ax.set_title(classes[ys[col]], fontsize=8)
            else:
                ax.imshow(imgs[col, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label, fontsize=9, rotation=0,
                              ha="right", va="center")

    fig.suptitle(
        f"§2.3 MRR recon at w={TARGET_W} (terminal, seed={TARGET_SEED}) — "
        f"{'floor fired' if floor else 'cal committed'} · "
        f"pixel-composite IEKF + SVD null-space proj (e=0.99)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.06, 0, 1, 0.95))
    out = RESULT_DIR / f"viz_recon_strip_seed{TARGET_SEED}_w{TARGET_W}.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")
    print(f"  frozen: RMSE={r_fr:.4f}  PSNR={p_fr:.2f}dB")
    print(f"  cal   : RMSE={r_cal:.4f}  PSNR={p_cal:.2f}dB")
    print(f"  oracle: RMSE={r_or:.4f}  PSNR={p_or:.2f}dB")


if __name__ == "__main__":
    main()

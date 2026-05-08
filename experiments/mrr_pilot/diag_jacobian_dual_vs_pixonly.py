"""Diagnose: why is the dual-head ckpt 8× more drift-tolerant than pixel-only?

Hypotheses to discriminate:
  H_J  — θ lands in a flatter Lorentzian region; |∂pixel/∂θ| is smaller in absolute norm
  H_D  — decoder linear head is smoother; |∂pixel/∂h1| matters
  H_R  — feature redundancy: latent h1 lives on a more compressible manifold

Measurements at oracle θ on a 64-image val batch (Fashion-MNIST):
  J_pixel = ∂pixel(x; θ)/∂θ                     (B·H·W, n_θ)
  J_h1    = ∂h1(x; θ)/∂θ                        (B·rows, n_θ)
  W_dec   = self.head.weight                    (H·W, rows)  — frozen, but matters

Reports:
  ‖J_pixel‖_F, ‖J_h1‖_F                         absolute sensitivity
  ‖W_dec‖_F                                      decoder norm (informs how h1 → pixel scales)
  per-θ row norms ‖J_pixel[:, j]‖₂              distribution over j
  predicted ΔRMSE under random unit-norm Δθ:
      ΔRMSE ≈ ‖J_pixel · Δθ‖_F / √(B·H·W)
                                                 — directly comparable to observed raw drift damage
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from src.calibrator import MRRPhysicsConfig, build_mrr_bank_topology
from src.tasks.mnist_classification import load_mnist_subset
from src.tasks.mnist_reconstruction import HybridSignedMRRReconstructor


PRETRAIN_CFG = Path(
    "experiments/mrr_pilot/config_mrr_signed_hybrid_n16_recon_pretrain.yaml"
)
PIXEL_ONLY_CKPT = Path("outputs/mrr_pilot_signed_hybrid_recon/reconstructor.pt")
DUAL_CKPT = Path("outputs/mrr_pilot_signed_hybrid_recon_dual/reconstructor.pt")
N_BATCH = 64


def _load_ckpt_model(ckpt_path: Path) -> tuple[HybridSignedMRRReconstructor, torch.Tensor]:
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
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    aux_n_classes = int(state.get("aux_n_classes", 0))
    model = HybridSignedMRRReconstructor(
        topology_a,
        image_size=int(task_cfg.get("image_size", 28)),
        mrr_in_dim=int(task_cfg.get("mrr_in_dim", mrr_cfg["cols_a"])),
        dct_k_side=int(task_cfg.get("dct_k_side", 8)),
        power_floor=float(task_cfg.get("power_floor", 0.01)),
        init_theta_mean=float(task_cfg.get("init_theta_mean", 0.0)),
        init_std=float(task_cfg.get("init_std", 0.3)),
        aux_n_classes=aux_n_classes,
    )
    model.load_state_dict(state["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, model.ideal_params.detach().clone()


def _val_batch():
    cfg = yaml.safe_load(PRETRAIN_CFG.read_text())
    task_cfg = cfg["task"]
    seed = int(cfg.get("rng", {}).get("pretrain_prime", 31337))
    val = load_mnist_subset(
        task_cfg["dataset_root"],
        train=False,
        n_samples=int(task_cfg["test_n"]),
        seed=seed,
        dataset_kind=str(task_cfg.get("dataset", "fashion_mnist")),
    )
    return val.x[:N_BATCH].detach(), val.y[:N_BATCH].detach()


def _compute_jacobians(model, theta_oracle, x_batch):
    """Return J_pixel (B·H·W, n_θ) and J_h1 (B·rows, n_θ) at theta_oracle."""
    n_theta = theta_oracle.numel()
    H = W = int(model.out_size)

    def f_pixel(z):
        return model(x_batch, params=z).reshape(-1)

    def f_h1(z):
        return model._optical_h1(x_batch, params=z).reshape(-1)

    z_req = theta_oracle.detach().clone().requires_grad_(True)
    J_pixel = torch.autograd.functional.jacobian(f_pixel, z_req, create_graph=False)
    J_h1 = torch.autograd.functional.jacobian(f_h1, z_req, create_graph=False)
    return J_pixel.detach(), J_h1.detach()


def _summary(label: str, J_pixel, J_h1, W_dec, n_pixels, n_latent):
    fro_J_pixel = float(J_pixel.pow(2).sum().sqrt().item())
    fro_J_h1 = float(J_h1.pow(2).sum().sqrt().item())
    fro_W_dec = float(W_dec.pow(2).sum().sqrt().item())

    # SVD spectra (top-10 singular values for sense of rank)
    sv_J_pixel = torch.linalg.svdvals(J_pixel)
    sv_J_h1 = torch.linalg.svdvals(J_h1)

    rank90_J_pixel = int(
        (sv_J_pixel.pow(2).cumsum(0) / sv_J_pixel.pow(2).sum() < 0.9).sum().item()
    ) + 1
    rank90_J_h1 = int(
        (sv_J_h1.pow(2).cumsum(0) / sv_J_h1.pow(2).sum() < 0.9).sum().item()
    ) + 1

    # Predicted ΔRMSE under random unit-norm Δθ:
    # E[‖J Δθ‖²] / (B·H·W) = ‖J‖_F² / n_θ → ΔRMSE ≈ ‖J‖_F / √(n_θ · B·H·W)
    n_theta = J_pixel.shape[1]
    pred_drmse = fro_J_pixel / np.sqrt(n_theta * n_pixels)

    print(f"=== {label} ===")
    print(f"  ‖J_pixel‖_F = {fro_J_pixel:8.3f}    rank@90% = {rank90_J_pixel}/{n_theta}")
    print(f"  ‖J_h1‖_F    = {fro_J_h1:8.3f}    rank@90% = {rank90_J_h1}/{n_theta}")
    print(f"  ‖W_dec‖_F   = {fro_W_dec:8.3f}")
    print(f"  top-3 σ(J_pixel) = {sv_J_pixel[:3].tolist()}")
    print(f"  top-3 σ(J_h1)    = {sv_J_h1[:3].tolist()}")
    print(f"  predicted ΔRMSE per unit ‖Δθ‖ = {pred_drmse:.4f}")
    return {
        "fro_J_pixel": fro_J_pixel,
        "fro_J_h1": fro_J_h1,
        "fro_W_dec": fro_W_dec,
        "rank90_J_pixel": rank90_J_pixel,
        "rank90_J_h1": rank90_J_h1,
        "pred_drmse_per_unit_dtheta": float(pred_drmse),
        "sv_J_pixel": sv_J_pixel.tolist(),
        "sv_J_h1": sv_J_h1.tolist(),
    }


def main() -> None:
    x_batch, y_batch = _val_batch()
    print(f"Diagnostic on {N_BATCH}-image Fashion-MNIST val batch.\n")

    rows = []
    for label, ckpt_path in [
        ("pixel-only ckpt", PIXEL_ONLY_CKPT),
        ("dual-head ckpt", DUAL_CKPT),
    ]:
        model, theta_oracle = _load_ckpt_model(ckpt_path)
        n_pixels = N_BATCH * model.out_size * model.out_size
        n_latent = N_BATCH * model.topology_a.rows
        J_pixel, J_h1 = _compute_jacobians(model, theta_oracle, x_batch)
        W_dec = model.head.weight.detach()
        s = _summary(label, J_pixel, J_h1, W_dec, n_pixels, n_latent)
        s["ckpt"] = label
        rows.append(s)

    print("\n=== Comparison (dual / pixel-only) ===")
    p = rows[0]
    d = rows[1]
    print(f"  ‖J_pixel‖_F            ratio = {d['fro_J_pixel'] / p['fro_J_pixel']:.3f}")
    print(f"  ‖J_h1‖_F               ratio = {d['fro_J_h1']    / p['fro_J_h1']:.3f}")
    print(f"  ‖W_dec‖_F              ratio = {d['fro_W_dec']   / p['fro_W_dec']:.3f}")
    print(f"  rank@90%(J_pixel)      pixel-only={p['rank90_J_pixel']}  dual={d['rank90_J_pixel']}")
    print(f"  rank@90%(J_h1)         pixel-only={p['rank90_J_h1']}  dual={d['rank90_J_h1']}")
    print(f"  pred ΔRMSE / unit Δθ   ratio = {d['pred_drmse_per_unit_dtheta'] / p['pred_drmse_per_unit_dtheta']:.3f}")
    obs_ratio = (0.215 - 0.173) / (0.483 - 0.137)
    print(f"\n  Observed raw-drift damage ratio (dual / pixel-only) at w=9: {obs_ratio:.3f}")
    print(f"  → if pred ratio ≈ obs ratio, hypothesis H_J (Jacobian flatter at dual θ) explains it")
    print(f"  → if pred ratio ≫ obs ratio, then decoder smoothness or other regularization helps too")

    # Save raw spectra
    out = Path("outputs/mrr_pilot_signed_hybrid_recon_dual/jacobian_diag.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    json.dump(rows, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

"""Reconstruction (autoencoder) variant of `PaperPINMNIST4` — §2.3 generality test.

Why this exists
---------------
The §2.3 PriorMode-axis ablation has so far been run as **classification**
across Clements / Reck (MRR) / PIN / PCNN. To rule out the concern that
the calibration story is loss-specific (cross-entropy on logits), Clements
and Reck already have a regression analogue (`HybridClementsReconstructor`,
`HybridReckReconstructor` in `mnist_reconstruction.py`) where the
classification head is replaced by a pixel-decoder and the metric becomes
RMSE/PSNR/SSIM. This module brings PIN to parity.

Architecture choice — PIN-native 4×4 → 4×4 autoencoder
------------------------------------------------------
PaperPINMNIST4 ingests `[B, 4, T=4]` complex (after `data_process` splits a
4×4 image into 4 quadrants of 2×2 = 4 pixels each). Its classification
readout is

    output [B, 4, T] complex
      → |·|²                                          # [B, 4, T] real
      → mean over T                                   # [B, 4] real logits

For reconstruction we **skip the time-mean**:

    output [B, 4, T] complex
      → |·|²                                          # [B, 4, T] real
      → flatten last two dims                         # [B, 4·T = 16] real intensity
      → Linear(16, image_size²)                       # trainable decoder
      → reshape → (B, 1, image_size, image_size)

The intensity bottleneck is **16-dim** — exactly matching the 16-mode
intensity channel that Clements/Reck Reconstructors decode from. So the
parity with §2.3 is at the methodology level (MSE loss + pixel target +
RMSE/PSNR/SSIM metric on a 16-dim photonic feature), not at the input
resolution level (PIN's data path is locked to 4×4 by the kernel-tensor
architecture).

Calibration latent is unchanged
-------------------------------
`spec.n_total = MZI/MZM phases + MRR detunes` — exactly the same packing
as the classification calibrator. The decoder `head.*` is **not** part of
the latent: `pin_flat_forward(model, z, x, spec)` overrides only
`layers.{i}.*` via `functional_call`, leaving `head.*` at its trained
values. Drift / VI / shrinkage / probe-bank machinery transfer verbatim
from `smoke_10w_cal.py`.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..calibrator._pin_primitives import complex_abs2
from ..calibrator.pin_hybrid import (
    PaperDevicePINChipConfig,
    PaperPINMNIST4,
    PINLatentSpec,
    pin_flat_forward,
)
from .mnist_reconstruction import reconstruction_metrics


# ---------------------------------------------------------------------------
# Reconstructor model
# ---------------------------------------------------------------------------


class PaperPINMNIST4Reconstructor(PaperPINMNIST4):
    """Autoencoder-head variant of `PaperPINMNIST4`.

    Inherits the paper-faithful core (MZI mesh + MRR-NL + output-MZM) and
    keeps every kernel parameter — calibrator overrides them via
    `pin_flat_forward(model, z, x)` exactly as in the classification path.
    The only difference is the readout: instead of `|y|².mean(-1) → [B, 4]`
    logits, we flatten `|y|² → [B, 4·T = 16]` real intensity and apply a
    trainable `Linear(16, image_size²)` decoder.

    Args
    ----
    image_size : int
        Side length of the reconstruction target. Default 4 (matches the
        4×4 input). Setting >4 would force the decoder to upsample from
        16-dim intensity to a larger image — possible but not the §2.3
        comparison this module is designed for.
    bottleneck_dim : int
        Number of intensity features fed to the decoder. Must equal
        `groups · T` of the input. Default 16 (= 4·4 for 4×4 inputs).
    head_init_std : float
        Std of N(0, σ²) decoder-weight init. Default 0.02 mirrors the
        Clements/Reck Reconstructor.
    head_bias_init : float
        Constant bias init = mean pixel value of normalised images.
        Default 0.3 (≈ Fashion-MNIST 4×4 mean) so cold-start training is
        dominated by bias and the photonic stage learns the residual.

    Calibration interface
    ---------------------
    `pin_flat_forward(model, z, x, spec)` works unchanged because:
      * `isinstance(model, ChipLevelPINMNIST4)` is False → prefix
        `'layers.'` matches the inherited `layers.{i}.kernel*` keys.
      * `functional_call(model, overrides, args=(x,))` invokes the
        subclass's overridden `forward`, returning the reconstruction.
      * `head.*` is not in the override dict so the trained decoder
        weights are used at calibration time.
    """

    def __init__(
        self,
        *,
        num_layer: int = 2,
        nl_bool: bool = True,
        cfg: PaperDevicePINChipConfig | None = None,
        real_dtype: torch.dtype = torch.float64,
        image_size: int = 4,
        bottleneck_dim: int = 16,
        head_init_std: float = 0.02,
        head_bias_init: float = 0.3,
    ) -> None:
        super().__init__(
            num_layer=num_layer,
            nl_bool=nl_bool,
            cfg=cfg,
            real_dtype=real_dtype,
        )
        self.image_size = int(image_size)
        self.out_size = int(image_size)
        self.bottleneck_dim = int(bottleneck_dim)
        head = nn.Linear(self.bottleneck_dim, self.image_size * self.image_size)
        nn.init.normal_(head.weight, mean=0.0, std=float(head_init_std))
        nn.init.constant_(head.bias, float(head_bias_init))
        # Match parent's real_dtype so functional_call params are uniform.
        self.head = head.to(real_dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        mrr_detune_per_layer: Sequence[torch.Tensor | float] | None = None,
    ) -> torch.Tensor:
        """Input `[B, 4, T]` complex → output `[B, 1, image_size, image_size]` real.

        Mirrors `PaperPINMNIST4.forward` up to the readout. The only
        difference is `complex_abs2(y).flatten(start_dim=1)` instead of
        `complex_abs2(y).mean(dim=-1)` — preserving 4·T = 16 intensity
        features for the decoder.
        """
        if mrr_detune_per_layer is None:
            y = self.layers(x)
        else:
            if len(mrr_detune_per_layer) != self.num_layer:
                raise ValueError(
                    f"mrr_detune_per_layer has length {len(mrr_detune_per_layer)}, "
                    f"expected num_layer={self.num_layer}"
                )
            y = x
            for layer, d in zip(self.layers, mrr_detune_per_layer):
                y = layer(y, mrr_detune=d)
        # [B, G, T] complex → [B, G·T] real. For G=4, T=4 this is 16-dim,
        # matching Clements/Reck's n_modes intensity channel.
        intensity = complex_abs2(y).flatten(start_dim=1)
        if intensity.shape[-1] != self.bottleneck_dim:
            raise ValueError(
                f"PaperPINMNIST4Reconstructor expected bottleneck_dim "
                f"{self.bottleneck_dim} but intensity has shape {tuple(intensity.shape)} "
                f"(check that the input has groups·T == bottleneck_dim)."
            )
        flat = self.head(intensity)  # [B, image_size²]
        return flat.view(-1, 1, self.out_size, self.out_size)


# ---------------------------------------------------------------------------
# Calibration helpers — thin wrappers around `pin_flat_forward` for clarity.
# ---------------------------------------------------------------------------


def pin_recon_flat_forward(
    model: PaperPINMNIST4Reconstructor,
    z: torch.Tensor,
    x: torch.Tensor,
    spec: PINLatentSpec | None = None,
) -> torch.Tensor:
    """Differentiable forward for the Reconstructor at flat latent `z`.

    Identical contract to :func:`pin_flat_forward` but returns the
    reconstruction tensor `[B, 1, H, W]` instead of logits. Provided as a
    named alias so smoke runners can express intent at the call site
    (mirrors `pcnn_flat_forward` / `clements_flat_forward` naming).
    """
    return pin_flat_forward(model, z, x, spec)


# ---------------------------------------------------------------------------
# Evaluation — RMSE / PSNR / SSIM at a flat latent.
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_pin_reconstruction(
    model: PaperPINMNIST4Reconstructor,
    x_input: torch.Tensor,
    x_target: torch.Tensor,
    z: torch.Tensor | None = None,
    spec: PINLatentSpec | None = None,
    *,
    batch_size: int = 256,
) -> dict[str, float]:
    """Batch-averaged RMSE / PSNR / SSIM at flat latent ``z``.

    Args
    ----
    model        : the Reconstructor.
    x_input      : `[N, 4, T]` complex tensor (post `data_process`).
    x_target     : `[N, 1, H, W]` real tensor in [0, 1] (the ground-truth
                   image — typically the un-normalised 4×4 grayscale).
    z            : flat latent. If None, uses model's nn.Parameters as-is
                   (i.e. the "ideal" / trained state).
    spec         : `PINLatentSpec` for `pin_flat_forward`. Required when
                   `z is not None`.

    Notes
    -----
    `reconstruction_metrics` (from `mnist_reconstruction`) computes
    pixel-space metrics with `L=1.0`. Pass `x_target` already normalised
    to `[0, 1]` (no `transforms.Normalize([0],[0.1])`); otherwise PSNR
    will be off by `20·log10(L_actual)`.
    """
    model.eval()
    n_total = int(x_input.shape[0])
    if int(x_target.shape[0]) != n_total:
        raise ValueError(
            f"x_input batch {n_total} != x_target batch {int(x_target.shape[0])}"
        )
    sums = {"rmse": 0.0, "psnr": 0.0, "ssim": 0.0}
    total = 0
    for i in range(0, n_total, batch_size):
        xi = x_input[i : i + batch_size]
        xt = x_target[i : i + batch_size]
        if z is None:
            x_hat = model(xi)
        else:
            x_hat = pin_recon_flat_forward(model, z, xi, spec)
        # x_hat is float64 (PIN core dtype); cast to target dtype for metric.
        m = reconstruction_metrics(x_hat.to(xt.dtype), xt)
        n = xi.size(0)
        total += n
        for k, v in m.items():
            sums[k] += v * n
    return {k: v / max(total, 1) for k, v in sums.items()}


# ---------------------------------------------------------------------------
# Task basis — MSE-pixel gradient covariance.
# ---------------------------------------------------------------------------


def compute_pin_recon_task_basis(
    *,
    model: PaperPINMNIST4Reconstructor,
    spec: PINLatentSpec,
    z_lin: torch.Tensor,
    val_x: torch.Tensor,
    val_target: torch.Tensor,
    n_samples: int,
    tau: float,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    """PIN reconstruction analogue of `compute_pin_task_basis`.

    Replaces the per-sample CE-loss gradient (classification) with the
    per-sample MSE-pixel gradient (reconstruction):

        G_T = (1/N) · Σ_i ∇_z ‖f(x_i; z) − target_i‖² · ∇_z⊤
        P_T = top-k eigenvectors by cumulative energy ≥ τ

    The shrinkage step (`basis_aware_shrinkage_correction`) consumes
    `P_T` exactly the same way as in the classification smoke — the
    metric change is fully encapsulated here.
    """
    n = min(int(n_samples), int(val_x.shape[0]))
    xs = val_x[:n]
    ts = val_target[:n]
    n_params = int(z_lin.numel())
    dtype64 = torch.float64
    G = torch.zeros(n_params, n_params, dtype=dtype64)
    for j in range(n):
        z = z_lin.detach().clone().to(dtype64).requires_grad_(True)
        x_hat = pin_recon_flat_forward(model, z, xs[j : j + 1], spec)
        loss = F.mse_loss(x_hat.to(ts.dtype), ts[j : j + 1])
        (g,) = torch.autograd.grad(loss, z)
        g64 = g.detach().to(dtype64).view(-1, 1)
        G += g64 @ g64.T
    G = G / max(n, 1)
    eigvals, eigvecs = torch.linalg.eigh(G)
    order = torch.argsort(eigvals, descending=True)
    eigvals_desc = eigvals[order].clamp_min(0.0)
    eigvecs_desc = eigvecs[:, order]
    total = float(eigvals_desc.sum().item())
    if total <= 0.0:
        k = 1
    else:
        cum = torch.cumsum(eigvals_desc, dim=0) / total
        k = int((cum < float(tau)).sum().item()) + 1
    k = max(k, 1)
    P_T = eigvecs_desc[:, :k].contiguous().to(z_lin.dtype)
    info = {
        "k_task": int(k),
        "eig_top": [float(v) for v in eigvals_desc[: min(k, 8)].tolist()],
        "total_energy": float(total),
    }
    return P_T, info


__all__ = [
    "PaperPINMNIST4Reconstructor",
    "compute_pin_recon_task_basis",
    "evaluate_pin_reconstruction",
    "pin_recon_flat_forward",
]

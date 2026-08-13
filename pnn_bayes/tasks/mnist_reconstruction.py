"""Reconstruction-task (autoencoder) variant of the Hybrid photonic pipeline.

Rationale — §2.3 generality test on regression:
    The classification pipeline showed that a FAB-prior calibrator holds
    accuracy near oracle under drift while a NO_PRIOR calibrator collapses.
    To rule out the concern that the physics-informed prior only helps when
    the loss is class-entropy, this module reproduces the same experiment
    with the same photonic core but a **pixel-reconstruction** head and
    MSE loss. Metrics are RMSE / PSNR / SSIM.

Architecture reuses the classifier verbatim below the head:

        x (B,1,28,28)
          → DCT-4×4 low-freq block                 # fixed, 0 params
          → unit-norm signed amp × fixed phase_mask
          → unitary(mesh, params)                  # 240 photonic
          → intensity |·|²                         # photonic nonlinearity
          → Linear(16, 784)                        # trainable decoder
          → reshape → (B,1,28,28)

The encoder+mesh is bit-identical to :class:`HybridClementsClassifier`, so
any prior/drift/probe machinery that consumes ``model.optical_forward`` or
``model.ideal_params`` transfers without modification.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mnist_classification import (
    HybridClementsClassifier,
    HybridReckClassifier,
    _make_dct2d_basis,  # noqa: F401 — imported for callers that re-export
    _MRRPseudoMesh,
)
from .classification.pcnn_mnist import HybridPCNNClassifier
from ..calibrator.clements import ClementsMesh
from ..calibrator.pcnn import PCNNConvTopology
from ..calibrator.reck import ReckMesh
from ..calibrator.mrr_bank import (
    MRRBankTopology,
    mrr_bank_forward_signed,
)


# -----------------------------------------------------------------------
# Reconstructor models
# -----------------------------------------------------------------------


class HybridClementsReconstructor(HybridClementsClassifier):
    """Autoencoder-head variant. Parent handles DCT + mesh + optical_forward.

    ``n_classes`` slot from the parent is repurposed as ``image_size²`` so
    that ``self.head = nn.Linear(n_modes, image_size²)``. The ``forward``
    override reshapes the head output to (B, 1, H, W).

    For registry-style dispatch (``cls(mesh, n_classes=784)``), the
    ``n_classes`` kwarg is accepted and must be a perfect square equal to
    ``image_size²``; passing both with disagreement raises. This lets
    ``run_recon.py`` dispatch Reconstructor variants with the exact same
    ``classifier_cls(mesh, n_classes=…)`` call as the classifier path.
    """

    def __init__(
        self,
        mesh: ClementsMesh,
        *,
        image_size: int = 28,
        n_classes: int | None = None,
        init_theta_mean: float = 0.0,
        init_phi_mean: float = 0.0,
        init_std: float = 0.02,
    ) -> None:
        if n_classes is not None:
            inferred = int(round(math.sqrt(int(n_classes))))
            if inferred * inferred != int(n_classes):
                raise ValueError(
                    f"Reconstructor n_classes={n_classes} must be a perfect "
                    f"square (treated as image_size²)."
                )
            if inferred != image_size:
                # n_classes wins — registry passes it, treat as authoritative.
                image_size = inferred
        super().__init__(
            mesh,
            n_classes=image_size * image_size,
            init_theta_mean=init_theta_mean,
            init_phi_mean=init_phi_mean,
            init_std=init_std,
            image_size=image_size,
        )
        self.out_size = image_size
        # Bias of the decoder head defaults to the mean pixel value of
        # normalized [0,1] images (~0.3 for Fashion-MNIST). Init head
        # weights small so early training is dominated by bias → no
        # cold-start instability.
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.head.bias, 0.3)

    def forward(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:  # returns (B, 1, H, W)
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        if params is None:
            params = self.ideal_params
        intensity = self.optical_forward(x, params)  # (B, n_modes)
        flat = self.head(intensity)  # (B, H*W)
        return flat.view(-1, 1, self.out_size, self.out_size)


class HybridReckReconstructor(HybridReckClassifier):
    """Reck analogue of :class:`HybridClementsReconstructor`."""

    def __init__(
        self,
        mesh: ReckMesh,
        *,
        image_size: int = 28,
        n_classes: int | None = None,
        init_theta_mean: float = 0.0,
        init_phi_mean: float = 0.0,
        init_std: float = 0.02,
    ) -> None:
        if n_classes is not None:
            inferred = int(round(math.sqrt(int(n_classes))))
            if inferred * inferred != int(n_classes):
                raise ValueError(
                    f"Reconstructor n_classes={n_classes} must be a perfect "
                    f"square (treated as image_size²)."
                )
            if inferred != image_size:
                image_size = inferred
        super().__init__(
            mesh,
            n_classes=image_size * image_size,
            init_theta_mean=init_theta_mean,
            init_phi_mean=init_phi_mean,
            init_std=init_std,
            image_size=image_size,
        )
        self.out_size = image_size
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.head.bias, 0.3)

    def forward(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        if params is None:
            params = self.ideal_params
        intensity = self.optical_forward(x, params)
        flat = self.head(intensity)
        return flat.view(-1, 1, self.out_size, self.out_size)


class HybridPCNNReconstructor(HybridPCNNClassifier):
    """Reconstruction analogue of :class:`HybridPCNNClassifier`.

    The photonic core is bit-identical to the classifier: PCNN-conv → tanh →
    AdaptiveAvgPool2d(1) → flatten → ``head``. The only change is that the
    parent's ``head = nn.Linear(Cout, n_classes)`` is repurposed as
    ``head = nn.Linear(Cout, image_size²)`` and the ``forward`` reshape to
    ``(B, 1, H, W)``.

    The §2.3 calibration loop only consumes ``model.optical_forward`` and
    ``model.ideal_params`` — both are inherited unchanged — so any prior /
    drift / probe machinery transfers verbatim from the classifier.

    For registry-style dispatch (``cls(topology, n_classes=784)``), the
    ``n_classes`` kwarg is treated as ``image_size²``; non-perfect-square
    values raise.
    """

    def __init__(
        self,
        topology: PCNNConvTopology,
        *,
        image_size: int = 28,
        n_classes: int | None = None,
        init_detune_range: float = math.pi,
        seed: int | None = None,
    ) -> None:
        if n_classes is not None:
            inferred = int(round(math.sqrt(int(n_classes))))
            if inferred * inferred != int(n_classes):
                raise ValueError(
                    f"Reconstructor n_classes={n_classes} must be a perfect "
                    f"square (treated as image_size²)."
                )
            if inferred != image_size:
                # n_classes wins — registry passes it, treat as authoritative.
                image_size = inferred
        super().__init__(
            topology,
            n_classes=image_size * image_size,
            init_detune_range=init_detune_range,
            seed=seed,
            image_size=image_size,
        )
        self.out_size = image_size
        # Bias of the decoder head defaults to the mean pixel value of
        # normalized [0,1] images (~0.3 for MNIST/Fashion-MNIST). Init head
        # weights small so early training is dominated by bias → no
        # cold-start instability. Mirrors Clements/Reck Reconstructor init.
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.head.bias, 0.3)

    def forward(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:  # returns (B, 1, H, W)
        x = self._prepare_input(x)
        if params is None:
            params = self.ideal_params
        features = self.optical_forward(x, params)  # (B, Cout)
        flat = self.head(features)  # (B, H*W)
        return flat.view(-1, 1, self.out_size, self.out_size)


class HybridSignedMRRReconstructor(nn.Module):
    """Reconstruction analogue of :class:`HybridSignedMRRClassifier` (fc1 only).

    Drops the second photonic stage (fc2) and replaces the classifier head
    with a Linear(rows_a, image_size²) decoder, so the calibration target
    is the EXACT same 2·n_a-dim signed dual-bank vector as in the §2.3
    classification ablation. The §2.3 deployment runner therefore consumes
    this Reconstructor with the same SignedMRRBankCalibrator, prior stack,
    and IEKF / VI / probe machinery — only the metric (and the loss during
    pretraining) changes from cross-entropy on logits to MSE on pixels.

    Flow:
        x ∈ R^{28×28}
          → DCT-II keep k×k low-freq block             # fixed basis (0 params)
          → Linear(k², mrr_in_dim) + softplus           # small encoder (learned)
          → +power_floor → unit-power·mrr_in_dim        # positive-power norm
          → mrr_bank_forward_signed(topology_a,
                                    θ_a_pos, θ_a_neg, ·)
            + bias_a                                    # fc1 (calibrated)
          → ReLU
          → Linear(rows_a, image_size²)                 # decoder head
          → reshape → (B, 1, H, W)

    `n_classes` is repurposed as ``image_size²`` to match the registry-
    style construction used by :class:`HybridClementsReconstructor`.
    """

    def __init__(
        self,
        topology_a: MRRBankTopology,
        *,
        image_size: int = 28,
        n_classes: int | None = None,
        mrr_in_dim: int = 16,
        dct_k_side: int = 8,
        power_floor: float = 0.01,
        init_theta_mean: float = 0.0,
        init_std: float = 0.02,
        aux_n_classes: int = 0,
    ) -> None:
        super().__init__()
        if n_classes is not None:
            inferred = int(round(math.sqrt(int(n_classes))))
            if inferred * inferred != int(n_classes):
                raise ValueError(
                    f"HybridSignedMRRReconstructor n_classes={n_classes} must "
                    "be a perfect square (treated as image_size²)."
                )
            if inferred != image_size:
                image_size = inferred
        if topology_a.cols != mrr_in_dim:
            raise ValueError(
                f"topology_a.cols ({topology_a.cols}) must equal "
                f"mrr_in_dim ({mrr_in_dim})"
            )
        self.topology_a = topology_a
        self.mrr_in_dim = int(mrr_in_dim)
        self.dct_k_side = int(dct_k_side)
        self.dct_dim = self.dct_k_side * self.dct_k_side
        self.image_size = int(image_size)
        self.out_size = int(image_size)
        self.power_floor = float(power_floor)
        self.aux_n_classes = int(aux_n_classes)

        self.register_buffer(
            "dct_basis", _make_dct2d_basis(image_size, self.dct_k_side)
        )  # (dct_dim, image_size²)
        self.register_buffer(
            "power_floor_vec",
            torch.full((self.mrr_in_dim,), self.power_floor, dtype=torch.float32),
            persistent=False,
        )
        self.encoder_linear = nn.Linear(self.dct_dim, self.mrr_in_dim)
        self.bias_a = nn.Parameter(torch.zeros(topology_a.rows))
        self.head = nn.Linear(topology_a.rows, image_size * image_size)
        # Bias init to mean pixel value (~0.3 for normalised Fashion-MNIST) so
        # cold-start training is dominated by bias and the photonic stage
        # learns the residual; mirrors the Clements/Reck Reconstructor init.
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.head.bias, 0.3)

        # Optional auxiliary classifier head — branches off the SAME 32-D
        # post-MRR latent (h1 = ReLU(y_a + bias_a)), so calibration can stack
        # an argmax-cushioned cross-entropy residual on top of pixel residuals
        # without changing the photonic forward. The head only exists when
        # aux_n_classes > 0; otherwise it stays None and the model is identical
        # to the pixel-only reconstructor.
        if self.aux_n_classes > 0:
            self.classifier_head = nn.Linear(topology_a.rows, self.aux_n_classes)
            nn.init.normal_(self.classifier_head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.classifier_head.bias)
        else:
            self.classifier_head = None

        n_a = int(topology_a.n_params)
        self._n_a = n_a
        init = init_std * torch.randn(2 * n_a) + float(init_theta_mean)
        self.ideal_params = nn.Parameter(init)
        self.mesh = _MRRPseudoMesh(n_params=2 * n_a)

    @property
    def n_params_fc1(self) -> int:
        return 2 * self._n_a

    def split_params(
        self, params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_a = self._n_a
        if params.shape[-1] != 2 * n_a:
            raise ValueError(
                f"expected {2*n_a} params for signed-recon, got {params.shape[-1]}"
            )
        return params[..., :n_a], params[..., n_a:]

    def _encode(self, x_flat: torch.Tensor) -> torch.Tensor:
        coeffs = x_flat @ self.dct_basis.T
        encoded = F.softplus(self.encoder_linear(coeffs))
        encoded = encoded + self.power_floor_vec.unsqueeze(0).to(encoded.device)
        norm = encoded.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        encoded = encoded / norm * float(self.mrr_in_dim)
        return encoded

    def _optical_h1(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the post-MRR latent h1 = ReLU(y_a + bias_a), shape (B, rows).

        Shared by `forward()` (pixel decoder) and `forward_logits()` (aux
        classifier). Keeps the photonic stage identical between the two
        readouts so the calibration target is the same θ vector for both.
        """
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        if params is None:
            params = self.ideal_params
        theta_a_pos, theta_a_neg = self.split_params(params)
        encoded = self._encode(x)
        y_a = mrr_bank_forward_signed(
            self.topology_a, theta_a_pos, theta_a_neg, encoded
        )
        return F.relu(y_a + self.bias_a)

    def forward(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h1 = self._optical_h1(x, params=params)
        flat = self.head(h1)
        return flat.view(-1, 1, self.out_size, self.out_size)

    def forward_logits(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Auxiliary classification head; requires aux_n_classes > 0 at __init__.

        Returns logits of shape (B, aux_n_classes). Used both for joint
        pretrain (MSE + λ·CE) and for the deployment composite_label channel
        (the IEKF stacks softmax(logits) − one_hot residual onto pixel
        residual to provide an argmax-cushioned signal under deployment drift).
        """
        if self.classifier_head is None:
            raise RuntimeError(
                "forward_logits called on a Reconstructor without an "
                "auxiliary classifier (aux_n_classes=0)."
            )
        h1 = self._optical_h1(x, params=params)
        return self.classifier_head(h1)


# -----------------------------------------------------------------------
# Metrics — RMSE / PSNR / SSIM
# -----------------------------------------------------------------------


def rmse(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Batch-mean RMSE in pixel units, assumes both in the same [0, 1] scale."""
    return torch.sqrt(F.mse_loss(x_hat, x))


def psnr(x_hat: torch.Tensor, x: torch.Tensor, *, L: float = 1.0) -> torch.Tensor:
    """20·log10(L / RMSE) in dB; L is the pixel-range (1.0 for normalized)."""
    r = rmse(x_hat, x).clamp_min(1e-12)
    return 20.0 * torch.log10(torch.tensor(L, dtype=r.dtype, device=r.device) / r)


def _gaussian_window(window_size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size // 2)
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    w2 = torch.outer(g, g)  # (W, W)
    return w2.unsqueeze(0).unsqueeze(0)  # (1, 1, W, W)


def ssim(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    *,
    L: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Mean SSIM over a batch of (B,1,H,W) images. Wang-2004 with 11×11
    Gaussian window. Returns scalar tensor.
    """
    if x_hat.dim() == 3:
        x_hat = x_hat.unsqueeze(1)
    if x.dim() == 3:
        x = x.unsqueeze(1)
    if x.dim() != 4 or x_hat.shape != x.shape:
        raise ValueError(
            f"ssim expects 4-D tensors of matching shape; got {x_hat.shape} vs {x.shape}"
        )
    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2
    win = _gaussian_window(window_size, sigma, x.device, x.dtype)
    pad = window_size // 2

    mu_x = F.conv2d(x, win, padding=pad)
    mu_y = F.conv2d(x_hat, win, padding=pad)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, win, padding=pad) - mu_x2
    sigma_y2 = F.conv2d(x_hat * x_hat, win, padding=pad) - mu_y2
    sigma_xy = F.conv2d(x * x_hat, win, padding=pad) - mu_xy

    num = (2.0 * mu_xy + C1) * (2.0 * sigma_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    return (num / den).mean()


def reconstruction_metrics(
    x_hat: torch.Tensor, x: torch.Tensor, *, L: float = 1.0
) -> dict[str, float]:
    """Convenience: compute RMSE / PSNR / SSIM and return scalars."""
    with torch.no_grad():
        r = rmse(x_hat, x).item()
        p = psnr(x_hat, x, L=L).item()
        s = ssim(x_hat, x, L=L).item()
    return {"rmse": r, "psnr": p, "ssim": s}


# -----------------------------------------------------------------------
# Evaluation + training loops
# -----------------------------------------------------------------------


@torch.no_grad()
def evaluate_reconstruction(
    model: nn.Module,
    data,
    params: torch.Tensor | None = None,
    *,
    batch_size: int = 256,
) -> dict[str, float]:
    """Compute batch-averaged RMSE / PSNR / SSIM on an MNISTSubset-style dataset.

    `data` must expose `.x` (B,1,H,W) and `.y` (B,) — same convention as
    `evaluate_accuracy` in mnist_classification (manual slicing, no
    DataLoader). `params` is forwarded as an override to
    `model(x, params=...)`.
    """
    model.eval()
    xs = data.x
    n_total = int(xs.shape[0])
    total = 0
    sums = {"rmse": 0.0, "psnr": 0.0, "ssim": 0.0}
    for i in range(0, n_total, batch_size):
        xb = xs[i : i + batch_size]
        x_hat = model(xb, params=params)
        # Normalise target shape to (B,1,H,W) for metric comparison.
        tgt = xb if xb.dim() == 4 else xb.view(xb.size(0), 1, model.out_size, model.out_size)
        m = reconstruction_metrics(x_hat, tgt)
        n = xb.size(0)
        total += n
        for k, v in m.items():
            sums[k] += v * n
    return {k: v / max(total, 1) for k, v in sums.items()}


def train_reconstructor(
    model: nn.Module,
    train_data,
    val_data,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    min_epochs: int = 100,
    convergence_window: int = 40,
    convergence_rel_threshold: float = 5.0e-3,
    convergence_patience: int = 2,
    log_every: int = 20,
    device: str = "cpu",
    progress_hook: Callable[[int, dict], None] | None = None,
    aux_classification_weight: float = 0.0,
) -> dict:
    """Train the reconstructor to convergence on MSE loss.

    Early-stopping mirrors `train_classifier`: compare average train loss
    over a trailing `convergence_window` with the prior window; if relative
    improvement < threshold for `convergence_patience` consecutive windows
    beyond `min_epochs`, stop.

    Returns metadata dict for embedding in the checkpoint.
    """
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xs_all = train_data.x.to(device)
    n_total = int(xs_all.shape[0])
    g = torch.Generator().manual_seed(0)

    # Joint training with aux classifier (only used when the model exposes
    # forward_logits and aux_classification_weight > 0). The auxiliary CE
    # loss is added with weight λ; the photonic stage learns a latent that
    # serves both tasks (pixel decode + class discrimination), which gives
    # calibration an argmax-cushioned residual at deploy time.
    aux_lambda = float(aux_classification_weight)
    aux_active = (
        aux_lambda > 0.0
        and getattr(model, "classifier_head", None) is not None
        and hasattr(train_data, "y")
        and getattr(model, "aux_n_classes", 0) > 0
    )
    if aux_active:
        ys_all = train_data.y.to(device)
    else:
        ys_all = None

    epoch_losses: list[float] = []
    epoch_aux_ces: list[float] = []
    val_rmse_log: list[tuple[int, float]] = []
    patience_ct = 0
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    last_val: dict[str, float] = {}
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_total, generator=g)
        total_mse = 0.0
        total_ce = 0.0
        n = 0
        for i in range(0, n_total, batch_size):
            idx = perm[i : i + batch_size]
            x = xs_all[idx]
            tgt = x if x.dim() == 4 else x.view(x.size(0), 1, model.out_size, model.out_size)
            opt.zero_grad()
            x_hat = model(x)
            mse_loss = F.mse_loss(x_hat, tgt)
            if aux_active:
                logits = model.forward_logits(x)
                y = ys_all[idx]
                ce_loss = F.cross_entropy(logits, y)
                loss = mse_loss + aux_lambda * ce_loss
                total_ce += float(ce_loss.item()) * x.size(0)
            else:
                loss = mse_loss
            loss.backward()
            opt.step()
            total_mse += float(mse_loss.item()) * x.size(0)
            n += x.size(0)
        epoch_losses.append(total_mse / max(n, 1))
        epoch_aux_ces.append(total_ce / max(n, 1) if aux_active else float("nan"))

        if (ep + 1) % log_every == 0 or ep == 0:
            last_val = evaluate_reconstruction(model, val_data)
            val_rmse_log.append((ep + 1, float(last_val["rmse"])))
            if last_val["rmse"] < best_val:
                best_val = float(last_val["rmse"])
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_epoch = ep + 1
            if progress_hook:
                progress_hook(
                    ep + 1,
                    {
                        "train_loss": epoch_losses[-1],
                        "val_rmse": last_val["rmse"],
                        "val_psnr": last_val["psnr"],
                        "val_ssim": last_val["ssim"],
                    },
                )

        # Convergence check on val_rmse log (window measured in val samples,
        # not raw epochs). Train-loss-only stopping was misleading because
        # train_mse continues to drift even after val_rmse plateaus.
        if (ep + 1) % convergence_window == 0 and (ep + 1) >= min_epochs and len(val_rmse_log) >= 2:
            w_val = max(1, convergence_window // log_every)
            if len(val_rmse_log) >= 2 * w_val:
                tail = [v for _, v in val_rmse_log[-w_val:]]
                prev = [v for _, v in val_rmse_log[-2 * w_val : -w_val]]
                prev_mean = sum(prev) / len(prev)
                tail_mean = sum(tail) / len(tail)
                rel_impr = (prev_mean - tail_mean) / max(abs(prev_mean), 1e-12)
                if rel_impr < convergence_rel_threshold:
                    patience_ct += 1
                    if patience_ct >= convergence_patience:
                        if progress_hook:
                            progress_hook(ep + 1, {"stopped_early": True, "rel_impr": rel_impr})
                        break
                else:
                    patience_ct = 0

    if best_state is not None:
        model.load_state_dict(best_state)

    final_val = evaluate_reconstruction(model, val_data)
    return {
        "epochs_trained": len(epoch_losses),
        "final_train_loss": epoch_losses[-1] if epoch_losses else float("nan"),
        "final_val_rmse": final_val["rmse"],
        "final_val_psnr": final_val["psnr"],
        "final_val_ssim": final_val["ssim"],
        "best_val_rmse": min(best_val, final_val["rmse"]),
        "best_val_epoch": best_epoch,
        "train_losses": epoch_losses,
        "val_rmse_log": val_rmse_log,
        "aux_classification_weight": float(aux_classification_weight),
        "aux_classification_active": bool(aux_active),
        "train_aux_ces": epoch_aux_ces if aux_active else [],
    }

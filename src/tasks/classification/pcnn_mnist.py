"""PCNN MNIST classifiers (Pure and Hybrid variants) built on the
Huang-2023 photonic conv primitive.

Pure variant
------------
``PurePCNNClassifier`` wraps the conv-layer primitive in
``src/calibrator/pcnn.py`` (add-drop MRR kernel bank, signed weight
F = T_drop − T_through via balanced photodetection). Architecture follows
Huang 2023 §3 at the conv layer (K=3, pad=1, stride=1, Cin=1, Cout=64 →
9·64 = 576 per-ring detune parameters) but replaces the digital FC head
with a fixed AvgPool(2) + binary-grouping readout so the classifier is
**100% photonic-trainable** (0 electronic parameters). Converges to
~65–70% MNIST at 20K·50ep — enough to exhibit §2.3 calibration effects
but well below Huang's 97.6% baseline.

Hybrid variant
--------------
``HybridPCNNClassifier`` restores Huang's learnable Linear head but picks
(kernel_size, pool) so the photonic share stays majority. With K=3 + the
full Huang FC (Linear(12544, 10) = 125 k electronic) the photonic share
collapses to 0.5% — unusable for §2.3. We therefore choose K=7 + GAP +
Linear(Cout, n_classes) by default:
  * K=7 grows photonic per bank from N=9 to N=49 (Cout·49 = 3136).
  * GAP(1) shrinks the Linear head to Linear(Cout, n_classes) = 650.
  * Split: 3136 photonic + 650 electronic = 3786 total, 82.8% photonic.
  * Empirically reaches ~85% MNIST at 20K·40ep — materially above the
    Pure variant while keeping the §2.3 photonic-majority contract.
K=5 (71% photonic, 69% MNIST) is available as a more-faithful-to-Huang
alternative. K=3 is refused by default because it cannot be made
photonic-dominant with a learnable Linear head at n_classes=10.

Flow:
    x ∈ R^{B×1×28×28}  (raw MNIST, [0, 1])
      → clamp ≥ 0 + im2col + signed matmul              # 576 photonic θ
      → tanh                                             # digital nonlinearity
      → AvgPool2d(kernel=2)                              # (B, Cout, 14, 14)
      → flatten                                          # (B, Cout · 14 · 14)
      → fixed grouping (Cout·196 → n_classes)            # 0 electronic params
      → logit_gain · features @ grouping                 # fixed scalar
      → log-softmax                                      # CE loss target

Readout-layer rationale:
  * GAP(1) followed by binary grouping over 64 channels converges only to
    ~14% (no useful readout capacity) — each class gets 6–7 raw-channel
    averages, and post-GAP features collapse to a narrow mean-negative
    distribution that the fixed grouping cannot disentangle.
  * AvgPool(2) + binary grouping over 64·196 = 12544 features preserves
    spatial structure and lets the binary head fuse (kernel, position)
    information — empirically converges to ~65–70% on a 20K-sample MNIST
    subset after 50 epochs. This is markedly below Huang's 97.6% baseline
    (which relies on a trainable Linear(12544, 10) head with 125k
    electronic parameters) but is consistent with the §2.3 "Pure means
    0 electronic" contract.
  * Activation is tanh, not LeakyReLU(0.1). The signed weight F has a
    bimodal distribution with mean ≈ −0.77 (through-dominated at most
    detunes, drop-resonance at a minority). LeakyReLU preserves this
    negative bias into the pooled feature, which then dominates every
    class logit uniformly (CE gradient stalls). tanh symmetrically
    squashes [−1, +1] and breaks the bias-to-bias alignment.

Matches the §2.3 Pure contract established by ``PureClementsClassifier``,
``PureReckClassifier``, ``PureMRRBankClassifier``: ``forward(x, params=None)``
accepts an external mesh state so cal/uncal/oracle evaluation can swap in
drifted / calibrated detune vectors without leaking trained parameters
into a drifted evaluation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...calibrator.pcnn import (
    PCNNConvTopology,
    pcnn_conv_forward,
)


@dataclass(frozen=True)
class _PCNNPseudoMesh:
    """Mesh-like shim so ``train_classifier`` can read ``model.mesh.n_mzi``
    / ``n_params`` on a PCNN classifier without branching.

    PCNN conv latent is a flat detune vector of length Cout·Cin·K·K (one
    heater per MRR, 576 at the Huang-baseline K=3 / Cin=1 / Cout=64). No
    MZI / φ split like Clements/Reck — we expose ``n_mzi == n_params`` so
    the generic trainer treats the whole vector as one θ-block and the
    φ-block regularisers fall through with zero effect, mirroring the
    convention used by ``_MRRPseudoMesh`` in
    ``src/tasks/mnist_classification.py``.
    """

    n_params: int

    @property
    def n_mzi(self) -> int:
        return self.n_params


def _make_grouping(n_features: int, n_classes: int) -> torch.Tensor:
    """Fixed n_features → n_classes grouping (disjoint contiguous blocks).

    Each class receives a disjoint chunk of feature indices via
    ``c = (i * n_classes) // n_features``. Matches ``_make_grouping``
    in ``mnist_classification.py`` so cross-architecture ablations share
    the readout geometry. Returns a (n_features, n_classes) binary
    matrix; logits = features @ G.
    """
    G = torch.zeros(n_features, n_classes, dtype=torch.float32)
    for i in range(n_features):
        c = (i * n_classes) // n_features
        G[i, c] = 1.0
    return G


class PurePCNNClassifier(nn.Module):
    """Photonic-dominated PCNN MNIST classifier — 0 electronic trainable params.

    Calibration contract: ``ideal_params ∈ R^{topology.n_params}`` is the
    ONLY trainable parameter (576 detunes at default Huang geometry). The
    readout grouping matrix is a fixed buffer and ``logit_gain`` is a
    scalar constant. ``forward(x, params=None)`` accepts an external
    detune vector so a drifted / VI-posterior-sample state can be scored
    without leaking the trained ``ideal_params`` into the evaluation path.
    """

    def __init__(
        self,
        topology: PCNNConvTopology,
        *,
        n_classes: int = 10,
        init_detune_range: float = math.pi,
        pool_stride: int = 2,
        logit_gain: float = 1.0,
        seed: int | None = None,
        image_size: int = 28,
    ) -> None:
        super().__init__()
        self.topology = topology
        self.n_classes = int(n_classes)
        self.pool_stride = int(pool_stride)
        self.image_size = int(image_size)
        # Fixed scalar — compensates for the small feature magnitude that
        # comes out of tanh·AvgPool. Not a trained parameter.
        self.logit_gain = float(logit_gain)
        if self.image_size % self.pool_stride != 0:
            raise ValueError(
                f"image_size={self.image_size} must be divisible by "
                f"pool_stride={self.pool_stride}"
            )
        spatial = self.image_size // self.pool_stride
        feat_dim = topology.out_channels * spatial * spatial
        self.register_buffer(
            "grouping", _make_grouping(feat_dim, self.n_classes)
        )  # (Cout·spatial², n_classes)
        if seed is None:
            init = (torch.rand(topology.n_params) - 0.5) * 2.0 * float(init_detune_range)
        else:
            g = torch.Generator().manual_seed(int(seed))
            init = (
                torch.rand(topology.n_params, generator=g) - 0.5
            ) * 2.0 * float(init_detune_range)
        self.ideal_params = nn.Parameter(init)
        self.mesh = _PCNNPseudoMesh(n_params=topology.n_params)

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Canonicalise MNIST input to (B, 1, image_size, image_size)."""
        if x.dim() == 2:  # (B, 784)
            side = int(round(math.sqrt(x.shape[-1])))
            if side * side != x.shape[-1]:
                raise ValueError(
                    f"PurePCNNClassifier flat input length {x.shape[-1]} "
                    f"is not a perfect square"
                )
            x = x.view(x.shape[0], 1, side, side)
        elif x.dim() == 3:  # (B, H, W)
            x = x.unsqueeze(1)
        elif x.dim() != 4:
            raise ValueError(
                f"PurePCNNClassifier expects 2D/3D/4D MNIST input, got dim={x.dim()}"
            )
        return x

    def optical_forward(
        self, x: torch.Tensor, params: torch.Tensor
    ) -> torch.Tensor:
        """Photonic conv → tanh → AvgPool → flatten. Returns (B, Cout·spatial²).

        tanh — not LeakyReLU — is used because the signed MRR weight
        F = T_drop − T_through has a mean-negative bimodal distribution
        under uniform-[-π, π] detune init (most rings off-resonance with
        T_through dominant). LeakyReLU preserves that negative bias into
        the pooled feature, stalling CE gradients. tanh breaks the bias.
        """
        y = pcnn_conv_forward(self.topology, params, x)  # (B, Cout, H, W)
        y = torch.tanh(y)
        y = F.avg_pool2d(y, self.pool_stride)  # (B, Cout, H/s, W/s)
        return y.flatten(1)  # (B, Cout · (H/s)²)

    def forward(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """MNIST forward. ``x`` can be (B, 784), (B, H, W), or (B, 1, H, W)."""
        x = self._prepare_input(x)
        if params is None:
            params = self.ideal_params
        features = self.optical_forward(x, params)  # (B, feat_dim)
        logits = self.logit_gain * (features @ self.grouping)  # (B, n_classes)
        return logits


class HybridPCNNClassifier(nn.Module):
    """Photonic-majority PCNN MNIST classifier with Huang-style Linear head.

    Architecture preserves the Huang 2023 §3 pipeline form — photonic conv
    → activation → pool → Linear → logits — with two geometry choices to
    keep photonic-dominant (>50%) against a trainable head:
      (1) Default kernel_size is K=7 (``topology.kernel_size``), so each
          bank carries N=49 detunes; Cout=64 gives 3136 photonic trainable.
          Huang's K=3 collapses to 47% photonic against Linear(64, 10) =
          650 and is refused as the default. K=5 (71% photonic, 69%
          MNIST) is a valid more-faithful alternative.
      (2) Pool is AdaptiveAvgPool2d(1) (GAP) rather than Huang's
          AvgPool(2) + Flatten. With AvgPool(2) the Linear head becomes
          Linear(Cout·14·14, 10) = 125k electronic, which swamps the
          photonic count. GAP compresses the head to Linear(Cout,
          n_classes) = 650 electronic, preserving Huang's learnable-
          Linear form without breaking photonic dominance.

    Trainable split (K=7, Cout=64, n_classes=10):
        3136 photonic (detune heaters) + Linear(64, 10) weights + biases
          = 3136 + 640 + 10 = 3786 total, 82.8% photonic.

    The head lives OUTSIDE the §2.3 calibration loop: drift acts only on
    the detune vector, so cal/uncal/oracle contrasts are pure detune
    contrasts and the Linear head's weights are frozen after pretrain.

    Flow:
        x ∈ R^{B×1×28×28}  (raw MNIST, [0, 1])
          → clamp ≥ 0 + im2col + signed matmul              # Cout·N photonic θ
          → tanh                                             # handles signed-F bias
          → AdaptiveAvgPool2d(1) + flatten                   # (B, Cout)
          → Linear(Cout, n_classes)                          # Huang's trainable head
    """

    def __init__(
        self,
        topology: PCNNConvTopology,
        *,
        n_classes: int = 10,
        init_detune_range: float = math.pi,
        seed: int | None = None,
        image_size: int = 28,
    ) -> None:
        super().__init__()
        self.topology = topology
        self.n_classes = int(n_classes)
        self.image_size = int(image_size)
        self.head = nn.Linear(topology.out_channels, self.n_classes)
        if seed is None:
            init = (torch.rand(topology.n_params) - 0.5) * 2.0 * float(init_detune_range)
        else:
            g = torch.Generator().manual_seed(int(seed))
            init = (
                torch.rand(topology.n_params, generator=g) - 0.5
            ) * 2.0 * float(init_detune_range)
        self.ideal_params = nn.Parameter(init)
        self.mesh = _PCNNPseudoMesh(n_params=topology.n_params)

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        """Canonicalise MNIST input to (B, 1, image_size, image_size)."""
        if x.dim() == 2:
            side = int(round(math.sqrt(x.shape[-1])))
            if side * side != x.shape[-1]:
                raise ValueError(
                    f"HybridPCNNClassifier flat input length {x.shape[-1]} "
                    f"is not a perfect square"
                )
            x = x.view(x.shape[0], 1, side, side)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        elif x.dim() != 4:
            raise ValueError(
                f"HybridPCNNClassifier expects 2D/3D/4D MNIST input, got dim={x.dim()}"
            )
        return x

    def optical_forward(
        self, x: torch.Tensor, params: torch.Tensor
    ) -> torch.Tensor:
        """Photonic conv → tanh → GAP → flatten. Returns (B, Cout)."""
        y = pcnn_conv_forward(self.topology, params, x)  # (B, Cout, H, W)
        y = torch.tanh(y)
        y = F.adaptive_avg_pool2d(y, 1)  # (B, Cout, 1, 1)
        return y.flatten(1)  # (B, Cout)

    def forward(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """MNIST forward. ``x`` can be (B, 784), (B, H, W), or (B, 1, H, W)."""
        x = self._prepare_input(x)
        if params is None:
            params = self.ideal_params
        features = self.optical_forward(x, params)  # (B, Cout)
        return self.head(features)  # (B, n_classes)


__all__ = ["HybridPCNNClassifier", "PurePCNNClassifier"]

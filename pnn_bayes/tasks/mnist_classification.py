"""MNIST classifiers on top of the clean-methodology Clements / Reck mesh.

Photonic-majority variants (legacy digital-dominated ClementsMNISTClassifier
has been removed):

    HybridClementsClassifier / HybridReckClassifier  — 240 photonic + 170
        electronic (linear readout), 58.5% photonic. §2.3 main variants.
    PureClementsClassifier   / PureReckClassifier    — 240 photonic + 0
        electronic, 100% photonic. §2.3 ablation.

Both Clements and Reck share the same MZI unit cell and expose the
identical 240-phase packing for N=16, so the classifier bodies are
topology-agnostic except for the unitary-assembly routine. Reck variants
replace `clements_unitary` with `reck_unitary`; everything else (DCT
encoder, phase mask, intensity head) is identical.

Forward paths accept the mesh parameters externally so the same
classifier instance can be evaluated with (ideal, drifted, calibrated)
phase vectors for the cal/uncal/oracle triple. Drift acts only on the
240 photonic parameters — the readout head (if any) is frozen outside
the calibration loop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..calibrator.clements import (
    ClementsMesh,
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)
from ..calibrator.reck import (
    ReckMesh,
    build_reck_mesh,
    reck_unitary,
)
from ..calibrator.mrr_bank import (
    MRRBankTopology,
    mrr_bank_forward,
    mrr_bank_forward_signed,
)


def _make_dct2d_basis(
    image_size: int, k: int, *, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Orthonormal 2D DCT-II basis, keep k×k lowest-frequency block.

    Returns a (k*k, image_size*image_size) matrix whose rows are the
    flattened 2D basis images, ordered row-major (u, v) with u = outer.
    Used as a FIXED encoder: coeffs = image_flat @ basis.T.
    """
    n = torch.arange(image_size, dtype=torch.float64)
    basis1d = torch.zeros(k, image_size, dtype=torch.float64)
    for f in range(k):
        alpha = (
            math.sqrt(1.0 / image_size)
            if f == 0
            else math.sqrt(2.0 / image_size)
        )
        basis1d[f] = alpha * torch.cos(
            math.pi * (2.0 * n + 1.0) * f / (2.0 * image_size)
        )
    basis2d = torch.zeros(k * k, image_size * image_size, dtype=torch.float64)
    for u in range(k):
        for v in range(k):
            basis2d[u * k + v] = torch.outer(basis1d[u], basis1d[v]).flatten()
    return basis2d.to(dtype)


def _make_grouping(n_modes: int, n_classes: int) -> torch.Tensor:
    """Fixed n_modes×n_classes mapping: intensity i → class (i*n_classes//n_modes).

    Each output class receives a disjoint subset of photonic output modes.
    For (16, 10): class counts ≈ {2,2,1,2,1,2,2,1,2,1} — balanced to within 1.
    Returns a (n_modes, n_classes) binary matrix; logits = intensity @ G.
    """
    G = torch.zeros(n_modes, n_classes, dtype=torch.float32)
    for i in range(n_modes):
        c = (i * n_classes) // n_modes
        G[i, c] = 1.0
    return G


class PureClementsClassifier(nn.Module):
    """Photonic-dominated MNIST classifier — 0 electronic trainable params.

    Flow:
        x ∈ R^{28×28}
          → DCT-II, keep 4×4 low-freq block             # fixed basis
          → signed amplitude × fixed phase_mask         # complex field
          → clements_unitary(mesh, params) @ field      # 240 photonic
          → |·|²                                         # photodetection
          → fixed grouping matrix                       # 16 → 10 logits
          → log-softmax                                 # CE loss target

    The ONLY trainable parameter is `ideal_params ∈ R^{n_mesh_params}`.
    Matches the `forward(x, params=None)` signature used by the deployment
    pipeline (run.py) so classifier variants can be swapped without code changes.
    """

    def __init__(
        self,
        mesh: ClementsMesh,
        *,
        n_classes: int = 10,
        init_theta_mean: float = 0.0,
        init_phi_mean: float = 0.0,
        init_std: float = 0.02,
        image_size: int = 28,
        logit_gain: float = 20.0,
    ) -> None:
        super().__init__()
        self.mesh = mesh
        self.n_modes = mesh.n_modes
        self.n_classes = n_classes
        self.image_size = image_size
        # Fixed scalar — compensates for the |U·x|² energy budget being
        # ≤ 1/N per output port. Without it, softmax(0.1·ones) ≈ uniform
        # and CE gradient on the 240 photonic phases is O(10⁻³), too weak
        # for pretrain to escape the random-init attractor. Not a trained
        # parameter: pure normalization of the classifier's readout scale.
        self.logit_gain = float(logit_gain)
        k = int(round(math.sqrt(self.n_modes)))
        if k * k != self.n_modes:
            raise ValueError(
                f"PureClementsClassifier expects n_modes to be a perfect "
                f"square (for 2D DCT block); got {self.n_modes}"
            )
        self.register_buffer(
            "dct_basis", _make_dct2d_basis(image_size, k)
        )  # (n_modes, image_size²)
        phase_mask = torch.arange(self.n_modes, dtype=torch.float32)
        phase_mask = 2.0 * math.pi * phase_mask / float(self.n_modes)
        self.register_buffer("phase_mask", phase_mask)
        self.register_buffer(
            "grouping", _make_grouping(self.n_modes, self.n_classes)
        )  # (n_modes, n_classes)
        n_mzi = mesh.n_mzi
        init = init_std * torch.randn(mesh.n_params)
        init[:n_mzi] = init[:n_mzi] + float(init_theta_mean)
        init[n_mzi:] = init[n_mzi:] + float(init_phi_mean)
        self.ideal_params = nn.Parameter(init)

    def optical_forward(
        self, x_flat: torch.Tensor, params: torch.Tensor
    ) -> torch.Tensor:
        """Encode → mesh → intensity. Returns (B, N) real."""
        coeffs = x_flat @ self.dct_basis.T  # (B, N), signed real
        norm = coeffs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        amp = coeffs / norm  # unit-power per sample
        phase = self.phase_mask.to(amp.device)
        field = amp.to(torch.complex64) * torch.exp(
            1j * phase
        ).to(torch.complex64)  # (B, N) complex
        U = clements_unitary(self.mesh, params)  # (N, N) complex
        out = field @ U.T  # (B, N) complex
        intensity = out.real.pow(2) + out.imag.pow(2)  # (B, N) real
        return intensity

    def forward(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """MNIST forward. `x` can be (B, 1, 28, 28) or (B, 784)."""
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        if params is None:
            params = self.ideal_params
        intensity = self.optical_forward(x, params)  # (B, N)
        logits = self.logit_gain * (intensity @ self.grouping)  # (B, n_classes)
        return logits


class HybridClementsClassifier(nn.Module):
    """Photonic-majority classifier with a trainable linear readout head.

    Trainable split: 240 photonic (mesh phases) + 160 + 10 electronic
    (Linear(16, 10) weights + biases) = 410 total, 58.5% photonic.

    Matches the Shen-2017 template: fixed photonic front-end, photonic
    nonlinearity (|·|²), small electronic readout in DSP. The head lives
    OUTSIDE the §2.3 calibration loop — drift acts only on mesh phases,
    so cal/uncal/oracle counterfactuals remain pure mesh-phase contrasts.

    Flow:
        x ∈ R^{28×28}
          → DCT-II, keep k×k low-freq block            # fixed basis (0 params)
          → signed amplitude × fixed phase_mask        # (0 params)
          → clements_unitary(mesh, params) @ field     # 240 photonic
          → |·|²                                        # photonic nonlinearity
          → Linear(n_modes, n_classes)                 # 160+10 electronic
    """

    def __init__(
        self,
        mesh: ClementsMesh,
        *,
        n_classes: int = 10,
        init_theta_mean: float = 0.0,
        init_phi_mean: float = 0.0,
        init_std: float = 0.02,
        image_size: int = 28,
    ) -> None:
        super().__init__()
        self.mesh = mesh
        self.n_modes = mesh.n_modes
        self.n_classes = n_classes
        self.image_size = image_size
        k = int(round(math.sqrt(self.n_modes)))
        if k * k != self.n_modes:
            raise ValueError(
                f"HybridClementsClassifier expects n_modes to be a perfect "
                f"square (for 2D DCT block); got {self.n_modes}"
            )
        self.register_buffer(
            "dct_basis", _make_dct2d_basis(image_size, k)
        )  # (n_modes, image_size²)
        phase_mask = torch.arange(self.n_modes, dtype=torch.float32)
        phase_mask = 2.0 * math.pi * phase_mask / float(self.n_modes)
        self.register_buffer("phase_mask", phase_mask)
        self.head = nn.Linear(self.n_modes, n_classes)
        n_mzi = mesh.n_mzi
        init = init_std * torch.randn(mesh.n_params)
        init[:n_mzi] = init[:n_mzi] + float(init_theta_mean)
        init[n_mzi:] = init[n_mzi:] + float(init_phi_mean)
        self.ideal_params = nn.Parameter(init)

    def optical_forward(
        self, x_flat: torch.Tensor, params: torch.Tensor
    ) -> torch.Tensor:
        coeffs = x_flat @ self.dct_basis.T  # (B, N), signed real
        norm = coeffs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        amp = coeffs / norm
        phase = self.phase_mask.to(amp.device)
        field = amp.to(torch.complex64) * torch.exp(
            1j * phase
        ).to(torch.complex64)
        U = clements_unitary(self.mesh, params)
        out = field @ U.T
        intensity = out.real.pow(2) + out.imag.pow(2)
        return intensity

    def forward(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        if params is None:
            params = self.ideal_params
        intensity = self.optical_forward(x, params)  # (B, N)
        return self.head(intensity)  # (B, n_classes)


class PureReckClassifier(nn.Module):
    """Pure-photonic MNIST classifier on a Reck triangular mesh.

    Same flow as :class:`PureClementsClassifier` — only the unitary
    assembly routine differs (``reck_unitary`` vs ``clements_unitary``).
    Parameter packing (θ | φ), N(N-1)/2 MZIs, and mesh.n_params are
    identical for N=16 → 240 trainable photonic phases. Electronic
    trainable count remains 0.
    """

    def __init__(
        self,
        mesh: ReckMesh,
        *,
        n_classes: int = 10,
        init_theta_mean: float = 0.0,
        init_phi_mean: float = 0.0,
        init_std: float = 0.02,
        image_size: int = 28,
        logit_gain: float = 20.0,
    ) -> None:
        super().__init__()
        self.mesh = mesh
        self.n_modes = mesh.n_modes
        self.n_classes = n_classes
        self.image_size = image_size
        self.logit_gain = float(logit_gain)
        k = int(round(math.sqrt(self.n_modes)))
        if k * k != self.n_modes:
            raise ValueError(
                f"PureReckClassifier expects n_modes to be a perfect "
                f"square (for 2D DCT block); got {self.n_modes}"
            )
        self.register_buffer(
            "dct_basis", _make_dct2d_basis(image_size, k)
        )
        phase_mask = torch.arange(self.n_modes, dtype=torch.float32)
        phase_mask = 2.0 * math.pi * phase_mask / float(self.n_modes)
        self.register_buffer("phase_mask", phase_mask)
        self.register_buffer(
            "grouping", _make_grouping(self.n_modes, self.n_classes)
        )
        n_mzi = mesh.n_mzi
        init = init_std * torch.randn(mesh.n_params)
        init[:n_mzi] = init[:n_mzi] + float(init_theta_mean)
        init[n_mzi:] = init[n_mzi:] + float(init_phi_mean)
        self.ideal_params = nn.Parameter(init)

    def optical_forward(
        self, x_flat: torch.Tensor, params: torch.Tensor
    ) -> torch.Tensor:
        coeffs = x_flat @ self.dct_basis.T
        norm = coeffs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        amp = coeffs / norm
        phase = self.phase_mask.to(amp.device)
        field = amp.to(torch.complex64) * torch.exp(
            1j * phase
        ).to(torch.complex64)
        U = reck_unitary(self.mesh, params)
        out = field @ U.T
        intensity = out.real.pow(2) + out.imag.pow(2)
        return intensity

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
        logits = self.logit_gain * (intensity @ self.grouping)
        return logits


class HybridReckClassifier(nn.Module):
    """Photonic-majority MNIST classifier on a Reck triangular mesh.

    Exact analogue of :class:`HybridClementsClassifier` with
    ``reck_unitary`` replacing ``clements_unitary``. The Reck schedule
    (N(N-1)/2 MZIs for N=16 → 240 phases) matches Clements in parameter
    count and packing, so the photonic / electronic split (240 + 170,
    58.5% photonic) is preserved without further code changes.
    """

    def __init__(
        self,
        mesh: ReckMesh,
        *,
        n_classes: int = 10,
        init_theta_mean: float = 0.0,
        init_phi_mean: float = 0.0,
        init_std: float = 0.02,
        image_size: int = 28,
    ) -> None:
        super().__init__()
        self.mesh = mesh
        self.n_modes = mesh.n_modes
        self.n_classes = n_classes
        self.image_size = image_size
        k = int(round(math.sqrt(self.n_modes)))
        if k * k != self.n_modes:
            raise ValueError(
                f"HybridReckClassifier expects n_modes to be a perfect "
                f"square (for 2D DCT block); got {self.n_modes}"
            )
        self.register_buffer(
            "dct_basis", _make_dct2d_basis(image_size, k)
        )
        phase_mask = torch.arange(self.n_modes, dtype=torch.float32)
        phase_mask = 2.0 * math.pi * phase_mask / float(self.n_modes)
        self.register_buffer("phase_mask", phase_mask)
        self.head = nn.Linear(self.n_modes, n_classes)
        n_mzi = mesh.n_mzi
        init = init_std * torch.randn(mesh.n_params)
        init[:n_mzi] = init[:n_mzi] + float(init_theta_mean)
        init[n_mzi:] = init[n_mzi:] + float(init_phi_mean)
        self.ideal_params = nn.Parameter(init)

    def optical_forward(
        self, x_flat: torch.Tensor, params: torch.Tensor
    ) -> torch.Tensor:
        coeffs = x_flat @ self.dct_basis.T
        norm = coeffs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        amp = coeffs / norm
        phase = self.phase_mask.to(amp.device)
        field = amp.to(torch.complex64) * torch.exp(
            1j * phase
        ).to(torch.complex64)
        U = reck_unitary(self.mesh, params)
        out = field @ U.T
        intensity = out.real.pow(2) + out.imag.pow(2)
        return intensity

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
        return self.head(intensity)


@dataclass(frozen=True)
class _MRRPseudoMesh:
    """Mesh-like shim so ``train_classifier`` can read ``model.mesh.n_mzi``
    / ``n_params`` on an MRR classifier without branching.

    MRR bank latent is a single θ vector (one heater per ring) — there is
    no MZI/φ split like Clements/Reck. We expose ``n_mzi == n_params`` so
    the generic trainer treats the entire vector as a θ-block; the φ-block
    regularisers (drift_robust_phi_std, init_phi_mean) then fall through
    with zero effect as intended.
    """

    n_params: int

    @property
    def n_mzi(self) -> int:
        return self.n_params


class PureMRRBankClassifier(nn.Module):
    """Photonic-dominated MRR-bank MNIST classifier — 0 electronic trainable params.

    Flow:
        x ∈ R^{28×28}
          → DCT-II, keep k×k low-freq block           # fixed basis  (0 params)
          → |·|² → unit-power normalise               # intensity-encode
          → mrr_bank_forward(topology, params, power) # rows·cols photonic θ
          → fixed grouping (rows → n_classes)         # 0 electronic params
          → logit_gain · intensity @ grouping         # fixed scalar
          → log-softmax (CE loss target)

    The ONLY trainable parameter is ``ideal_params ∈ R^{rows·cols}`` — the
    ring-level heater θ vector. Matches ``PureClementsClassifier`` /
    ``PureReckClassifier`` at the architectural contract level (0 electronic,
    100% photonic trainable share) so the §2.3 deployment run.py can swap
    Clements → MRR with no change to the controller, safety-floor, or
    cal/uncal/oracle evaluation path.

    Constraint: ``topology.cols`` must be a perfect square so the 2D DCT-II
    block is well-defined. For the default N=16 → 4×4 DCT, 16 input channels,
    16 output rings, n_params=256.
    """

    def __init__(
        self,
        topology: MRRBankTopology,
        *,
        n_classes: int = 10,
        init_theta_mean: float = 0.0,
        init_std: float = 0.02,
        image_size: int = 28,
        logit_gain: float = 20.0,
    ) -> None:
        super().__init__()
        self.topology = topology
        self.rows = topology.rows
        self.cols = topology.cols
        self.n_modes = topology.cols
        self.n_classes = n_classes
        self.image_size = image_size
        self.logit_gain = float(logit_gain)
        k = int(round(math.sqrt(self.cols)))
        if k * k != self.cols:
            raise ValueError(
                f"PureMRRBankClassifier expects topology.cols to be a perfect "
                f"square (for 2D DCT block); got cols={self.cols}"
            )
        self.register_buffer(
            "dct_basis", _make_dct2d_basis(image_size, k)
        )  # (cols, image_size²)
        self.register_buffer(
            "grouping", _make_grouping(self.rows, self.n_classes)
        )  # (rows, n_classes)
        init = init_std * torch.randn(topology.n_params) + float(init_theta_mean)
        self.ideal_params = nn.Parameter(init)
        self.mesh = _MRRPseudoMesh(n_params=topology.n_params)

    def optical_forward(
        self, x_flat: torch.Tensor, params: torch.Tensor
    ) -> torch.Tensor:
        """Encode → MRR bank forward → rows-dim photodetected intensity.

        Normalises per-sample so Σ_c intensity_in[c] = 1 (unit input power),
        mirroring the L2-unit-normalised field in PureClementsClassifier.
        """
        coeffs = x_flat @ self.dct_basis.T  # (B, cols) signed
        intensity_in = coeffs.pow(2)  # coherent |field|² → intensity
        norm = intensity_in.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        intensity_in = intensity_in / norm
        return mrr_bank_forward(self.topology, params, intensity_in)  # (B, rows)

    def forward(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """MNIST forward. ``x`` can be (B, 1, 28, 28) or (B, 784)."""
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        if params is None:
            params = self.ideal_params
        intensity = self.optical_forward(x, params)  # (B, rows)
        logits = self.logit_gain * (intensity @ self.grouping)  # (B, n_classes)
        return logits


class HybridMRRBankClassifier(nn.Module):
    """Photonic-dominated MRR-bank MNIST classifier with linear readout head.

    Trainable split (rows=cols=16, n_classes=10):
        256 photonic (ring heaters θ) + 160 + 10 electronic
        (Linear(16, 10) weights + biases) = 426 total, 60.1% photonic.

    Matches :class:`HybridClementsClassifier` at the architectural contract
    level — DCT-II encoder + photonic front-end + |·|² + small linear head.
    The head lives OUTSIDE the §2.3 calibration loop: drift acts only on the
    photonic θ vector, so cal/uncal/oracle contrasts are pure θ contrasts.

    Flow:
        x ∈ R^{28×28}
          → DCT-II, keep k×k low-freq block           # fixed basis  (0 params)
          → |·|² → unit-power normalise               # intensity-encode
          → mrr_bank_forward(topology, params, power) # rows·cols photonic θ
          → Linear(rows, n_classes)                   # 170 electronic
    """

    def __init__(
        self,
        topology: MRRBankTopology,
        *,
        n_classes: int = 10,
        init_theta_mean: float = 0.0,
        init_std: float = 0.02,
        image_size: int = 28,
    ) -> None:
        super().__init__()
        self.topology = topology
        self.rows = topology.rows
        self.cols = topology.cols
        self.n_modes = topology.cols
        self.n_classes = n_classes
        self.image_size = image_size
        k = int(round(math.sqrt(self.cols)))
        if k * k != self.cols:
            raise ValueError(
                f"HybridMRRBankClassifier expects topology.cols to be a perfect "
                f"square (for 2D DCT block); got cols={self.cols}"
            )
        self.register_buffer(
            "dct_basis", _make_dct2d_basis(image_size, k)
        )  # (cols, image_size²)
        self.head = nn.Linear(self.rows, n_classes)
        init = init_std * torch.randn(topology.n_params) + float(init_theta_mean)
        self.ideal_params = nn.Parameter(init)
        self.mesh = _MRRPseudoMesh(n_params=topology.n_params)

    def optical_forward(
        self, x_flat: torch.Tensor, params: torch.Tensor
    ) -> torch.Tensor:
        """Encode → MRR bank forward → rows-dim photodetected intensity.

        Normalises per-sample so Σ_c intensity_in[c] = 1 (unit input power),
        identical to :class:`PureMRRBankClassifier`.
        """
        coeffs = x_flat @ self.dct_basis.T  # (B, cols) signed
        intensity_in = coeffs.pow(2)
        norm = intensity_in.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        intensity_in = intensity_in / norm
        return mrr_bank_forward(self.topology, params, intensity_in)  # (B, rows)

    def forward(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        if params is None:
            params = self.ideal_params
        intensity = self.optical_forward(x, params)  # (B, rows)
        return self.head(intensity)  # (B, n_classes)


class HybridSignedMRRClassifier(nn.Module):
    """Photonic-dominated signed dual-bank MRR MNIST classifier (Option E).

    Compared to :class:`HybridMRRBankClassifier` (single positive-only bank),
    this variant pairs each photonic layer with a second MRR bank that carries
    the *negative* sign. The photodetected difference `y_pos - y_neg` lifts
    the positivity barrier (single passive add-drop banks can only implement
    entrywise-positive mixing, which caps MNIST accuracy at ~0.68). With
    signed mixing, MNIST test accuracy reaches ≥0.90 — matching the Clements/
    Reck Hybrid baselines at ~60% photonic-dominant share.

    Trainable split (mrr_in_dim=16, hidden_dim=32, n_classes=10, dct=8×8):
        photonic  = 2·(16·32) + 2·(32·10) = 1664 ring heater θ
        electronic= Linear(64,16)+bias (1040)
                  + fc1 bias (32) + fc2 bias (10)           = 1082
        total     = 2746   → 60.6% photonic

    Flow:
        x ∈ R^{28×28}
          → DCT-II keep k×k low-freq block             # fixed basis (0 params)
          → Linear(k², mrr_in_dim) + softplus           # small encoder (learned)
          → +power_floor → unit-power·mrr_in_dim        # positive-power norm
          → mrr_bank_forward_signed(topology_a, θ_a_pos, θ_a_neg, ·)  + bias_a
          → ReLU
          → mrr_bank_forward_signed(topology_b, θ_b_pos, θ_b_neg, ·)  + bias_b
          → logits ∈ R^{n_classes}

    Calibration contract: ``ideal_params`` packs all four θ vectors
    (layout = [θ_a_pos, θ_a_neg, θ_b_pos, θ_b_neg]) so `forward(x,
    params=...)` can accept a drifted / VI-posterior-sample state. For the
    §2.3 pilot the primary photonic layer (fc1) is calibrated; fc2's θ can
    be held at ideal by the caller (pass `params = torch.cat([z_fc1,
    ideal_params[2·n_a:]])`).
    """

    def __init__(
        self,
        topology_a: MRRBankTopology,
        topology_b: MRRBankTopology,
        *,
        n_classes: int = 10,
        mrr_in_dim: int = 16,
        dct_k_side: int = 8,
        image_size: int = 28,
        power_floor: float = 0.01,
        init_theta_mean: float = 0.0,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if topology_a.cols != mrr_in_dim:
            raise ValueError(
                f"topology_a.cols ({topology_a.cols}) must equal mrr_in_dim ({mrr_in_dim})"
            )
        if topology_b.cols != topology_a.rows:
            raise ValueError(
                f"topology_b.cols ({topology_b.cols}) must equal topology_a.rows "
                f"({topology_a.rows}) — fc2 input dim must match fc1 output dim"
            )
        if topology_b.rows != n_classes:
            raise ValueError(
                f"topology_b.rows ({topology_b.rows}) must equal n_classes ({n_classes})"
            )
        self.topology_a = topology_a
        self.topology_b = topology_b
        self.n_classes = int(n_classes)
        self.mrr_in_dim = int(mrr_in_dim)
        self.dct_k_side = int(dct_k_side)
        self.dct_dim = self.dct_k_side * self.dct_k_side
        self.image_size = int(image_size)
        self.power_floor = float(power_floor)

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
        self.bias_b = nn.Parameter(torch.zeros(topology_b.rows))

        n_a = topology_a.n_params
        n_b = topology_b.n_params
        n_total = 2 * n_a + 2 * n_b
        self._n_a = int(n_a)
        self._n_b = int(n_b)
        init = init_std * torch.randn(n_total) + float(init_theta_mean)
        self.ideal_params = nn.Parameter(init)
        self.mesh = _MRRPseudoMesh(n_params=n_total)

    @property
    def n_params_fc1(self) -> int:
        """Calibration state dimension when only fc1 is calibrated (2·n_a)."""
        return 2 * self._n_a

    @property
    def n_params_fc2(self) -> int:
        return 2 * self._n_b

    def split_params(
        self, params: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_a = self._n_a
        n_b = self._n_b
        if params.shape[-1] != 2 * n_a + 2 * n_b:
            raise ValueError(
                f"expected {2*n_a + 2*n_b} params for signed hybrid, "
                f"got {params.shape[-1]}"
            )
        theta_a_pos = params[..., :n_a]
        theta_a_neg = params[..., n_a : 2 * n_a]
        theta_b_pos = params[..., 2 * n_a : 2 * n_a + n_b]
        theta_b_neg = params[..., 2 * n_a + n_b :]
        return theta_a_pos, theta_a_neg, theta_b_pos, theta_b_neg

    def _encode(self, x_flat: torch.Tensor) -> torch.Tensor:
        coeffs = x_flat @ self.dct_basis.T  # (B, dct_dim)
        encoded = F.softplus(self.encoder_linear(coeffs))  # (B, mrr_in_dim) ≥ 0
        encoded = encoded + self.power_floor_vec.unsqueeze(0).to(encoded.device)
        norm = encoded.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        encoded = encoded / norm * float(self.mrr_in_dim)
        return encoded

    def forward(
        self,
        x: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        if params is None:
            params = self.ideal_params
        theta_a_pos, theta_a_neg, theta_b_pos, theta_b_neg = self.split_params(params)
        encoded = self._encode(x)
        y_a = mrr_bank_forward_signed(
            self.topology_a, theta_a_pos, theta_a_neg, encoded
        )
        h1 = F.relu(y_a + self.bias_a)
        y_b = mrr_bank_forward_signed(
            self.topology_b, theta_b_pos, theta_b_neg, h1
        )
        return y_b + self.bias_b


# -------------------------- data helpers ------------------------------


@dataclass(frozen=True)
class MNISTSubset:
    """In-memory MNIST / FashionMNIST split — tiny enough for smoke pilots."""

    x: torch.Tensor  # (N, 1, 28, 28), float32 in [0, 1]
    y: torch.Tensor  # (N,), int64

    def __len__(self) -> int:
        return self.x.size(0)


def _resolve_dataset_cls(kind: str):
    """Map dataset kind string to a torchvision class. Extend here to add
    new image datasets; downstream loaders stay kind-agnostic.
    """
    k = kind.lower()
    if k in ("mnist",):
        from torchvision.datasets import MNIST
        return MNIST
    if k in ("fashion_mnist", "fashionmnist", "fashion-mnist", "fmnist"):
        from torchvision.datasets import FashionMNIST
        return FashionMNIST
    raise ValueError(
        f"unknown dataset kind {kind!r}; expected 'mnist' or 'fashion_mnist'"
    )


def load_mnist_subset(
    root: str | Path,
    *,
    train: bool,
    n_samples: int | None,
    seed: int = 0,
    dataset_kind: str = "mnist",
) -> MNISTSubset:
    """Load MNIST (or FashionMNIST) and return a deterministic random subset.

    `root` is the torchvision-style root (so raw files live at
    `root/<DATASET>/raw/*`). No download is attempted — the caller must
    have pre-populated the dataset on disk.
    """
    from torchvision import transforms

    ds_cls = _resolve_dataset_cls(dataset_kind)
    ds = ds_cls(
        root=str(root),
        train=train,
        download=False,
        transform=transforms.ToTensor(),
    )
    n_total = len(ds)
    if n_samples is None or n_samples >= n_total:
        idx = torch.arange(n_total)
    else:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(n_total, generator=g)[:n_samples]
    xs = torch.stack([ds[int(i)][0] for i in idx], dim=0)
    ys = torch.tensor([int(ds[int(i)][1]) for i in idx], dtype=torch.int64)
    return MNISTSubset(x=xs, y=ys)


def load_mnist_test_val_split(
    root: str | Path,
    *,
    test_n: int,
    val_n: int,
    seed: int = 0,
    dataset_kind: str = "mnist",
) -> tuple[MNISTSubset, MNISTSubset]:
    """Load the test split of MNIST / FashionMNIST and return disjoint
    (test, val) subsets.

    The test subset is the SAME first `test_n` samples that
    `load_mnist_subset(train=False, n_samples=test_n, seed=seed,
    dataset_kind=…)` returns — so a pretrain run and a deployment run see
    the identical oracle test set. The val subset is the next `val_n`
    samples in the shuffled order (disjoint from test).
    """
    from torchvision import transforms

    ds_cls = _resolve_dataset_cls(dataset_kind)
    ds = ds_cls(
        root=str(root),
        train=False,
        download=False,
        transform=transforms.ToTensor(),
    )
    n_total = len(ds)
    if test_n + val_n > n_total:
        raise ValueError(
            f"test_n+val_n={test_n+val_n} exceeds {dataset_kind} test size {n_total}"
        )
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=g)
    test_idx = perm[:test_n]
    val_idx = perm[test_n : test_n + val_n]

    def _stack(idx: torch.Tensor) -> MNISTSubset:
        xs = torch.stack([ds[int(i)][0] for i in idx], dim=0)
        ys = torch.tensor([int(ds[int(i)][1]) for i in idx], dtype=torch.int64)
        return MNISTSubset(x=xs, y=ys)

    return _stack(test_idx), _stack(val_idx)


def evaluate_accuracy(
    model: nn.Module,
    data: MNISTSubset,
    params: torch.Tensor,
    *,
    batch_size: int = 256,
) -> float:
    """Accuracy of `model` on `data` with mesh parameters `params` (external).

    Intentionally independent of model.ideal_params — this is what makes
    cal/uncal/oracle evaluation correct (we never leak trained phases
    into a drifted evaluation).
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, len(data), batch_size):
            xb = data.x[i : i + batch_size]
            yb = data.y[i : i + batch_size]
            logits = model(xb, params=params)
            pred = logits.argmax(dim=-1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())
    return correct / max(total, 1)


def train_classifier(
    model: nn.Module,
    train_data: MNISTSubset,
    *,
    epochs: int,
    lr: float = 3e-3,
    batch_size: int = 128,
    log_every: int = 100,
    seed: int = 0,
    theta_anchor_lambda: float = 0.0,
    drift_robust_theta_std: float = 0.0,
    drift_robust_phi_std: float = 0.0,
    null_basis: torch.Tensor | None = None,
    null_perturb_rad: float = 0.0,
    freeze_ideal_params: bool = False,
    min_epochs: int = 0,
    convergence_window: int = 0,
    convergence_rel_threshold: float = 0.0,
    convergence_patience: int = 1,
    progress: bool = False,
) -> list[float]:
    """Minimal pre-training loop. Updates encoder + head + ideal_params.

    `theta_anchor_lambda` > 0 adds a Jacobian-sensitivity regularizer on
    the θ-slice of `ideal_params`: `λ · mean(cos²(2θ))`. This penalty
    vanishes at θ = π/4 (mid-split MZI, max |∂I/∂θ|) and is maximal at
    θ ∈ {0, π/2, π} (degenerate operating points). Drives the pretrained
    operating point away from the near-identity rank-null regime that
    bottlenecks §2.3 calibration.

    Convergence-based early-stop (when `convergence_window > 0`): after
    `max(min_epochs, 2*convergence_window)` epochs, compare the mean
    train-loss of the most-recent `convergence_window` epochs against
    the window immediately preceding it. If relative improvement
    `(prior - recent) / |prior|` stays below `convergence_rel_threshold`
    for `convergence_patience` consecutive epochs, stop early. `epochs`
    remains the hard cap.

    Returns per-epoch train losses (task CE only; does not include the
    regularizer term — see regularizer_values for those).
    """
    model.train()
    if freeze_ideal_params:
        model.ideal_params.requires_grad_(False)
        opt = torch.optim.Adam(
            [p for n, p in model.named_parameters() if n != "ideal_params"],
            lr=lr,
        )
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    n_mzi = model.mesh.n_mzi
    n_params = model.mesh.n_params
    drift_robust = (drift_robust_theta_std > 0.0) or (drift_robust_phi_std > 0.0)
    use_null = null_basis is not None and null_perturb_rad > 0.0
    if use_null:
        k_null = null_basis.shape[1]
        sigma_null_coeff = float(null_perturb_rad) / max(k_null, 1) ** 0.5
    early_stop = int(convergence_window) > 0
    min_epochs_eff = max(int(min_epochs), 2 * int(convergence_window)) if early_stop else 0
    stalled = 0
    for epoch in range(epochs):
        perm = torch.randperm(len(train_data), generator=g)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, len(train_data), batch_size):
            idx = perm[i : i + batch_size]
            xb = train_data.x[idx]
            yb = train_data.y[idx]
            if drift_robust or use_null:
                noise = torch.zeros(n_params)
                if drift_robust:
                    noise_dr = torch.randn(n_params, generator=g)
                    noise_dr[:n_mzi] = noise_dr[:n_mzi] * float(drift_robust_theta_std)
                    noise_dr[n_mzi:] = noise_dr[n_mzi:] * float(drift_robust_phi_std)
                    noise = noise + noise_dr
                if use_null:
                    coeffs = torch.randn(k_null, generator=g) * sigma_null_coeff
                    noise = noise + (null_basis @ coeffs)
                params_eff = model.ideal_params + noise
                logits = model(xb, params=params_eff)
            else:
                logits = model(xb)
            task_loss = F.cross_entropy(logits, yb)
            loss = task_loss
            if theta_anchor_lambda > 0.0:
                theta_slice = model.ideal_params[:n_mzi]
                reg = torch.cos(2.0 * theta_slice).pow(2).mean()
                loss = loss + float(theta_anchor_lambda) * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += float(task_loss.item())
            n_batches += 1
        losses.append(epoch_loss / max(n_batches, 1))
        rel_improvement = float("nan")
        if early_stop and (epoch + 1) >= min_epochs_eff:
            w = int(convergence_window)
            recent = sum(losses[-w:]) / w
            prior = sum(losses[-2 * w : -w]) / w
            rel_improvement = (prior - recent) / max(abs(prior), 1e-12)
            stop_now = rel_improvement < float(convergence_rel_threshold)
            if stop_now:
                stalled += 1
            else:
                stalled = 0
        else:
            stop_now = False
        if progress:
            tag = ""
            if early_stop and (epoch + 1) >= min_epochs_eff:
                tag = f"  rel_impr={rel_improvement:+.4f}  stalled={stalled}"
            print(
                f"  epoch {epoch+1:3d}/{epochs}  loss={losses[-1]:.4f}{tag}",
                flush=True,
            )
        if stop_now and stalled >= max(int(convergence_patience), 1):
            if progress:
                print(
                    f"  early-stop at epoch {epoch+1} "
                    f"(rel_impr<{convergence_rel_threshold} for {stalled} windows)",
                    flush=True,
                )
            break
    return losses


def shrinkage_correction(
    z_true: torch.Tensor,
    z_ref: torch.Tensor,
    z_hat: torch.Tensor,
    post_std: torch.Tensor,
    effective_prior_std: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-coord James-Stein shrinkage of the blind drift correction.

    Gaussian-Gaussian posterior mean under:
        z_i  ~ N(z_prior_i,  σ_prior_i²)
        ẑ_i | z_i  ≈ N(z_i, σ_post_i²)

    gives the closed-form shrinkage weight
        w_i = σ_prior_i² / (σ_prior_i² + σ_post_i²)

    used to down-weight the blind correction δ̂_i = ẑ_i - z_ref_i:
        z_cal_i = z_true_i + w_i · (z_ref_i - ẑ_i)

    Limits are all physically sensible:
        σ_post << σ_prior (obs informative) → w → 1 → full blind correction
        σ_post ≈  σ_prior (obs weak)        → w → 0.5 → half correction
        σ_post >> σ_prior (obs degrades)    → w → 0 → fall back to uncal

    θ and φ blocks get independent weights — a natural per-block gain that
    scalar-gain search cannot express. No tunable hyperparameters.
    """
    prior_var = effective_prior_std.pow(2)
    post_var = post_std.pow(2)
    w = prior_var / (prior_var + post_var + eps)
    z_cal = z_true + w * (z_ref - z_hat)
    return z_cal, w


def basis_aware_shrinkage_correction(
    z_true: torch.Tensor,
    z_ref: torch.Tensor,
    z_hat: torch.Tensor,
    post_std: torch.Tensor,
    effective_prior_std: torch.Tensor,
    P_T: torch.Tensor,
    *,
    ortho_mode: str = "zero",
    eps: float = 1e-12,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Matrix-shrinkage controller in the adaptive task basis P_T.

    The element-wise controller applies w_i = σ_pri_i²/(σ_pri_i² + σ_post_i²)
    coordinate by coordinate. This throws away the off-diagonal structure
    that exists in the *task basis* P_T (gradient-covariance eigenvectors)
    even when the mean-field VI Σ_post is cartesian-diagonal: the projection
    P_T^⊤ diag(σ_post²) P_T is generally dense in the k-dim task space.

    Procedure (e = z_ref − z_hat):
      1. Project e into r-space:       e_r  = P_T^⊤ e                (k,)
      2. Covariances in r-space:       Σ_r^pri  = P_T^⊤ diag(σ_pri²) P_T
                                       Σ_r^post = P_T^⊤ diag(σ_post²) P_T
      3. Matrix shrinkage:             W_r  = Σ_r^pri (Σ_r^pri + Σ_r^post)^{-1}
      4. r-space control:              u_r  = W_r e_r                 (k,)
      5. Lift to 240-D task piece:     u_T  = P_T u_r
      6. Orthogonal-complement piece (ortho_mode):
           - "zero": u_⊥ = 0 (no correction outside observable subspace)
           - "diag": u_⊥ = w_diag ⊙ (e − P_T P_T^⊤ e)
      7. Commit:                       z_cal = z_true + (u_T + u_⊥)

    Under mean-field VI the element-wise form is W_r's diagonal only; this
    version keeps the full k×k matrix. When P_T rotates between windows
    (which it does under Brownian drift, α_cross 0.85→0.37 over 10w) this
    matters — the element-wise controller is correcting in the *stale*
    basis, this one rotates with the task.

    Args:
        z_true, z_ref, z_hat, post_std, effective_prior_std: as in
            shrinkage_correction (all 240-D in cartesian basis).
        P_T: (240, k) orthonormal columns spanning the current task-
            sensitive subspace. Typically top-k eigenvectors of the
            gradient-covariance matrix G_T at z_current.
        ortho_mode: "zero" (default) or "diag".

    Returns:
        (z_cal, info) where info carries diagnostics:
            W_r (k×k), e_r (k,), u_r (k,), u_T (240,), u_ortho (240,),
            frac_energy_in_T (scalar), k_task (int).
    """
    if P_T.dim() != 2 or P_T.shape[0] != z_true.numel():
        raise ValueError(
            f"P_T must be ({z_true.numel()}, k); got shape {tuple(P_T.shape)}"
        )
    dtype = torch.float64
    device = z_true.device
    P = P_T.to(dtype=dtype, device=device)
    e = (z_ref - z_hat).to(dtype=dtype)
    prior_var = effective_prior_std.to(dtype=dtype).pow(2)
    post_var = post_std.to(dtype=dtype).pow(2)

    k = P.shape[1]
    # Step 1–2: project
    e_r = P.T @ e                                              # (k,)
    Sigma_r_pri = (P.T * prior_var) @ P                        # (k,k)
    Sigma_r_post = (P.T * post_var) @ P                        # (k,k)
    # Symmetrize to kill float asymmetry from the product.
    Sigma_r_pri = 0.5 * (Sigma_r_pri + Sigma_r_pri.T)
    Sigma_r_post = 0.5 * (Sigma_r_post + Sigma_r_post.T)
    S = Sigma_r_pri + Sigma_r_post + eps * torch.eye(k, dtype=dtype, device=device)

    # Step 3: W_r = Σ_pri S^{-1}  — solved as W_r^⊤ = S^{-⊤} Σ_pri^⊤.
    # We only need W_r e_r, so solve S u_r = Σ_pri e_r directly.
    rhs = Sigma_r_pri @ e_r                                    # (k,)
    u_r = torch.linalg.solve(S, rhs)                           # (k,)

    # Step 5: lift back
    u_T_full = (P @ u_r).to(z_true.dtype)                      # (240,)

    # Step 6: orthogonal-complement piece
    if ortho_mode == "diag":
        e_ortho = e - P @ (P.T @ e)
        w_diag = prior_var / (prior_var + post_var + eps)
        u_ortho = (w_diag * e_ortho).to(z_true.dtype)
    elif ortho_mode == "zero":
        u_ortho = torch.zeros_like(z_true)
    else:
        raise ValueError(f"ortho_mode must be 'zero' or 'diag', got {ortho_mode!r}")

    u_total = u_T_full + u_ortho
    z_cal = z_true + u_total

    frac_energy_in_T = (
        float(e_r.pow(2).sum().item() / max(float(e.pow(2).sum().item()), 1e-30))
    )

    info = {
        "W_r": torch.linalg.solve(S, Sigma_r_pri).to(torch.float32),
        "e_r": e_r.to(torch.float32),
        "u_r": u_r.to(torch.float32),
        "u_T": u_T_full,
        "u_ortho": u_ortho,
        "frac_energy_in_T": frac_energy_in_T,
        "k_task": int(k),
    }
    return z_cal, info


def gain_search(
    model: nn.Module,
    val_data: MNISTSubset,
    z_true: torch.Tensor,
    z_ref: torch.Tensor,
    z_hat: torch.Tensor,
    *,
    grid: Iterable[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
) -> tuple[float, dict[str, float]]:
    """Pick scalar gain g that maximises validation accuracy for
    z_cal = z_true + g · (z_ref − z_hat).

    Returns (g_star, {str(g): val_acc for g in grid}). The trace is keyed
    by string (JSON-friendly) so it can be written to seed_*.json.

    Rationale: intensity-only observations have N unobservable global
    phases (|U·E|² invariant under diagonal unitary), so the blind g=1
    inversion can inject gauge noise that hurts task accuracy even when
    z_hat is informative. A scalar gain balances informative-correction
    against gauge-noise — it is the simplest task-metric controller.
    """
    delta = z_ref - z_hat
    best_g = 0.0
    best_acc = -1.0
    trace: dict[str, float] = {}
    for g in grid:
        g_f = float(g)
        z_candidate = z_true + g_f * delta
        acc = evaluate_accuracy(model, val_data, z_candidate)
        trace[f"{g_f:.3f}"] = acc
        if acc > best_acc:
            best_acc = acc
            best_g = g_f
    return best_g, trace


__all__ = [
    "HybridClementsClassifier",
    "HybridMRRBankClassifier",
    "HybridReckClassifier",
    "HybridSignedMRRClassifier",
    "MNISTSubset",
    "PureClementsClassifier",
    "PureMRRBankClassifier",
    "PureReckClassifier",
    "evaluate_accuracy",
    "gain_search",
    "load_mnist_subset",
    "load_mnist_test_val_split",
    "shrinkage_correction",
    "train_classifier",
]

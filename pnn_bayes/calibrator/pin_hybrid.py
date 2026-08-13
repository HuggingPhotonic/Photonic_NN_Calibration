"""PIN hybrid-photonic Bayesian calibrator (§2.5 dynamic-task architecture).

This module is organized in three layers of increasing abstraction:

  1. `PaperPINConvLayer` / `PaperPINMNIST4`
     Paper-faithful forward that mirrors
     `pin_source_code/mnist_recognition/conv_nl.py::tconv_multi_layer_with_input`
     using our measured-piecewise NL primitive. Parameter names
     (`kernel1_1`, `kernel1_2`, `kernel2_1`) match the paper source so
     `ckpt_4/N_nl_layer.pt` checkpoints load with a 1:1 key mapping.
     See the module docstring for the architectural choices that get
     checkpoint convergence (~90% on 4-class MNIST) in one step.

  2. `ChipLevelPINPath` (TODO in the follow-up pass)
     Adds identity-initialized MZM input/output couplers around the
     paper-faithful core, so the full photonic-dominant forward
     MZM → MRR-NL (implicit in layer) → MZI mesh → MRR-NL → MZM is
     expressed with calibratable MZM phase/amp parameters. MZMs at
     identity collapse to the paper-faithful core exactly, preserving
     checkpoint convergence while giving §2.5 nuisance dimensions.

  3. `PINHybridCalibrator` (TODO in the follow-up pass)
     `BayesianCalibrator` ABC implementation. Latent vector packs MZI
     θ/φ (6·G × 2), output MZM phase (G·4), input/output MZM amp+phase
     (2·4 + 2·4). Prior is physics-propagated from fabrication spec.

ARCHITECTURAL KEY: CROSS-GROUP NL RESCALE
-----------------------------------------
The paper's `nl_layer(output1[:, b::4, :], gain)` call takes the `b`-th
branch of all `groups` copies — shape `[B, groups, T]` — and feeds it to
`rescale_matrix` which pools over `(groups · T)` per sample. That
cross-group pool is what makes the NL stage aware of ALL the paths'
same-branch outputs jointly, not each path's branch in isolation.

Our earlier twin (`pin_chip_device_twin.py::MRRStage4`) used a per-path
`MicroringChain` whose rescale only saw that path's own `[B, T]` slice.
With paper weights loaded this reproduced 46% MNIST accuracy vs. paper's
90% because the rescale min/max (and therefore the piecewise phase) was
computed on a 4×-smaller pool. The paper-faithful forward below fixes
this by operating on the full `[B, groups, 4, T]` tensor and slicing
`[:, :, b, :]` for each branch-b NL call — matching paper verbatim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Distribution, Independent, Normal

from ..inference.diagnostics import posterior_entropy, summarize_posterior
from ..inference.vi import fit_vi
from ..priors.modes import PriorMode, PriorSpec, build_prior_spec
from ._pin_primitives import (
    MeasuredPiecewiseNL,
    as_complex,
    complex_abs2,
)
from .base import (
    BayesianCalibrator,
    ELBOTolerance,
    JointObservation,
    Posterior,
    _kl_diag_gaussian,
)


@dataclass(frozen=True)
class PaperDevicePINChipConfig:
    """Configuration for the Yan-2025 PIN chip device twin.

    `nonlinearity_mode` is locked to "measured_piecewise" per
    PREREGISTRATION §11 patch #6 — surrogate_poly and source_exact modes
    are out of scope for §2.5.

    The MZM couplers default to identity (`init_mzm_amp=1.0,
    init_mzm_phase=0.0`, no jitter) so a chip-level wrapper can load the
    paper checkpoint without MZM parameters and still reproduce the
    paper-faithful forward bit-for-bit. Non-identity MZM priors come
    from the calibrator's fabrication spec, not from the config default.
    """

    coeff_path: str = "data/pin/coefficient.mat"
    nonlinearity_mode: str = "measured_piecewise"
    # Number of independent MZI meshes (= paper's `groups`).
    groups: int = 4
    # Output MRR NL: ring-count → gain multiplier sigmoid(nl_coef_out) · {3,2,1,0}
    # and shift amounts {3,2,1,0} are paper constants hard-coded to reproduce
    # the on-chip time-interleaved branch gains with total_delays (3,2,1,0).
    output_gain_multipliers: tuple[int, ...] = (3, 2, 1, 0)
    output_delay_shifts: tuple[int, ...] = (3, 2, 1, 0)
    # NL coefficient shared across layers (paper hard-codes this to 1.0 for
    # the NL-on stages, and None/0.0 for the linear final layer).
    nl_coef_out_value: float = 1.0
    # MZM init (identity by default — see docstring).
    # `init_mzm_amp < 1.0` because amp = sigmoid(amp_raw) asymptotes but
    # never reaches 1.0; 1 - 1e-6 is numerically identity in fp64.
    init_mzm_amp: float = 0.999999
    init_mzm_phase: float = 0.0
    init_std: float = 0.0
    # Paper's measured-piecewise NL constants.
    measured_rescale_low: float = 0.257
    measured_rescale_high: float = 0.35
    measured_clip_low: float = 0.256703
    measured_clip_high: float = 0.470658
    measured_phase_low: float = 0.0
    measured_phase_high: float = -1.51281

    def __post_init__(self) -> None:
        if self.nonlinearity_mode != "measured_piecewise":
            raise ValueError(
                "PIN §2.5 requires nonlinearity_mode='measured_piecewise' "
                "(PREREGISTRATION §11 patch #6). Other modes are deferred."
            )


# ---------------------------------------------------------------------------
# Paper-faithful forward (layer 1 of 3 in the module docstring).
# ---------------------------------------------------------------------------


class PaperPINConvLayer(nn.Module):
    """Exact port of `tconv_multi_layer_with_input` with groups=4.

    State-dict keys (`kernel1_1`, `kernel1_2`, `kernel2_1`) match the
    paper source so `ckpt_4/N_nl_layer.pt` loads with no renaming.

    Forward:
        input [B, 4, T] complex128
          → (optional) input NL (no-op for our checkpoints: k=0)
          → repeat across `groups` copies [B, G·4, T]
          → per-group 4×4 MZI mesh conv (6-MZI triangular cascade)
          → (optional) per-branch cross-group measured-piecewise NL
             with per-branch gain sigmoid(nl_coef_out)·{3,2,1,0}
             and per-branch time-roll shifts {3,2,1,0}
          → per-group output MZM coupler (4→1) with
             kernel2 = -exp(j·kernel2_1)
          → output [B, G, T] complex128

    `output_nl=False, output_delay=False` recovers the linear passthrough
    used by paper's `OpticalConvNetwork` final layer.
    """

    def __init__(
        self,
        *,
        cfg: PaperDevicePINChipConfig,
        output_nl: bool,
        output_delay: bool,
        groups: int | None = None,
        nl_coef_out_value: float | None = None,
        real_dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.groups = int(groups if groups is not None else cfg.groups)
        self.output_nl = bool(output_nl)
        self.output_delay = bool(output_delay)
        self.real_dtype = real_dtype
        self.complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64

        # MZI phases: paper stores as [6, groups]. kernel1_1 = φ, kernel1_2 = θ.
        self.kernel1_1 = nn.Parameter(torch.randn(6, self.groups, dtype=real_dtype))
        self.kernel1_2 = nn.Parameter(torch.randn(6, self.groups, dtype=real_dtype))
        # Output MZM phase: paper stores as [groups, 4, 1].
        self.kernel2_1 = nn.Parameter(torch.randn(self.groups, 4, 1, dtype=real_dtype))

        # Measured-piecewise NL phase core (no learnable parameters).
        self.nl_core = MeasuredPiecewiseNL(
            coeff_path=cfg.coeff_path,
            rescale_low=cfg.measured_rescale_low,
            rescale_high=cfg.measured_rescale_high,
            clip_low=cfg.measured_clip_low,
            clip_high=cfg.measured_clip_high,
            phase_low=cfg.measured_phase_low,
            phase_high=cfg.measured_phase_high,
            dtype=real_dtype,
        )

        nl_val = cfg.nl_coef_out_value if nl_coef_out_value is None else float(nl_coef_out_value)
        self.register_buffer(
            "nl_coef_out",
            torch.tensor(float(nl_val), dtype=real_dtype),
            persistent=False,
        )
        self.output_gain_multipliers = tuple(int(m) for m in cfg.output_gain_multipliers)
        self.output_delay_shifts = tuple(int(s) for s in cfg.output_delay_shifts)
        if len(self.output_gain_multipliers) != 4 or len(self.output_delay_shifts) != 4:
            raise ValueError("output_gain_multipliers and output_delay_shifts must have length 4")

    # ------------------------------------------------------------------
    # Mesh kernel construction: mirrors paper's mat1..mat6 block layout.
    # ------------------------------------------------------------------
    def _mesh_kernel(self) -> torch.Tensor:
        """Return the per-group 4×4 MZI mesh matrix.

        Output shape: `[groups, 4, 4]` complex.

        Reproduces paper's `kernel1 = mat6 @ mat5 @ mat4 @ mat3 @ mat2 @ mat1`
        where mat_i is a 2×2 MZI block embedded at the pair specified by
        `TriangularMZIMesh4x4.pair_order`.
        """
        pair_order = ((0, 1), (1, 2), (2, 3), (0, 1), (1, 2), (0, 1))

        c1 = torch.exp(1j * self.kernel1_1.to(self.complex_dtype))  # [6, groups]
        c2 = torch.exp(1j * self.kernel1_2.to(self.complex_dtype))  # [6, groups]

        device = self.kernel1_1.device
        groups = self.groups
        one = torch.ones(groups, dtype=self.complex_dtype, device=device)
        zero = torch.zeros(groups, dtype=self.complex_dtype, device=device)

        u = torch.eye(4, dtype=self.complex_dtype, device=device).unsqueeze(0).expand(groups, 4, 4).clone()

        for i, (a, b) in enumerate(pair_order):
            c1_i = c1[i]
            c2_i = c2[i]
            m_aa = 0.5 * c1_i * (c2_i - 1)
            m_ab = 0.5 * (1j * c1_i * (1 + c2_i))
            m_ba = 0.5 * (1j * (1 + c2_i))
            m_bb = 0.5 * (1 - c2_i)
            block = torch.eye(4, dtype=self.complex_dtype, device=device).unsqueeze(0).expand(groups, 4, 4).clone()
            block[:, a, a] = m_aa
            block[:, a, b] = m_ab
            block[:, b, a] = m_ba
            block[:, b, b] = m_bb
            u = block @ u

        return u  # [groups, 4, 4]

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        *,
        mrr_detune: torch.Tensor | float = 0.0,
    ) -> torch.Tensor:
        """Paper-faithful forward.

        `mrr_detune` is an optional MRR resonance shift forwarded to
        `MeasuredPiecewiseNL.forward(detune=…)`. It is the latent
        calibration handle for this layer's NL stage; default 0.0
        reproduces the paper-faithful forward bit-for-bit. Units: the
        paper's rescaled-intensity scale (0.257–0.35 band), see
        `src/priors/pin_hybrid_scales.py::MRR_DETUNE_DRIFT`.
        """
        x_c = x if torch.is_complex(x) else as_complex(x, dtype=self.complex_dtype)
        if x_c.dim() != 3 or x_c.shape[1] != 4:
            raise ValueError(f"Expected [B, 4, T], got {tuple(x_c.shape)}")
        x_c = x_c.to(self.complex_dtype)
        B, _, T = x_c.shape
        G = self.groups

        # (1) Broadcast 4-channel input to `groups` copies [B, G, 4, T].
        input_grouped = x_c.unsqueeze(1).expand(B, G, 4, T)

        # (2) MZI mesh: per-group 4×4 matmul.
        kernel1 = self._mesh_kernel()  # [G, 4, 4]
        output1 = torch.einsum("goi,bgit->bgot", kernel1, input_grouped)  # [B, G, 4, T]

        # (3) Cross-group NL stage.
        #     Each branch b gets its own NL call over [B, G, T] (paper's
        #     `output1[:, b::4, :]` slice) with gain sigmoid(nl)·g_mult[b]
        #     and roll shift[b]. Rescale pools over (G·T) per sample.
        if self.output_nl or self.output_delay:
            k = torch.sigmoid(self.nl_coef_out)
            output1_new = torch.zeros_like(output1)
            for b_idx in range(4):
                g_mult = self.output_gain_multipliers[b_idx]
                shift = self.output_delay_shifts[b_idx]
                branch = output1[:, :, b_idx, :]  # [B, G, T]
                if self.output_nl and g_mult != 0:
                    y_branch, _ = self.nl_core(branch, gain=k * float(g_mult), detune=mrr_detune)
                else:
                    # Paper calls `nl_layer(x, 0)` which returns x·exp(j·0) = x,
                    # but still runs the rescale+polyval stack. For our
                    # dtype-safe path, passing gain=0 produces the same result
                    # (since phase·0 = 0). Keep the call for parity.
                    y_branch, _ = self.nl_core(branch, gain=0.0, detune=mrr_detune)
                if self.output_delay and shift > 0:
                    y_branch = torch.roll(y_branch, shifts=shift, dims=-1)
                output1_new[:, :, b_idx, :] = y_branch
            output1 = output1_new

        # (4) Output MZM coupler: kernel2 = 1/2 · exp(j·kernel2_1) · (exp(jπ) - 1)
        #                       = -exp(j·kernel2_1). Shape [G, 4, 1].
        kernel2 = -torch.exp(1j * self.kernel2_1.to(self.complex_dtype))  # [G, 4, 1]
        kernel2_gi = kernel2.squeeze(-1)  # [G, 4]
        # Per-group 4→1 sum: out[b, g, t] = Σ_i kernel2[g, i] · output1[b, g, i, t]
        output2 = torch.einsum("gi,bgit->bgt", kernel2_gi, output1)  # [B, G, T]
        return output2


class PaperPINMNIST4(nn.Module):
    """Paper-faithful 4-class MNIST model (Yan-2025 `OpticalConvNetwork`).

    `num_layer` is the total number of `tconv_multi_layer_with_input`
    stages. With `nl_bool=True`, the first `num_layer-1` stages have NL
    enabled (sigmoid(1.0)·{3,2,1,0} branch gains + time-roll), and the
    last stage is linear (no NL, no roll). With `nl_bool=False`, all
    stages are linear.

    Readout: `|y_last|^2.mean(-1)` over time → [B, groups=4] class logits.

    Checkpoint compatibility: saved keys are `layers.{i}.kernel1_1 [6, G]`,
    `layers.{i}.kernel1_2 [6, G]`, `layers.{i}.kernel2_1 [G, 4, 1]`. Paper
    checkpoints use `model.{i}.` prefix instead, so `load_paper_checkpoint`
    rewrites prefixes.
    """

    def __init__(
        self,
        *,
        num_layer: int = 2,
        nl_bool: bool = True,
        cfg: PaperDevicePINChipConfig | None = None,
        real_dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.num_layer = int(num_layer)
        self.nl_bool = bool(nl_bool)
        self.cfg = cfg or PaperDevicePINChipConfig()
        self.real_dtype = real_dtype

        if self.num_layer < 1:
            raise ValueError(f"num_layer must be >= 1, got {self.num_layer}")

        layers: list[nn.Module] = []
        if self.nl_bool:
            # First num_layer-1 stages: NL-on + delay.
            for _ in range(self.num_layer - 1):
                layers.append(
                    PaperPINConvLayer(
                        cfg=self.cfg,
                        output_nl=True,
                        output_delay=True,
                        real_dtype=real_dtype,
                    )
                )
            # Last stage: linear.
            layers.append(
                PaperPINConvLayer(
                    cfg=self.cfg,
                    output_nl=False,
                    output_delay=False,
                    real_dtype=real_dtype,
                )
            )
        else:
            for _ in range(self.num_layer):
                layers.append(
                    PaperPINConvLayer(
                        cfg=self.cfg,
                        output_nl=False,
                        output_delay=False,
                        real_dtype=real_dtype,
                    )
                )
        self.layers = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        *,
        mrr_detune_per_layer: Sequence[torch.Tensor | float] | None = None,
    ) -> torch.Tensor:
        """Input [B, 4, T] → logits [B, 4] via |y|² mean over T.

        `mrr_detune_per_layer` (optional): sequence of length `num_layer`
        whose i-th entry is the detune forwarded to layer i's NL stage.
        None ⇒ all zeros (paper-faithful). Per-layer 0.0 for linear
        stages is fine (they ignore the argument). This is the vector
        calibration handle used by `PINHybridCalibrator`.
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
        return complex_abs2(y).mean(dim=-1)

    # ------------------------------------------------------------------
    # Checkpoint loading.
    # ------------------------------------------------------------------
    def load_paper_checkpoint(self, path: str | Path, strict: bool = True) -> None:
        """Load a paper `ckpt_4/N_nl_layer.pt` checkpoint.

        Paper keys have the form `model.{i}.{kernel1_1,kernel1_2,kernel2_1}`
        from `OpticalConvNetwork.model = nn.Sequential(...)`. Our keys are
        `layers.{i}.{...}`. This function rewrites the prefix.
        """
        state = torch.load(path, map_location="cpu")
        remapped: dict[str, torch.Tensor] = {}
        for k, v in state.items():
            if k.startswith("model."):
                new_k = "layers." + k[len("model.") :]
            else:
                new_k = k
            remapped[new_k] = v.to(self.real_dtype) if v.is_floating_point() else v
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        if strict:
            # kernel2_2 is a constant (π) in the paper source, not in the
            # checkpoint. nl_coef_out_in/out are fixed tensors, not params.
            allowed_unexpected = {
                k
                for k in unexpected
                if k.endswith(".kernel2_2") or k.endswith(".nl_coef_in") or k.endswith(".nl_coef_out")
            }
            hard_unexpected = [k for k in unexpected if k not in allowed_unexpected]
            if missing:
                raise RuntimeError(f"Paper checkpoint missing keys: {missing}")
            if hard_unexpected:
                raise RuntimeError(f"Paper checkpoint has unexpected keys: {hard_unexpected}")


# ---------------------------------------------------------------------------
# Chip-level wrapper (layer 2 in the module docstring).
# ---------------------------------------------------------------------------


class MZMCoupler4(nn.Module):
    """Per-channel 4-way MZM input/output coupler.

    Each channel applies `y = amp · exp(j·phi) · x`, with
        amp = sigmoid(amp_raw)     (bounded in (0, 1))
        phi = phase bias.

    Defaults: `amp_raw → sigmoid^{-1}(1-ε)` so initial amp ≈ 1 and the
    MZM collapses to identity. `phi = 0` and `init_std = 0` keep the
    MZM at pure identity so `ChipLevelPINMNIST4` with a paper checkpoint
    reproduces `PaperPINMNIST4` bit-for-bit — see the docstring on
    `ChipLevelPINMNIST4`.
    """

    _IDENTITY_AMP_EPS = 1e-6  # sigmoid(amp_raw) ≈ 1 - 2e-6 at init

    def __init__(
        self,
        *,
        num_channels: int = 4,
        init_amp: float = 1.0 - _IDENTITY_AMP_EPS,
        init_phase: float = 0.0,
        init_std: float = 0.0,
        real_dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        if not (0.0 < init_amp < 1.0):
            raise ValueError(f"MZM init_amp must be in (0, 1), got {init_amp}")
        self.num_channels = int(num_channels)
        self.real_dtype = real_dtype
        self.complex_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64

        # amp = sigmoid(amp_raw); invert to get init.
        amp_raw_init = torch.log(torch.tensor(init_amp, dtype=real_dtype) / (1.0 - init_amp))
        self.amp_raw = nn.Parameter(
            torch.full((self.num_channels,), float(amp_raw_init.item()), dtype=real_dtype)
            + float(init_std) * torch.randn(self.num_channels, dtype=real_dtype)
        )
        self.phase = nn.Parameter(
            torch.full((self.num_channels,), float(init_phase), dtype=real_dtype)
            + float(init_std) * torch.randn(self.num_channels, dtype=real_dtype)
        )

    def amp(self) -> torch.Tensor:
        return torch.sigmoid(self.amp_raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[1] != self.num_channels:
            raise ValueError(f"Expected [B, {self.num_channels}, T], got {tuple(x.shape)}")
        x_c = x.to(self.complex_dtype) if torch.is_complex(x) else as_complex(x, dtype=self.complex_dtype)
        amp_c = self.amp().to(self.complex_dtype).view(1, self.num_channels, 1)
        phase_c = torch.exp(1j * self.phase.to(self.complex_dtype)).view(1, self.num_channels, 1)
        return amp_c * phase_c * x_c


class ChipLevelPINMNIST4(nn.Module):
    """Photonic-dominant chip-level PIN forward.

    Forward chain:
        Input [B, 4, T]
          → MZM input coupler (4 × per-channel amp+phase)
          → PaperPINMNIST4.layers (MRR-NL + MZI mesh + MRR-NL + output MZM)
          → MZM output coupler (4 × per-channel amp+phase)
          → |y|^2.mean(-1) → [B, 4] logits.

    At MZM identity initialization (`init_std=0`, amp ≈ 1, phase = 0),
    this module's forward reduces to `PaperPINMNIST4` exactly, so the
    paper checkpoint still reproduces 90.06% MNIST test accuracy. The
    MZMs are active parameters for the Bayesian calibrator (§2.5): their
    priors come from the fabrication spec, and they drift across windows
    under the AR(1) transition model.
    """

    def __init__(
        self,
        *,
        num_layer: int = 2,
        nl_bool: bool = True,
        cfg: PaperDevicePINChipConfig | None = None,
        real_dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.cfg = cfg or PaperDevicePINChipConfig()
        if not (0.0 < self.cfg.init_mzm_amp < 1.0):
            raise ValueError(
                f"PaperDevicePINChipConfig.init_mzm_amp must be in (0, 1), got {self.cfg.init_mzm_amp}"
            )
        self.real_dtype = real_dtype

        # Input MZM coupler (4 × per-channel amp+phase).
        self.input_coupler = MZMCoupler4(
            num_channels=4,
            init_amp=self.cfg.init_mzm_amp,
            init_phase=self.cfg.init_mzm_phase,
            init_std=self.cfg.init_std,
            real_dtype=real_dtype,
        )
        # Paper-faithful core (MRR-NL + MZI + MRR-NL + output-MZM).
        self.core = PaperPINMNIST4(
            num_layer=num_layer,
            nl_bool=nl_bool,
            cfg=self.cfg,
            real_dtype=real_dtype,
        )
        # Output MZM coupler (4 × per-channel amp+phase).
        self.output_coupler = MZMCoupler4(
            num_channels=4,
            init_amp=self.cfg.init_mzm_amp,
            init_phase=self.cfg.init_mzm_phase,
            init_std=self.cfg.init_std,
            real_dtype=real_dtype,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        mrr_detune_per_layer: Sequence[torch.Tensor | float] | None = None,
    ) -> torch.Tensor:
        y = self.input_coupler(x)
        if mrr_detune_per_layer is None:
            y = self.core.layers(y)
        else:
            if len(mrr_detune_per_layer) != self.core.num_layer:
                raise ValueError(
                    f"mrr_detune_per_layer has length {len(mrr_detune_per_layer)}, "
                    f"expected num_layer={self.core.num_layer}"
                )
            for layer, d in zip(self.core.layers, mrr_detune_per_layer):
                y = layer(y, mrr_detune=d)
        y = self.output_coupler(y)
        return complex_abs2(y).mean(dim=-1)

    def load_paper_checkpoint(self, path: str | Path, strict: bool = True) -> None:
        """Load a paper checkpoint into the core `PaperPINMNIST4.layers`.

        MZM couplers are untouched: as long as they are at identity
        initialization (default), the chip-level forward reproduces the
        paper-faithful forward exactly.
        """
        self.core.load_paper_checkpoint(path, strict=strict)


# ---------------------------------------------------------------------------
# Latent-vector packing for `PINHybridCalibrator` (layer 3).
# ---------------------------------------------------------------------------
#
# Packing layout (flat latent `z ∈ R^{n_total}`):
#
#   z[0 : n_mzi_total]                       =  MZI/MZM phases (rad)
#     per layer: kernel1_1 [6, G] + kernel1_2 [6, G] + kernel2_1 [G, 4, 1]
#     block width per layer = 14·G = 56 for G=4.
#   z[n_mzi_total : n_mzi_total + n_mrr]     =  MRR detune shifts (norm intensity)
#     one entry per NL-enabled layer (default `num_layer − 1`).
#
# The two blocks correspond to the two physical drift classes:
#   * MZI/MZM phases drift on the thermo-optic heater timescale
#     (τ ≈ 100 s, ρ_MZI ≈ 0.99 at 1 s) — see `pin_hybrid_scales.MZI_PHASE_DRIFT`.
#   * MRR detunings drift on the composite thermal + FCD + Kerr timescale
#     (τ ≈ 10 s, ρ_MRR ≈ 0.90 at 1 s) — see `pin_hybrid_scales.MRR_DETUNE_DRIFT`.
#
# `pin_flat_forward` consumes z and runs `PaperPINMNIST4.forward`
# differentiably by overriding the module's nn.Parameters via
# `torch.func.functional_call` and threading the MRR block through the
# `mrr_detune_per_layer` forward kwarg. Gradients flow back into z,
# which is what VI's reparameterization path needs.


@dataclass(frozen=True)
class PINLatentSpec:
    """Describes the `z` → model-parameter map used by `PINHybridCalibrator`.

    Kept frozen so the same spec can be hashed / serialized alongside
    smoke artefacts.
    """

    num_layer: int
    groups: int
    nl_bool: bool
    # Per-layer MZI block widths. Derived at construction from `groups`.
    n_kernel1_1: int = 0  # 6·G
    n_kernel1_2: int = 0  # 6·G
    n_kernel2_1: int = 0  # G·4·1

    @property
    def n_mzi_per_layer(self) -> int:
        return int(self.n_kernel1_1 + self.n_kernel1_2 + self.n_kernel2_1)

    @property
    def n_mzi_total(self) -> int:
        return int(self.num_layer * self.n_mzi_per_layer)

    @property
    def n_mrr(self) -> int:
        # One detune per NL-enabled stage. With `nl_bool=True`, the last
        # layer is linear; so `num_layer − 1` detune dims. With
        # `nl_bool=False`, no NL anywhere → 0 MRR dims.
        if not self.nl_bool:
            return 0
        return max(0, int(self.num_layer) - 1)

    @property
    def n_total(self) -> int:
        return int(self.n_mzi_total + self.n_mrr)

    @property
    def layer_has_nl(self) -> tuple[bool, ...]:
        if not self.nl_bool:
            return tuple(False for _ in range(self.num_layer))
        return tuple(i < self.num_layer - 1 for i in range(self.num_layer))


def make_pin_latent_spec(model: "PaperPINMNIST4 | ChipLevelPINMNIST4") -> PINLatentSpec:
    """Infer the latent spec from a built PIN model."""
    core = model.core if isinstance(model, ChipLevelPINMNIST4) else model
    G = int(core.cfg.groups)
    return PINLatentSpec(
        num_layer=int(core.num_layer),
        groups=G,
        nl_bool=bool(core.nl_bool),
        n_kernel1_1=6 * G,
        n_kernel1_2=6 * G,
        n_kernel2_1=G * 4 * 1,
    )


def pin_pack_params(
    model: "PaperPINMNIST4 | ChipLevelPINMNIST4",
    *,
    mrr_detune_init: float = 0.0,
) -> tuple[torch.Tensor, PINLatentSpec]:
    """Pack the model's current MZI/MZM parameters into a flat z vector.

    MRR detune block is initialised to `mrr_detune_init` (default 0 =
    identity, matches the paper-faithful NL). Returns (z, spec) so the
    caller can use `spec` for unpacking / `pin_flat_forward`.
    """
    spec = make_pin_latent_spec(model)
    core = model.core if isinstance(model, ChipLevelPINMNIST4) else model
    dtype = core.layers[0].kernel1_1.dtype
    device = core.layers[0].kernel1_1.device
    chunks: list[torch.Tensor] = []
    for layer in core.layers:
        chunks.append(layer.kernel1_1.detach().flatten())
        chunks.append(layer.kernel1_2.detach().flatten())
        chunks.append(layer.kernel2_1.detach().flatten())
    mzi = (
        torch.cat(chunks).to(dtype=dtype, device=device)
        if chunks
        else torch.empty(0, dtype=dtype, device=device)
    )
    mrr = torch.full(
        (spec.n_mrr,), float(mrr_detune_init), dtype=dtype, device=device
    )
    return torch.cat([mzi, mrr]), spec


def pin_unpack_params(
    z: torch.Tensor,
    spec: PINLatentSpec,
    *,
    prefix: str = "",
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    """Unpack z into (override_dict_for_functional_call, per-layer detune list).

    `prefix` is prepended to each override key, so
        prefix="layers."   → keys like "layers.0.kernel1_1"       (PaperPINMNIST4)
        prefix="core.layers."→ keys like "core.layers.0.kernel1_1" (ChipLevelPINMNIST4)

    The returned detune list has length `spec.num_layer`; entries for
    linear stages are scalar-zero tensors so `PaperPINMNIST4.forward`
    accepts a uniform-length sequence.
    """
    G = int(spec.groups)
    overrides: dict[str, torch.Tensor] = {}
    cursor = 0
    for li in range(spec.num_layer):
        k11 = z[cursor : cursor + 6 * G].view(6, G)
        cursor += 6 * G
        k12 = z[cursor : cursor + 6 * G].view(6, G)
        cursor += 6 * G
        k21 = z[cursor : cursor + G * 4 * 1].view(G, 4, 1)
        cursor += G * 4 * 1
        overrides[f"{prefix}{li}.kernel1_1"] = k11
        overrides[f"{prefix}{li}.kernel1_2"] = k12
        overrides[f"{prefix}{li}.kernel2_1"] = k21

    mrr_block = z[cursor : cursor + spec.n_mrr]
    cursor += spec.n_mrr
    assert cursor == spec.n_total, f"packing cursor mismatch: {cursor} != {spec.n_total}"

    # Expand to per-layer list, zero for linear layers.
    detune_list: list[torch.Tensor] = []
    mrr_idx = 0
    for li in range(spec.num_layer):
        if spec.layer_has_nl[li]:
            detune_list.append(mrr_block[mrr_idx])
            mrr_idx += 1
        else:
            detune_list.append(z.new_zeros(()))
    return overrides, detune_list


def pin_flat_forward(
    model: "PaperPINMNIST4 | ChipLevelPINMNIST4",
    z: torch.Tensor,
    x: torch.Tensor,
    spec: PINLatentSpec | None = None,
) -> torch.Tensor:
    """Differentiable forward `y = model(x; z)` using `torch.func.functional_call`.

    `z` has shape `(n_total,)` per `spec`. Gradients flow back into `z`
    through both the MZI/MZM overrides and the MRR-detune kwarg.
    """
    from torch.func import functional_call

    if spec is None:
        spec = make_pin_latent_spec(model)
    if z.numel() != spec.n_total:
        raise ValueError(f"z has {z.numel()} elements, expected {spec.n_total}")

    if isinstance(model, ChipLevelPINMNIST4):
        prefix = "core.layers."
    else:
        prefix = "layers."
    overrides, detune_list = pin_unpack_params(z, spec, prefix=prefix)
    return functional_call(
        model,
        overrides,
        args=(x,),
        kwargs={"mrr_detune_per_layer": detune_list},
    )


# ---------------------------------------------------------------------------
# PINHybridCalibrator — BayesianCalibrator impl on the paper-faithful forward.
# ---------------------------------------------------------------------------


@dataclass
class PINHybridCalibrator(BayesianCalibrator):
    """Bayesian calibrator for the PIN hybrid architecture.

    Observation model
    -----------------
    Task-aware: given a held-out batch `(val_x, val_y)` drawn once at
    deployment time, we observe the categorical label distribution
        p(val_y | val_x, z) = ∏_b Cat( y_b ;  softmax( model(val_x; z)_b ) ).
    This matches `src/calibrator/likelihood/task_aware.py` at the
    algebraic level; the calibrator wraps it to fit the
    `BayesianCalibrator` ABC (which expects `likelihood(z, obs) →
    Distribution`). The likelihood is independent of any probe hardware
    — just a supervised recalibration step on the same task used to
    pretrain the model.

    Latent
    ------
    Flat `z ∈ R^{n_total}` packed by `pin_pack_params`:
      * `z_MZI` block (n_mzi_total dims): MZI/MZM phases for all layers.
        Drifts on the thermo-optic heater timescale
        (`pin_hybrid_scales.MZI_PHASE_DRIFT`).
      * `z_MRR` block (n_mrr dims): NL detune shifts, one per NL-enabled
        stage. Drifts on the composite MRR timescale
        (`pin_hybrid_scales.MRR_DETUNE_DRIFT`).

    VI family: mean-field diagonal Gaussian. Block structure is captured
    by the per-dim AR(1) coefficients in `kalman_ar1_predict` (per-dim ρ
    support was added for exactly this purpose), not by a
    block-correlated variational posterior. That matches the current
    PCNN / MRRBank pattern and keeps the 2-block partition observable
    through the prior, not the posterior parameterization.

    `model` must accept `forward(x, *, mrr_detune_per_layer=…)`. Both
    `PaperPINMNIST4` and `ChipLevelPINMNIST4` satisfy this. Typical use:
    attach the model already loaded with a paper checkpoint, freeze its
    nn.Parameters (we override them via `functional_call`), and call
    `fit_window`.
    """

    model: nn.Module  # PaperPINMNIST4 | ChipLevelPINMNIST4
    spec: PINLatentSpec
    prior_mean_fab: torch.Tensor
    prior_std_fab: torch.Tensor
    val_x: torch.Tensor  # held-out probe batch; fixed at window start
    val_y: torch.Tensor  # matching labels
    init_log_std: float = -2.3  # exp(-2.3) ≈ 0.1 initial posterior std

    def __post_init__(self) -> None:
        if self.prior_mean_fab.shape != self.prior_std_fab.shape:
            raise ValueError(
                f"prior_mean_fab shape {tuple(self.prior_mean_fab.shape)} "
                f"!= prior_std_fab shape {tuple(self.prior_std_fab.shape)}"
            )
        if self.prior_mean_fab.numel() != self.spec.n_total:
            raise ValueError(
                f"prior_mean_fab has {self.prior_mean_fab.numel()} elements, "
                f"expected spec.n_total={self.spec.n_total}"
            )
        if self.val_x.shape[0] != self.val_y.shape[0]:
            raise ValueError(
                f"val_x batch {self.val_x.shape[0]} != val_y batch {self.val_y.shape[0]}"
            )

    # ------------------------------------------------------------------
    # ABC interface.
    # ------------------------------------------------------------------

    def physics_prior(self, mode: PriorMode) -> PriorSpec:
        return build_prior_spec(self.prior_std_fab, mode=mode, mean=self.prior_mean_fab)

    def likelihood(self, params: torch.Tensor, obs: JointObservation) -> Distribution:
        """Categorical task-label likelihood `p(val_y | val_x, params)`.

        Ignores `obs` — the probe batch is fixed in `self.val_x/val_y`.
        Returns an Independent-Categorical distribution so the generic
        `BayesianCalibrator.elbo` machinery can score log_prob(val_y).
        """
        del obs  # The task-aware likelihood uses self.val_x/val_y exclusively.
        logits = pin_flat_forward(self.model, params, self.val_x, self.spec)
        # Independent(Categorical(probs), reinterpreted=1) so log_prob sums
        # over the batch dim when the caller passes val_y of shape (B,).
        base = Categorical(logits=logits)
        return Independent(base, reinterpreted_batch_ndims=0)

    def variational_family(self, prior: PriorSpec) -> tuple[torch.Tensor, torch.Tensor]:
        mean = prior.mean.clone()
        log_std = torch.full_like(prior.std, float(self.init_log_std))
        return mean, log_std

    def fit_window(
        self,
        obs: JointObservation,
        prior: PriorSpec,
        tolerance: ELBOTolerance,
        *,
        lr: float = 5e-3,
        n_mc: int = 2,
        vi_generator: torch.Generator | None = None,
    ) -> Posterior:
        del obs  # val_x/val_y are on `self` already.
        init_mean, init_log_std = self.variational_family(prior)
        val_y = self.val_y

        def elbo_fn(q_mean: torch.Tensor, q_std: torch.Tensor) -> torch.Tensor:
            eps = torch.randn(
                (n_mc,) + q_mean.shape,
                device=q_mean.device,
                dtype=q_mean.dtype,
                generator=vi_generator,
            )
            lls: list[torch.Tensor] = []
            for i in range(n_mc):
                z = q_mean + q_std * eps[i]
                logits = pin_flat_forward(self.model, z, self.val_x, self.spec)
                lls.append(-F.cross_entropy(logits, val_y, reduction="sum"))
            ell = torch.stack(lls).mean()
            kl = _kl_diag_gaussian(q_mean, q_std, prior.mean, prior.std)
            return ell - kl

        mean, std, report = fit_vi(init_mean, init_log_std, elbo_fn, tolerance, lr=lr)
        return Posterior(mean=mean, std=std, prior=prior, convergence=report)

    def posterior_diagnostics(self, posterior: Posterior) -> dict[str, Any]:
        diags = summarize_posterior(posterior.mean, posterior.std, posterior.prior)
        H_theta, H_theta_per_dim = posterior_entropy(posterior.std)
        return {
            "entropy_theta": H_theta,
            "entropy_theta_per_dim": H_theta_per_dim,
            "entropy_nats": diags.entropy_nats,
            "entropy_per_dim": diags.entropy_per_dim,
            "kl_q_p": diags.kl_q_p,
            "effective_dim": diags.effective_dim,
            "bimodality": diags.bimodality,
            "mzi_block_std_mean": float(posterior.std[: self.spec.n_mzi_total].mean().item()),
            "mrr_block_std_mean": (
                float(posterior.std[self.spec.n_mzi_total :].mean().item())
                if self.spec.n_mrr > 0
                else float("nan")
            ),
        }


__all__ = [
    "ChipLevelPINMNIST4",
    "MZMCoupler4",
    "PaperDevicePINChipConfig",
    "PaperPINConvLayer",
    "PaperPINMNIST4",
    "PINHybridCalibrator",
    "PINLatentSpec",
    "make_pin_latent_spec",
    "pin_flat_forward",
    "pin_pack_params",
    "pin_unpack_params",
]

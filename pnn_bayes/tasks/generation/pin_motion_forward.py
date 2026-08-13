"""Parameterized PIN motion forward for Yan 2025 pose-generate architecture.

Design
------
Yan's `OpticalConvNetwork(6)` stacks 15 `tconv_multi_layer_full` instances
(12 main + 3 backend).  Each instance exposes six learnable parameters:

    kernel1_1, kernel1_2, kernel2_1, kernel2_2  # MZI phase blocks
    nl_coef_in, nl_coef_out                     # NL coef blocks (scalar-ish)

We do NOT modify Yan's model code.  Instead we enumerate the parameters and
pack them into a single flat latent `z` that `torch.func.functional_call`
uses to override the nn.Parameters during a forward pass.  This preserves
bit-parity at `z == z_ref` (the trained weights) and gives a single handle
for Stage 1+ Bayesian calibration.

Latent layout
-------------
`z` is a 1-D tensor partitioned into two contiguous blocks:

    z[0 : n_mzi]          -> flattened MZI phases (all kernel*_*)
    z[n_mzi : n_mzi+n_nl] -> flattened NL coefs (nl_coef_in, nl_coef_out)

Per-block order is deterministic: `model.named_parameters()` iteration order,
filtered by role.  The `PINMotionLatentSpec` dataclass freezes this layout.

Usage
-----
    from pin_motion_forward import (
        build_pin_motion_spec, pin_motion_pack, pin_motion_flat_forward,
    )

    # Import Yan's model (stubs cv2, patches .cuda() for non-CUDA runs).
    model = load_yan_motion_model(action_num=1, device="cpu")
    spec  = build_pin_motion_spec(model)
    z_ref = pin_motion_pack(model, spec)      # shape [n_mzi + n_nl]
    y     = pin_motion_flat_forward(model, z_ref, x, spec)  # == model(x)

Stage 0b parity test: flat_forward(z_ref) must give the same FID as Yan's
model(x) in Stage 0a (±5% band).
"""

from __future__ import annotations

import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.func import functional_call

__all__ = [
    "PINMotionLatentSpec",
    "load_yan_motion_model",
    "build_pin_motion_spec",
    "pin_motion_pack",
    "pin_motion_unpack",
    "pin_motion_flat_forward",
]


def _yan_repo() -> Path:
    raw_path = os.environ.get("YAN_REPO")
    if not raw_path:
        raise RuntimeError(
            "Set YAN_REPO to the local checkout of the external motion-model repository."
        )
    repo = Path(raw_path).expanduser().resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f"YAN_REPO does not point to a directory: {repo}")
    return repo
MZI_PARAM_NAMES = ("kernel1_1", "kernel1_2", "kernel2_1", "kernel2_2")
NL_PARAM_NAMES = ("nl_coef_in", "nl_coef_out")


# ---------------------------------------------------------------------------
# Yan 2025 model loader (handles env quirks)
# ---------------------------------------------------------------------------


def _prepare_yan_import_env() -> Path:
    """Make `from train import OpticalConvNetwork` succeed on arbitrary envs.

    - Stubs cv2 (Yan's train.py imports it at top level, not used by model).
    - If CUDA unavailable, makes .cuda() a no-op (Yan's conv_nl_opt.py has
      two hardcoded `.cuda()` calls on helper tensors in forward).
    """
    yan_repo = _yan_repo()
    if str(yan_repo) not in sys.path:
        sys.path.insert(0, str(yan_repo))
    if os.getcwd() != str(yan_repo):
        os.chdir(yan_repo)

    if "cv2" not in sys.modules:
        m = types.ModuleType("cv2")
        m.__file__ = "<stub:cv2>"
        sys.modules["cv2"] = m

    if not torch.cuda.is_available():

        def _noop(self, *a, **kw):
            return self

        torch.Tensor.cuda = _noop  # type: ignore[assignment]
        torch.nn.Module.cuda = _noop  # type: ignore[assignment]

    return yan_repo


def load_yan_motion_model(
    action_num: int = 1,
    device: str = "cpu",
    ckpt_epoch: int = 99,
) -> nn.Module:
    """Instantiate Yan 2025 `OpticalConvNetwork(6)` and load per-action ckpt."""
    yan_repo = _prepare_yan_import_env()
    from train import OpticalConvNetwork  # noqa: E402

    model = OpticalConvNetwork(6)
    ckpt_path = yan_repo / f"logs/ckpt_action{action_num}/{ckpt_epoch}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing Yan motion checkpoint: {ckpt_path}")
    model.load_state_dict(torch.load(str(ckpt_path), map_location="cpu"))
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Latent spec
# ---------------------------------------------------------------------------


@dataclass
class PINMotionLatentSpec:
    """Frozen layout of the flat latent `z` for PIN motion model.

    Attributes
    ----------
    param_order : list of (full_name, role, shape)
        Order in which parameters appear in `z`.  `role` is "mzi" or "nl".
    n_mzi : int
        Total dim of MZI block (sum of numel over all kernel* params).
    n_nl : int
        Total dim of NL block (sum of numel over nl_coef_in/out).
    """

    param_order: List[Tuple[str, str, Tuple[int, ...]]] = field(default_factory=list)
    n_mzi: int = 0
    n_nl: int = 0

    @property
    def n_total(self) -> int:
        return self.n_mzi + self.n_nl

    def __repr__(self) -> str:
        return (
            f"PINMotionLatentSpec(n_mzi={self.n_mzi}, n_nl={self.n_nl}, "
            f"n_total={self.n_total}, n_params={len(self.param_order)})"
        )


def _role_of(param_name: str) -> str:
    tail = param_name.split(".")[-1]
    if tail in MZI_PARAM_NAMES:
        return "mzi"
    if tail in NL_PARAM_NAMES:
        return "nl"
    raise ValueError(f"Unrecognized parameter name: {param_name!r}")


def build_pin_motion_spec(model: nn.Module) -> PINMotionLatentSpec:
    """Enumerate model parameters, partition into (MZI, NL) blocks."""
    mzi_entries: List[Tuple[str, str, Tuple[int, ...]]] = []
    nl_entries: List[Tuple[str, str, Tuple[int, ...]]] = []
    unknown: List[str] = []

    for name, p in model.named_parameters():
        try:
            role = _role_of(name)
        except ValueError:
            unknown.append(f"{name} {tuple(p.shape)}")
            continue
        entry = (name, role, tuple(p.shape))
        (mzi_entries if role == "mzi" else nl_entries).append(entry)

    if unknown:
        raise ValueError(
            "PIN motion model has unexpected parameters not in {MZI, NL}: "
            + ", ".join(unknown)
        )

    param_order = mzi_entries + nl_entries
    n_mzi = sum(int(torch.tensor(s).prod().item()) for _, _, s in mzi_entries)
    n_nl = sum(int(torch.tensor(s).prod().item()) for _, _, s in nl_entries)
    return PINMotionLatentSpec(param_order=param_order, n_mzi=n_mzi, n_nl=n_nl)


# ---------------------------------------------------------------------------
# Pack / unpack / flat forward
# ---------------------------------------------------------------------------


def pin_motion_pack(
    model: nn.Module,
    spec: PINMotionLatentSpec,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Flatten current model parameters into `z` following `spec` order."""
    params = dict(model.named_parameters())
    chunks = []
    for name, _role, _shape in spec.param_order:
        chunks.append(params[name].detach().to(dtype).flatten())
    return torch.cat(chunks)


def pin_motion_unpack(
    z: Tensor,
    spec: PINMotionLatentSpec,
    model: nn.Module | None = None,
) -> Dict[str, Tensor]:
    """Convert flat `z` into a `{full_name: tensor}` overrides dict.

    If `model` is given, each override tensor is cast to the dtype of the
    corresponding parameter so `functional_call` does not mix dtypes.
    """
    ref_dtypes: Dict[str, torch.dtype] = {}
    if model is not None:
        for name, p in model.named_parameters():
            ref_dtypes[name] = p.dtype

    overrides: Dict[str, Tensor] = {}
    idx = 0
    for name, _role, shape in spec.param_order:
        n = 1
        for s in shape:
            n *= s
        chunk = z[idx : idx + n].view(*shape)
        if name in ref_dtypes:
            chunk = chunk.to(ref_dtypes[name])
        overrides[name] = chunk
        idx += n
    if idx != z.numel():
        raise ValueError(
            f"Latent z has {z.numel()} elements but spec consumes {idx}."
        )
    return overrides


def pin_motion_flat_forward(
    model: nn.Module,
    z: Tensor,
    x: Tensor,
    spec: PINMotionLatentSpec,
    *,
    detune_nl: Tensor | None = None,
) -> Tensor:
    """Forward with latent-z override.

    Parameters
    ----------
    model  : the unmodified Yan OpticalConvNetwork
    z      : flat latent, shape [spec.n_total]
    x      : model input, shape [B, 20, 24] (float32)
    spec   : the latent layout
    detune_nl : optional additive shift on the NL block (shape [spec.n_nl]).
        Default None ≡ zero detune (parity mode).  Non-zero detune is the
        Stage 1+ calibration handle — it adds to nl_coef_in / nl_coef_out
        BEFORE `sigmoid(·)` is applied inside Yan's forward.

    Returns
    -------
    y : model output, shape [B, 20, 3] (float32, real via final ABS/mean).
    """
    overrides = pin_motion_unpack(z, spec, model=model)

    if detune_nl is not None:
        if detune_nl.numel() != spec.n_nl:
            raise ValueError(
                f"detune_nl has {detune_nl.numel()} elements; expected {spec.n_nl}."
            )
        idx = 0
        for name, role, shape in spec.param_order:
            if role != "nl":
                continue
            n = 1
            for s in shape:
                n *= s
            shift = detune_nl[idx : idx + n].view(*shape).to(overrides[name].dtype)
            overrides[name] = overrides[name] + shift
            idx += n

    return functional_call(model, overrides, (x,))

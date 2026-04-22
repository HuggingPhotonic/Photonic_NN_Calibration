from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch
from torch.distributions import Distribution, Independent, Normal


class PriorMode(Enum):
    FABRICATION_SCALE = "fabrication_scale"
    WEAK_GAUSSIAN = "weak_gaussian"
    NO_PRIOR = "no_prior"


@dataclass(frozen=True)
class PriorSpec:
    """A pre-materialized prior: mean, per-parameter std, and the source mode.

    Keeping the tensors explicit (not lazy) makes KL reproducible across runs
    and lets diagnostics hash the exact prior used.
    """

    mode: PriorMode
    mean: torch.Tensor
    std: torch.Tensor

    def distribution(self) -> Distribution:
        base = Normal(self.mean, self.std)
        return Independent(base, reinterpreted_batch_ndims=self.mean.dim())

    def rms_std(self) -> float:
        return float(torch.sqrt(torch.mean(self.std.pow(2))).item())


def build_prior_spec(
    fabrication_std: torch.Tensor,
    *,
    mode: PriorMode,
    mean: torch.Tensor | None = None,
    no_prior_multiplier: float = 4.0,
    no_prior_floor: float = 0.25,
) -> PriorSpec:
    """Construct a PriorSpec from a fabrication-derived per-parameter std.

    - FABRICATION_SCALE keeps the per-parameter std as given (physics-propagated).
    - WEAK_GAUSSIAN replaces it with a constant vector whose value equals the
      RMS of the fabrication std. Same degrees of freedom, no directional info.
    - NO_PRIOR uses a much wider isotropic std (floor-protected) to emulate an
      uninformative-but-proper prior; kept proper so ELBO stays finite.
    """
    if fabrication_std.ndim == 0:
        raise ValueError("fabrication_std must be at least 1-D")
    if mean is None:
        mean = torch.zeros_like(fabrication_std)
    if mean.shape != fabrication_std.shape:
        raise ValueError(
            f"mean shape {tuple(mean.shape)} does not match std shape {tuple(fabrication_std.shape)}"
        )

    if mode is PriorMode.FABRICATION_SCALE:
        std = fabrication_std.clone()
    elif mode is PriorMode.WEAK_GAUSSIAN:
        rms = torch.sqrt(torch.mean(fabrication_std.pow(2)))
        std = torch.full_like(fabrication_std, float(rms.item()))
    elif mode is PriorMode.NO_PRIOR:
        rms = float(torch.sqrt(torch.mean(fabrication_std.pow(2))).item())
        wide = max(no_prior_multiplier * rms, no_prior_floor)
        std = torch.full_like(fabrication_std, wide)
    else:
        raise ValueError(f"Unknown PriorMode: {mode}")

    return PriorSpec(mode=mode, mean=mean, std=std)

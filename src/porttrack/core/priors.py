"""Physics-informed prior construction, shaping controls, and O(1)-memory recursion."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from .types import PriorMode, PriorSpec


def shape_prior_std(
    raw_std: torch.Tensor,
    mode: PriorMode,
    *,
    weak_mult: float = 4.0,
    weak_floor: float = 0.25,
) -> torch.Tensor:
    """Apply prior-shaping arm rule to a positive standard-deviation vector.

    - ``"FAB"``, ``"PHYS"``, ``"TWO_BLOCK"``: preserve per-coordinate physics structure.
    - ``"MM"``, ``"SCALAR"``: moment-matched (equal-RMS, equal-trace) isotropic vector.
    - ``"WEAK"``: broad isotropic vector ``max(weak_mult * RMS, weak_floor)``.
    """
    std = raw_std.detach().to(torch.float64).clone()
    key = mode.upper()
    if key in ("FAB", "PHYS", "TWO_BLOCK"):
        return std
    rms = float(torch.sqrt(torch.mean(std.square())).item())
    if key in ("MM", "SCALAR"):
        return torch.full_like(std, rms)
    if key == "WEAK":
        return torch.full_like(std, max(weak_mult * rms, weak_floor))
    raise ValueError(f"Unknown prior mode {mode!r}; expected FAB/PHYS/TWO_BLOCK/MM/SCALAR/WEAK")


def build_photonic_fab_prior(
    n_mzi: int,
    *,
    z_ref: torch.Tensor | None = None,
    sigma_theta_fab: float = 0.09525690846329322,
    sigma_phi_fab: float = math.pi / math.sqrt(3.0),
    sigma_theta_step: float = 0.020,
    sigma_phi_step: float = 0.100,
    mode: PriorMode = "FAB",
    reset_each_window: bool = False,
) -> PriorSpec:
    """Construct the foundry-calibrated two-block MZI prior (Supporting Information S1.2).

    Default values match the 1,550 nm Ansys Lumerical varFDTD/MODE Monte Carlo
    propagation (``sigma_theta = 0.0953 rad``, ``sigma_phi = pi/sqrt(3) rad``)
    and baseline Clements thermal steps (``20 mrad`` splitting, ``100 mrad`` phase).
    """
    d = 2 * n_mzi
    mean = torch.zeros(d, dtype=torch.float64) if z_ref is None else z_ref.detach().to(torch.float64).clone()
    raw_std0 = torch.cat(
        [
            torch.full((n_mzi,), sigma_theta_fab, dtype=torch.float64),
            torch.full((n_mzi,), sigma_phi_fab, dtype=torch.float64),
        ]
    )
    raw_step = torch.cat(
        [
            torch.full((n_mzi,), sigma_theta_step, dtype=torch.float64),
            torch.full((n_mzi,), sigma_phi_step, dtype=torch.float64),
        ]
    )
    return PriorSpec(
        mean=mean,
        std=raw_std0,
        process_std=raw_step,
        mode=mode,
        reset_each_window=reset_each_window,
    )


def build_two_block_process_std(
    n_mzi: int,
    *,
    sigma_theta_step: float = 0.020,
    sigma_phi_step: float = 0.100,
) -> torch.Tensor:
    """Return concatenated ``(theta, phi)`` process-drift standard deviations."""
    return torch.cat(
        [
            torch.full((n_mzi,), sigma_theta_step, dtype=torch.float64),
            torch.full((n_mzi,), sigma_phi_step, dtype=torch.float64),
        ]
    )


def propagate_prior(
    post_mean: torch.Tensor,
    post_std: torch.Tensor,
    control_u: torch.Tensor,
    process_var: torch.Tensor,
    *,
    drift_diag: torch.Tensor | None = None,
    mean_offset: torch.Tensor | None = None,
    write_var: torch.Tensor | None = None,
    control_diag: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Constant-memory O(1) state-space prediction step (Equation 5).

    Computes:
      ``mu_{w+1}^- = A_w mu_w + B_w u_w + c_w``
      ``v_{w+1}^-  = A_w^2 v_w + q_w + write_var``
    """
    mu = post_mean.detach().to(torch.float64)
    v = post_std.detach().to(torch.float64).square()
    u = control_u.detach().to(torch.float64)
    q = process_var.detach().to(torch.float64).clamp_min(0.0)

    a = torch.ones_like(mu) if drift_diag is None else drift_diag.detach().to(torch.float64)
    b = torch.ones_like(mu) if control_diag is None else control_diag.detach().to(torch.float64)
    c = torch.zeros_like(mu) if mean_offset is None else mean_offset.detach().to(torch.float64)

    next_mean = a * mu + b * u + c
    next_var = a.square() * v + q
    if write_var is not None:
        next_var = next_var + write_var.detach().to(torch.float64).clamp_min(0.0)
    return next_mean, next_var.clamp_min(1e-24).sqrt()


def load_foundry_prior_summary(
    name: str = "theta_cpl",
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load one of the bundled Lumerical varFDTD/MODE foundry provenance JSONs."""
    mapping = {
        "theta_cpl": "theta_cpl_prior_fit.json",
        "mesh_phi": "mesh_phi_prior_summary.json",
        "mrr": "mrr_prior_summary.json",
        "mrr_si_ng4p2": "mrr_prior_summary_si_ng4p2.json",
    }
    if name not in mapping:
        raise ValueError(f"Unknown summary {name!r}; choose from {sorted(mapping)}")
    if data_dir is None:
        # Resolve relative to repository root (src/porttrack/core/priors.py -> repo/data/foundry_priors)
        root = Path(__file__).resolve().parents[3]
        base = root / "data" / "foundry_priors"
    else:
        base = Path(data_dir)
    path = base / mapping[name]
    if not path.exists():
        raise FileNotFoundError(f"Foundry prior provenance file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

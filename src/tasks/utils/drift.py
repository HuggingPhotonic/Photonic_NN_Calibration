"""Drift injection for deployment-calibration experiments (§2.4 robustness).

Architecture-agnostic AR(1) drift simulator covering all five §2.3/§2.5
architectures. Generalizes the MZI-mesh-specific simulator in
`online_calibration/online_bayes_clements_classification_mnist_v10.py:670-762`
to arbitrary parameter blocks.

DESIGN
------
A deployment realization carries two additive residuals against the
as-designed parameters:

    true_params = designed_params + static_residual + dynamic_residual(t) - control(t)

  * `static_residual` — drawn once per simulator instance (fabrication).
  * `dynamic_residual` — AR(1) trajectory driven by a shared scalar
    temperature process and per-block control-noise crosstalk.

The latent vector is partitioned into `DriftBlockSpec` blocks (e.g. θ
and φ for an MZI mesh; θ alone for an MRR bank; detune alone for a PCNN
kernel). Each block has its own {AR(1) rate, innovation std, temperature
coupling, crosstalk kernel} and broadcasts from a per-group state to
per-parameter drift via a `group_index` map.

Factories provided:
  * `build_mzi_mesh_blocks` — Clements/Reck two-block (θ, φ) preset with
    defaults from the legacy `DeploymentNoiseConfig`.
  * `build_flat_drift_blocks` — per-parameter trivial-grouping preset
    for MRR banks and PCNN kernels.

The simulator returns static/dynamic tensors for each block; the caller
is responsible for combining them with the designed operating point and
any applied control to form the ground-truth parameter vector consumed
by the forward model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class DriftEnvConfig:
    """Environment shared across all drift blocks.

    Update rule (per `step`):
        temp_{t+1} = rho_temp · temp_t + sigma_temp · N(0, 1)

    `sigma_control` is the drive std for the per-group control-noise
    crosstalk term; `readout_std` is parked here for downstream probe
    construction and is NOT consumed by the drift simulator itself.
    """

    rho_temp: float = 0.95
    sigma_temp: float = 0.02
    sigma_control: float = 0.06
    readout_std: float = 0.005


@dataclass(frozen=True)
class DriftBlockSpec:
    """AR(1) + crosstalk spec for one contiguous block of the flat latent.

    Step update (per-group):
        u      = sigma_control · N(0, I_n_groups)           # from env
        c      = crosstalk_kernel @ u                        # (n_groups,)
        d_{t+1} = rho · d_t + alpha_temp · temp_t
                  + beta_crosstalk · c
                  + sigma_dyn · N(0, I_n_groups)

    Per-parameter drift is then `d_per_param = d_{t+1}[group_index]`.
    """

    name: str
    n_params: int
    n_groups: int
    group_index: torch.Tensor  # (n_params,) long, values in [0, n_groups)

    static_scale: float = 1.0
    sigma_static: float = 0.0  # one-shot fabrication std at construction

    alpha_temp: float = 0.0
    beta_crosstalk: float = 0.0
    rho: float = 0.99
    sigma_dyn: float = 0.0
    crosstalk_bandwidth: float = 3.0  # ignored if beta_crosstalk == 0

    def __post_init__(self) -> None:
        if self.group_index.numel() != self.n_params:
            raise ValueError(
                f"group_index size ({self.group_index.numel()}) != n_params ({self.n_params})"
            )
        if int(self.group_index.max().item()) >= self.n_groups:
            raise ValueError(
                f"group_index max ({int(self.group_index.max().item())}) "
                f">= n_groups ({self.n_groups})"
            )


def build_exponential_crosstalk_matrix(
    n: int, bandwidth: float, *, device: torch.device | None = None
) -> torch.Tensor:
    """Row-normalized exponential decay on group-index distance.

    Port of `v10.py:176-181` verbatim. Couples per-group control noise to
    spatially-neighboring groups under the assumption that adjacent
    layers/heaters share environmental noise.
    """
    if device is None:
        device = torch.device("cpu")
    idx = torch.arange(n, dtype=torch.float32, device=device)
    D = torch.abs(idx[:, None] - idx[None, :])
    C = torch.exp(-D / bandwidth)
    return C / (C.sum(dim=1, keepdim=True) + 1e-12)


def expand_group_to_params(
    group_values: torch.Tensor, group_index: torch.Tensor
) -> torch.Tensor:
    """Broadcast per-group values to per-parameter values.

    Matches legacy `expand_layer_drifts` (`v10.py:172-173`) semantics.
    `group_values`: (n_groups,), `group_index`: (n_params,) long.
    """
    return group_values[group_index]


class DriftSimulator:
    """AR(1) drift simulator over a partitioned flat latent.

    Construction draws per-block static fabrication residuals once.
    Each `.step()` advances the shared temperature trajectory and every
    block's dynamic state, returning both group-level and per-parameter
    static/dynamic tensors.

    Contract:
      * Pure PyTorch; no random-state leakage — a `torch.Generator` can
        be threaded in for reproducibility.
      * Returned tensors are cloned so the caller can safely cache them.
      * The simulator is architecture-agnostic; the caller maps the
        returned `{<name>_static_params, <name>_dynamic_params}` onto its
        flat latent convention and subtracts its control vector to form
        the true operating-point parameters.
    """

    def __init__(
        self,
        blocks: list[DriftBlockSpec],
        env: DriftEnvConfig,
        *,
        device: torch.device | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        if device is None:
            device = torch.device("cpu")
        if not blocks:
            raise ValueError("DriftSimulator requires at least one block")
        self.device = device
        self.env = env
        self.blocks = list(blocks)
        self._generator = generator

        self._crosstalk: dict[str, torch.Tensor] = {}
        for b in self.blocks:
            if b.beta_crosstalk != 0.0 and b.n_groups > 1:
                self._crosstalk[b.name] = build_exponential_crosstalk_matrix(
                    b.n_groups, b.crosstalk_bandwidth, device=device
                )
            else:
                self._crosstalk[b.name] = torch.eye(b.n_groups, device=device)

        self._group_idx: dict[str, torch.Tensor] = {
            b.name: b.group_index.to(device=device, dtype=torch.long) for b in self.blocks
        }

        self._static_group: dict[str, torch.Tensor] = {}
        for b in self.blocks:
            if b.sigma_static > 0.0:
                self._static_group[b.name] = (
                    b.static_scale * b.sigma_static * self._randn((b.n_groups,))
                )
            else:
                self._static_group[b.name] = torch.zeros(b.n_groups, device=device)

        self._dyn_group: dict[str, torch.Tensor] = {
            b.name: torch.zeros(b.n_groups, device=device) for b in self.blocks
        }
        self._temp: torch.Tensor = torch.zeros((), device=device)

    def _randn(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(
            shape, device=self.device, generator=self._generator
        )

    def step(self) -> dict[str, Any]:
        env = self.env
        self._temp = (
            env.rho_temp * self._temp + env.sigma_temp * self._randn(()).squeeze()
        )

        out: dict[str, Any] = {"temp": self._temp.clone()}
        for b in self.blocks:
            if b.n_groups > 1 and b.beta_crosstalk != 0.0:
                u = env.sigma_control * self._randn((b.n_groups,))
                crosstalk_term = self._crosstalk[b.name] @ u
            else:
                crosstalk_term = torch.zeros(b.n_groups, device=self.device)

            self._dyn_group[b.name] = (
                b.rho * self._dyn_group[b.name]
                + b.alpha_temp * self._temp
                + b.beta_crosstalk * crosstalk_term
                + b.sigma_dyn * self._randn((b.n_groups,))
            )

            static_group = self._static_group[b.name]
            dyn_group = self._dyn_group[b.name]
            static_params = expand_group_to_params(static_group, self._group_idx[b.name])
            dyn_params = expand_group_to_params(dyn_group, self._group_idx[b.name])
            out[f"{b.name}_static_group"] = static_group.clone()
            out[f"{b.name}_dynamic_group"] = dyn_group.clone()
            out[f"{b.name}_static_params"] = static_params.clone()
            out[f"{b.name}_dynamic_params"] = dyn_params.clone()
        return out

    @property
    def temperature(self) -> torch.Tensor:
        return self._temp.clone()


def build_mzi_mesh_blocks(
    n_mzi: int,
    n_layers: int,
    mzi_to_layer: torch.Tensor,
    *,
    theta_kwargs: dict[str, Any] | None = None,
    phi_kwargs: dict[str, Any] | None = None,
) -> list[DriftBlockSpec]:
    """Two-block (θ, φ) factory for Clements/Reck MZI meshes.

    Defaults reproduce the legacy `DeploymentNoiseConfig` (v10.py:670-689)
    verbatim — per-MZI drift is broadcast from a per-layer AR(1) state
    with temperature coupling and nearest-neighbor crosstalk.
    """
    theta_defaults: dict[str, Any] = dict(
        static_scale=1.0,
        sigma_static=0.0,
        alpha_temp=0.010,
        beta_crosstalk=0.050,
        rho=0.990,
        sigma_dyn=0.004,
        crosstalk_bandwidth=3.0,
    )
    phi_defaults: dict[str, Any] = dict(
        static_scale=1.0,
        sigma_static=0.0,
        alpha_temp=0.006,
        beta_crosstalk=0.020,
        rho=0.995,
        sigma_dyn=0.006,
        crosstalk_bandwidth=3.0,
    )
    if theta_kwargs:
        theta_defaults.update(theta_kwargs)
    if phi_kwargs:
        phi_defaults.update(phi_kwargs)

    return [
        DriftBlockSpec(
            name="theta",
            n_params=n_mzi,
            n_groups=n_layers,
            group_index=mzi_to_layer,
            **theta_defaults,
        ),
        DriftBlockSpec(
            name="phi",
            n_params=n_mzi,
            n_groups=n_layers,
            group_index=mzi_to_layer,
            **phi_defaults,
        ),
    ]


def build_flat_drift_blocks(
    n_params: int,
    *,
    name: str = "theta",
    **kwargs: Any,
) -> list[DriftBlockSpec]:
    """Single-block per-parameter factory (no grouping).

    Suitable for MRR-bank θ latent (per-heater drift) and PCNN detune
    latent (per-ring drift). If crosstalk is desired with a non-trivial
    kernel, pass `beta_crosstalk` > 0 and a `crosstalk_bandwidth`.
    """
    group_index = torch.arange(n_params, dtype=torch.long)
    defaults: dict[str, Any] = dict(
        sigma_dyn=0.004,
        rho=0.99,
        sigma_static=0.0,
        static_scale=1.0,
    )
    defaults.update(kwargs)
    return [
        DriftBlockSpec(
            name=name,
            n_params=n_params,
            n_groups=n_params,
            group_index=group_index,
            **defaults,
        ),
    ]


__all__ = [
    "DriftEnvConfig",
    "DriftBlockSpec",
    "DriftSimulator",
    "build_exponential_crosstalk_matrix",
    "expand_group_to_params",
    "build_mzi_mesh_blocks",
    "build_flat_drift_blocks",
]

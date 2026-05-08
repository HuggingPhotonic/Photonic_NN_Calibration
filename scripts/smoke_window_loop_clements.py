"""End-to-end smoke test: window_loop on a toy N=4 Clements mesh.

Verifies the predict → probe → fit → control → advance pipeline runs
for a handful of windows against the Clements calibrator after the
probe-batching wiring. Prints per-window RMSE(posterior vs true) so a
regression in the inference loop shows up visibly.
"""
from __future__ import annotations

import math

import torch

from src.calibrator import (
    ClementsCalibrator,
    ELBOTolerance,
    build_clements_mesh,
    clements_unitary,
    batched_probe_intensity,
)
from src.likelihood.joint import NoiseModel
from src.priors.modes import PriorMode, TransitionMode
from src.tasks.utils.drift import (
    DriftEnvConfig,
    DriftSimulator,
    build_mzi_mesh_blocks,
)
from src.tasks.utils.probe import build_probe_bank
from src.tasks.utils.window_loop import (
    WindowLoopConfig,
    run_window_loop,
)


def main() -> None:
    torch.manual_seed(0)
    n_modes = 4

    mesh = build_clements_mesh(n_modes=n_modes)
    n_mzi = mesh.n_mzi
    n_params = mesh.n_params
    n_layers = n_modes

    # MZI → layer map (layer-major packing in build_clements_mesh).
    mzi_to_layer = torch.zeros(n_mzi, dtype=torch.long)
    ptr = 0
    for layer_idx, pairs in enumerate(mesh.pair_layers):
        for _ in pairs:
            mzi_to_layer[ptr] = layer_idx
            ptr += 1

    designed_params = torch.zeros(n_params)
    designed_params[:n_mzi] = 0.5 * math.pi
    designed_params[n_mzi:] = 0.0

    prior_mean_fab = designed_params.clone()
    prior_std_fab = torch.full((n_params,), 0.1)
    # Wider φ prior to match the fabrication spec.
    prior_std_fab[n_mzi:] = math.pi / math.sqrt(3.0)

    noise = NoiseModel(
        intensity_sigma=torch.tensor(0.005),
        shot_coeff=None,
        probe_sigma=torch.tensor(0.005),
    )
    input_field = torch.zeros(n_modes, dtype=torch.complex64)
    input_field[0] = 1.0

    calibrator = ClementsCalibrator(
        mesh=mesh,
        input_field=input_field,
        noise=noise,
        prior_mean_fab=prior_mean_fab,
        prior_std_fab=prior_std_fab,
    )

    probe_bank, probe_layout = build_probe_bank(
        n_modes, n_random=4, seed=0, include_pairs=True, include_harmonics=True
    )

    env = DriftEnvConfig(rho_temp=0.95, sigma_temp=0.02, sigma_control=0.06)
    blocks = build_mzi_mesh_blocks(
        n_mzi=n_mzi,
        n_layers=n_layers,
        mzi_to_layer=mzi_to_layer,
    )
    drift_sim = DriftSimulator(blocks, env)

    def residual_builder(snapshot: dict) -> torch.Tensor:
        return torch.cat(
            [
                snapshot["theta_static_params"] + snapshot["theta_dynamic_params"],
                snapshot["phi_static_params"] + snapshot["phi_dynamic_params"],
            ],
            dim=0,
        )

    def forward_fn(params: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
        U = clements_unitary(mesh, params)
        return batched_probe_intensity(U, probes)

    cfg = WindowLoopConfig(
        n_windows=5,
        probe_total_count=6,
        probe_anchor_count=2,
        probe_n_mc=8,
        probe_n_reads=4,
        readout_std=0.005,
        prior_mode=PriorMode.FABRICATION_SCALE,
        transition_mode=TransitionMode.PHYSICS_RELAY,
    )
    tolerance = ELBOTolerance(
        rel_tol=1e-3, patience_steps=5, min_steps=30, max_steps=120
    )

    records = run_window_loop(
        calibrator=calibrator,
        forward_fn=forward_fn,
        designed_params=designed_params,
        drift_sim=drift_sim,
        residual_builder=residual_builder,
        probe_bank=probe_bank,
        probe_layout=probe_layout,
        tolerance=tolerance,
        cfg=cfg,
    )

    for r in records:
        rmse_post = (r.posterior_mean - r.true_params).pow(2).mean().sqrt().item()
        rmse_pri = (r.prior_mean - r.true_params).pow(2).mean().sqrt().item()
        print(
            f"w={r.window:02d} | "
            f"prior_RMSE={rmse_pri:.4f} post_RMSE={rmse_post:.4f} "
            f"|Δcontrol|={r.control_increment.abs().max().item():.4f} "
            f"steps={r.steps_taken} conv={r.converged}"
        )

    print("smoke test OK")


if __name__ == "__main__":
    main()

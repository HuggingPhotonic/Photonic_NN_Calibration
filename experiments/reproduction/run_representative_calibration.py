#!/usr/bin/env python3
"""Small deterministic inference--measurement--control reproduction.

This is a computational smoke test of the complete calibration mechanism, not
a replacement for the task-scale experiments reported in the paper. It uses the
same Clements forward model, fabrication-structured Gaussian prior, iterated
linearized posterior and posterior-shrinkage controller as the main codebase.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pnn_bayes.calibrator.clements import (
    batched_probe_intensity,
    build_clements_mesh,
    clements_unitary,
)
from pnn_bayes.calibrator.posterior.linearized_kalman import LinearizedKalman
from pnn_bayes.priors.modes import PriorMode, build_prior_spec
from pnn_bayes.tasks.mnist_classification import shrinkage_correction


def run_representative_calibration(seed: int = 1701) -> dict[str, float | int]:
    """Run one reproducible calibration window and return diagnostic metrics."""
    generator = torch.Generator().manual_seed(seed)
    mesh = build_clements_mesh(n_modes=4)

    designed = 0.3 * torch.randn(mesh.n_params, generator=generator)
    fabrication_std = torch.cat(
        [
            torch.full((mesh.n_mzi,), 0.035),
            torch.full((mesh.n_mzi,), 0.090),
        ]
    )
    prior = build_prior_spec(
        fabrication_std,
        mode=PriorMode.FABRICATION_SCALE,
        mean=designed,
    )

    deployed = designed + 0.6 * fabrication_std * torch.randn(
        mesh.n_params, generator=generator
    )
    probes = torch.rand((4, mesh.n_modes), generator=generator)
    probes = probes / probes.sum(dim=1, keepdim=True)
    readout_std = 1.0e-3

    def probe_forward(params: torch.Tensor) -> torch.Tensor:
        unitary = clements_unitary(mesh, params)
        return batched_probe_intensity(unitary, probes).reshape(-1)

    observed = probe_forward(deployed) + readout_std * torch.randn(
        probes.shape[0] * mesh.n_modes, generator=generator
    )
    estimator = LinearizedKalman(
        forward_model=probe_forward,
        prior_mean=prior.mean,
        prior_std=prior.std,
        obs_noise_fn=lambda prediction: torch.full_like(prediction, readout_std),
        iterations=5,
    )
    posterior = estimator.fit(observed, linearization_point=prior.mean)
    controlled, weights = shrinkage_correction(
        deployed,
        designed,
        posterior.mu_post,
        posterior.std_post_diag,
        prior.std,
    )

    held_out = torch.rand((16, mesh.n_modes), generator=generator)
    held_out = held_out / held_out.sum(dim=1, keepdim=True)

    def held_out_response(params: torch.Tensor) -> torch.Tensor:
        return batched_probe_intensity(clements_unitary(mesh, params), held_out)

    target = held_out_response(designed)
    mse_before = torch.mean((held_out_response(deployed) - target).pow(2))
    mse_after = torch.mean((held_out_response(controlled) - target).pow(2))

    return {
        "seed": seed,
        "n_modes": mesh.n_modes,
        "n_latent_parameters": mesh.n_params,
        "n_probe_inputs": probes.shape[0],
        "jacobian_rank": int(posterior.jac_rank or 0),
        "mean_control_weight": float(weights.mean().item()),
        "held_out_mse_before_control": float(mse_before.item()),
        "held_out_mse_after_control": float(mse_after.item()),
        "held_out_error_reduction_percent": float(
            100.0 * (1.0 - mse_after.item() / mse_before.item())
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    metrics = run_representative_calibration(seed=args.seed)
    if metrics["held_out_mse_after_control"] >= metrics["held_out_mse_before_control"]:
        raise RuntimeError("posterior control did not reduce held-out optical error")

    rendered = json.dumps(metrics, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

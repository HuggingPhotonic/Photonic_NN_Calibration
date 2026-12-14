#!/usr/bin/env python3
"""Small-scale mechanism demo: 4-month IBM PCM mean decay vs. selective refresh clock boundary.

Scope note
----------
This lightweight CPU script runs on a synthetic random 16->16->10 crossbar over
20 log-spaced intervals (scoring late-8 logit RMSE) so anyone can verify the
qualitative physics in <1 s. For the exact manuscript benchmark reported in
Fig. 8F and Table S47 (n = 24 independent realizations, 30 intervals, 2,000
Fashion-MNIST test images, 7-node physical time-weighted classification accuracy:
70.59% age-preserving selective [7.29% active writes] vs. 56.37% reset-clock
selective vs. 56.44% GDC), see the per-realization records and analysis scripts
in the Zenodo Review Archive.

Demonstrates the two core cross-substrate PCM mechanisms (Fig. 8D-F, Table S47):
  1. First-moment power-law prediction drives recovery across 20 s -> 10^7 s
     (~4 months) despite severe boundary underdetermination.
  2. Under IBM programming noise (sigma_prog), selective write-back
     (|delta_hat| > 1.5 sigma_prog) beats GDC with low write overhead ONLY when
     incremental trims preserve each cell's aged relaxation clock; melt-quench
     clock resets trigger rapid post-write decay that erases interval-averaged gain.

Usage:
    python examples/pcm_four_month_refresh.py
"""

from __future__ import annotations

import numpy as np
import torch

from porttrack import (
    PCMCrossbar,
    PCMDriftWorld,
    PCMLikeDevice,
    PCMSelectiveRefreshController,
    apply_gdc_rescaling,
    pcm_log_timestamps,
    propagate_prior,
    whitened_svd_ekf,
)


def run_pcm_refresh_mode(
    crossbar: PCMCrossbar,
    z_ref: torch.Tensor,
    probes: torch.Tensor,
    test_x: torch.Tensor,
    y_ref_probes: torch.Tensor,
    y_ref_test: torch.Tensor,
    mode: str,
    seed: int = 0,
) -> tuple[float, float]:
    times = pcm_log_timestamps(20.0, 1.0e7, n_windows=20)
    world = PCMDriftWorld(z_ref, crossbar.device_model, prog_noise=(mode != "ideal"), seed=seed)
    sigma_prog = torch.from_numpy(crossbar.device_model.sigma_prog(np.abs(z_ref.numpy()))).to(torch.float64)
    sel_ctrl = PCMSelectiveRefreshController(sigma_prog=sigma_prog, threshold_sigma=1.5)

    _, q0 = crossbar.build_physics_transition(z_ref, times[0], times[1])
    mu = z_ref.clone()
    sd = q0.clone()

    interval_rmses: list[float] = []
    write_fracs: list[float] = []

    for w in range(len(times) - 1):
        dt = float(times[w + 1] - times[w])
        # Mid-interval + end-interval sampling approximates physical time-weighted score
        z_mid = world.advance(0.5 * dt)
        z_end = world.advance(0.5 * dt)
        y_obs = crossbar.forward_probes(z_end, probes)

        if mode == "gdc":
            logits_mid = apply_gdc_rescaling(crossbar.forward_logits(z_mid, test_x), y_ref_probes, y_obs)
            logits_end = apply_gdc_rescaling(crossbar.forward_logits(z_end, test_x), y_ref_probes, y_obs)
            rmse = 0.5 * (
                float(torch.sqrt(torch.mean((logits_mid - y_ref_test).square())).item())
                + float(torch.sqrt(torch.mean((logits_end - y_ref_test).square())).item())
            )
            interval_rmses.append(rmse)
            write_fracs.append(0.0)
            continue

        a_phys, q_std = crossbar.build_physics_transition(z_ref, times[w], times[w + 1])
        mu_pred = a_phys * mu
        sd_pred = torch.sqrt((a_phys * sd).square() + q_std.square())
        y_pred = crossbar.forward_probes(mu_pred, probes)
        J = crossbar.jacobian(mu_pred, probes)
        post = whitened_svd_ekf(J, y_pred, y_obs, crossbar.adc_sigma, mu_pred, sd_pred)

        if mode == "ideal":
            u = z_ref - post.mean
            wfrac = world.apply_write(u, write_mode="ideal")
            w_var = None
        elif mode == "age_pres_selective":
            act = sel_ctrl.compute_action(post, z_ref, window=w)
            u = act.delta_u
            wfrac = world.apply_write(u, write_mode="age_preserving", write_mask=~act.frozen_mask)
            w_var = (~act.frozen_mask).to(torch.float64) * sigma_prog.square()
        elif mode == "reset_selective":
            act = sel_ctrl.compute_action(post, z_ref, window=w)
            u = act.delta_u
            wfrac = world.apply_write(u, write_mode="reset_clock", write_mask=~act.frozen_mask)
            w_var = (~act.frozen_mask).to(torch.float64) * sigma_prog.square()
        else:
            raise ValueError(mode)

        mu, sd = propagate_prior(post.mean, post.std, u, torch.zeros_like(q_std), write_var=w_var)
        # Score across interval (mid + post-write)
        logits_mid = crossbar.forward_logits(z_mid, test_x)
        logits_post = crossbar.forward_logits(world.signed_weights, test_x)
        rmse = 0.5 * (
            float(torch.sqrt(torch.mean((logits_mid - y_ref_test).square())).item())
            + float(torch.sqrt(torch.mean((logits_post - y_ref_test).square())).item())
        )
        interval_rmses.append(rmse)
        write_fracs.append(wfrac)

    return float(np.mean(interval_rmses[-8:])), 100.0 * float(np.mean(write_fracs))


def main() -> None:
    rng = torch.Generator(device="cpu").manual_seed(123)
    crossbar = PCMCrossbar(in_dim=16, hidden_dim=16, out_dim=10, adc_sigma=0.02, device_model=PCMLikeDevice())
    z_ref = (torch.randn(crossbar.state_dim, dtype=torch.float64, generator=rng) * 8.0).clamp(-22.0, 22.0)
    probes = torch.randn(12, 16, dtype=torch.float64, generator=rng)
    test_x = torch.randn(128, 16, dtype=torch.float64, generator=rng)
    y_ref_probes = crossbar.forward_probes(z_ref, probes)
    y_ref_test = crossbar.forward_logits(z_ref, test_x)

    print("=" * 80)
    print(" Mechanism Demo (synthetic crossbar, 20 intervals) — 4-Month IBM PCM Refresh")
    print(" (Full Fashion-MNIST n=24 7-node accuracy benchmark: Table S47 & Review Archive)")
    print("=" * 80)
    print(f"{'Strategy':<36s} {'Late-8 Interval RMSE':>22s} {'Mean Active Writes':>20s}")
    print("-" * 80)
    for label, mode in (
        ("Ideal full write-back", "ideal"),
        ("Age-preserving selective (1.5*sig)", "age_pres_selective"),
        ("Reset-clock selective (1.5*sig)", "reset_selective"),
        ("GDC (read-only scaling)", "gdc"),
    ):
        rmse, w_pct = run_pcm_refresh_mode(crossbar, z_ref, probes, test_x, y_ref_probes, y_ref_test, mode)
        print(f"{label:<36s} {rmse:>22.4f} {w_pct:>19.1f}%")


if __name__ == "__main__":
    main()

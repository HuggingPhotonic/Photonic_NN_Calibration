#!/usr/bin/env python3
"""Small-scale 8-mode mechanism demo: two-block EKF vs. scalar EKF vs. electronic readout refit.

Scope note
----------
This standalone CPU script demonstrates the physical mechanism on a compact
8-mode synthetic classification problem (d = 56) so it finishes in ~2 s on any
laptop. For the full 16-mode Fashion-MNIST benchmark (n = 24 fresh independent
drift realizations, 46 unlabeled probes or task images, Figure 2A and Table S2:
73.7% two-block EKF vs. 68.7% scalar EKF vs. 59.5% fixed task-image electronic
affine refit), use the full experiment drivers and per-realization records in the supporting
research data package.

Protocol fairness guarantee
---------------------------
Every arm (Uncalibrated, Electronic readout refit, Scalar EKF, Two-block EKF)
is scored on the IDENTICAL 5-node within-window Brownian bridge
``nodes = (0.0, 0.25, 0.50, 0.75, 1.0)`` with half-window update delay
``eta_lat = 0.50``:
  * Pre-update interval ``[0, 0.50]`` evaluated at midpoint ``tau = 0.25`` using
    the pre-update hardware state (optical arms) or previous-window readout head
    (electronic arm).
  * Post-update interval ``[0.50, 1.00]`` evaluated at midpoint ``tau = 0.75``
    using the updated hardware state (optical arms) or newly refitted readout
    head (electronic arm).

Usage:
    python examples/optical_two_block_vs_electronic.py
"""

from __future__ import annotations

import torch

from porttrack import (
    ClementsMesh,
    ExponentialRidgeReadoutRefit,
    PortTracker,
    build_photonic_fab_prior,
    random_optical_probes,
    sample_brownian_bridge,
    screen_probe_banks,
)


def main() -> None:
    seed = 7
    n_modes = 8
    n_probes = 16
    n_windows = 25
    eta_lat = 0.50
    bridge_nodes = (0.0, 0.25, 0.50, 0.75, 1.0)

    rng = torch.Generator(device="cpu").manual_seed(seed)
    mesh = ClementsMesh(n_modes=n_modes, sigma_read=0.02, shot_coeff=0.004)
    z_ref = 0.4 * torch.randn(mesh.state_dim, dtype=torch.float64, generator=rng)

    # Synthetic downstream linear readout head mapping N optical intensities -> 6 classes
    n_classes = 6
    W_head = torch.randn(n_modes, n_classes, dtype=torch.float64, generator=rng) * 0.6
    b_head = torch.zeros(n_classes, dtype=torch.float64)

    # Disjoint probe bank vs. rank-deficient (weak) probe bank for offline screening
    full_probes = random_optical_probes(n_probes, n_modes, seed=101)
    weak_base = random_optical_probes(2, n_modes, seed=202)
    coeffs = torch.randn(n_probes, 2, dtype=torch.float64, generator=rng)
    weak_probes = coeffs.to(torch.complex128) @ weak_base
    weak_probes = weak_probes / weak_probes.norm(dim=-1, keepdim=True)

    # Anisotropic thermal drift (r_Q = 19.04x: 5.25 mrad theta, 100 mrad phi)
    sigma_th, sigma_ph = 0.00525, 0.100
    step_std = torch.cat(
        [
            torch.full((mesh.n_mzi,), sigma_th, dtype=torch.float64),
            torch.full((mesh.n_mzi,), sigma_ph, dtype=torch.float64),
        ]
    )

    print("=" * 78)
    print(" Mechanism Demo (8-mode synthetic) — Optical Two-Block vs. Electronic Refit")
    print(" (Full 16-mode Fashion-MNIST n=24 benchmark: Figure 2A & Table S2)")
    print("=" * 78)

    # 1. Offline probe-bank screening (Figure 2D)
    ranked = screen_probe_banks(
        {
            "Full-rank phase bank": mesh.jacobian(z_ref, full_probes),
            "Rank-2 collapsed bank": mesh.jacobian(z_ref, weak_probes),
        },
        sigma_obs=0.02,
        step_var=step_std.square(),
    )
    print("Offline probe screening (1 - eta_{perp,SNR}):")
    for name, rep in ranked:
        print(f"  {name:<24s}: observed share = {rep.observed_share:.3f} (d_eff = {rep.d_eff:.1f}/{rep.state_dim})")

    # 2. Shared paired test inputs, calibration inputs, drift steps, bridges, and detector noise
    test_inputs = random_optical_probes(200, n_modes, seed=999)
    ref_logits = mesh.forward_intensities(z_ref, test_inputs) @ W_head + b_head
    ref_labels = ref_logits.argmax(dim=-1)

    task_cal_inputs = random_optical_probes(n_probes, n_modes, seed=555)
    ref_cal_logits = mesh.forward_intensities(z_ref, task_cal_inputs) @ W_head + b_head

    drift_inc = mesh.sample_drift_trajectory(n_windows, sigma_theta_step=sigma_th, sigma_phi_step=sigma_ph, seed=seed)
    bridges = [
        sample_brownian_bridge(step_std, drift_inc[w], nodes=bridge_nodes, seed=seed + 1000 + w)
        for w in range(n_windows)
    ]
    obs_noise = torch.randn(n_windows, n_probes * n_modes, dtype=torch.float64, generator=rng) * 0.02

    def score_head(z_state: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> float:
        pred = (mesh.forward_intensities(z_state, test_inputs) @ W + b).argmax(dim=-1)
        return float((pred == ref_labels).to(torch.float64).mean().item())

    # Unified 2-segment time-weighted evaluation (tau=0.25 pre-update, tau=0.75 post-update)
    def eval_optical_arm(mode: str | None) -> float:
        if mode is None:
            z_cur = z_ref.clone()
            accs = []
            for w in range(n_windows):
                B = bridges[w]
                acc_pre = score_head(z_cur + B[1], W_head, b_head)   # tau = 0.25
                acc_post = score_head(z_cur + B[3], W_head, b_head)  # tau = 0.75
                accs.append(eta_lat * acc_pre + (1.0 - eta_lat) * acc_post)
                z_cur = z_cur + B[4]
            return 100.0 * sum(accs[-10:]) / 10.0

        prior = build_photonic_fab_prior(
            mesh.n_mzi,
            z_ref=z_ref,
            sigma_theta_step=sigma_th,
            sigma_phi_step=sigma_ph,
            mode=mode,
        )
        tracker = PortTracker(mesh, prior, z_ref=z_ref)
        z_cur = z_ref.clone()
        accs = []
        for w in range(n_windows):
            B = bridges[w]
            # Sample probes at tau = 0
            y_obs = mesh.forward_probes(z_cur, full_probes) + obs_noise[w]
            rep = tracker.step(y_obs, full_probes)
            # Pre-update [0, 0.50]: evaluated at tau = 0.25 before write-back takes effect
            acc_pre = score_head(z_cur + B[1], W_head, b_head)
            # Post-update [0.50, 1.00]: actuator step u_w takes effect at tau = 0.50, evaluated at tau = 0.75
            acc_post = score_head(z_cur + B[3] + rep.action.delta_u, W_head, b_head)
            accs.append(eta_lat * acc_pre + (1.0 - eta_lat) * acc_post)
            z_cur = z_cur + B[4] + rep.action.delta_u
        return 100.0 * sum(accs[-10:]) / 10.0

    # Electronic readout refit under the IDENTICAL 2-segment time-weighted schedule
    refit = ExponentialRidgeReadoutRefit(
        n_modes,
        n_classes,
        ridge_alpha=0.5,
        forgetting_factor=0.85,
        init_weight=W_head,
        init_bias=b_head,
    )
    z_e = z_ref.clone()
    elec_accs = []
    for w in range(n_windows):
        B = bridges[w]
        # Pre-update [0, 0.50]: uses previous window's readout head at tau = 0.25
        acc_pre = score_head(z_e + B[1], refit.weight, refit.bias)
        # Update readout head from calibration readings sampled at tau = 0 (effective at tau = 0.50)
        cal_feat = mesh.forward_intensities(z_e, task_cal_inputs)
        refit.update(cal_feat, ref_cal_logits)
        # Post-update [0.50, 1.00]: uses newly refitted readout head at tau = 0.75
        acc_post = score_head(z_e + B[3], refit.weight, refit.bias)
        elec_accs.append(eta_lat * acc_pre + (1.0 - eta_lat) * acc_post)
        z_e = z_e + B[4]
    elec_late10 = 100.0 * sum(elec_accs[-10:]) / 10.0

    print("\nUnified late-10 time-weighted accuracy (19.04x anisotropy, eta_lat = 0.50):")
    print(f"  Uncalibrated                 : {eval_optical_arm(None):6.2f}%")
    print(f"  Electronic readout refit     : {elec_late10:6.2f}%")
    print(f"  Scalar (MM) EKF              : {eval_optical_arm('MM'):6.2f}%")
    print(f"  Two-block (FAB) EKF          : {eval_optical_arm('FAB'):6.2f}%")


if __name__ == "__main__":
    main()

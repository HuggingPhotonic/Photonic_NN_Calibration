#!/usr/bin/env python3
"""Compare two-block EKF, isotropic scalar EKF, and label-free electronic readout refitting.

Illustrates three findings from Fig. 5C and Fig. 8A-B:
  1. Under strong drift anisotropy (r_Q = 19.04x), a two-block prior shields
     slow splitting angles (theta) from fast phase noise (phi), beating an
     equal-RMS scalar EKF.
  2. Under half-window update delay (eta_lat = 0.50 via exact Brownian bridge),
     probe-driven physical write-back retains its advantage over label-free
     exponential-ridge electronic readout refitting.
  3. Offline probe screening via observed share (1 - eta_{perp,SNR}) separates
     well-conditioned full-rank phase probes from rank-deficient banks.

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

    # 1. Offline probe-bank screening (Fig. 8B)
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

    # 2. Paired evaluation stream + held-out test inputs
    test_inputs = random_optical_probes(200, n_modes, seed=999)
    ref_logits = mesh.forward_intensities(z_ref, test_inputs) @ W_head + b_head
    ref_labels = ref_logits.argmax(dim=-1)

    task_cal_inputs = random_optical_probes(n_probes, n_modes, seed=555)
    ref_cal_logits = mesh.forward_intensities(z_ref, task_cal_inputs) @ W_head + b_head

    drift_inc = mesh.sample_drift_trajectory(n_windows, sigma_theta_step=sigma_th, sigma_phi_step=sigma_ph, seed=seed)
    obs_noise = torch.randn(n_windows, n_probes * n_modes, dtype=torch.float64, generator=rng) * 0.02

    # Evaluate physical arms under half-window update delay (eta_lat = 0.50)
    def eval_delayed_optical(mode: str | None) -> float:
        if mode is None:
            z_cur = z_ref.clone()
            accs = []
            for w in range(n_windows):
                bridge = sample_brownian_bridge(step_std, drift_inc[w], nodes=(0.0, eta_lat, 1.0), seed=seed + w)
                z_mid = z_cur + bridge[1]
                z_cur = z_cur + bridge[2]
                pred = (mesh.forward_intensities(z_mid, test_inputs) @ W_head + b_head).argmax(dim=-1)
                accs.append(float((pred == ref_labels).to(torch.float64).mean().item()))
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
            bridge = sample_brownian_bridge(step_std, drift_inc[w], nodes=(0.0, eta_lat, 1.0), seed=seed + w)
            # Probe at tau = 0
            y_obs = mesh.forward_probes(z_cur, full_probes) + obs_noise[w]
            rep = tracker.step(y_obs, full_probes)
            # Pre-update half-window [0, eta_lat] uses uncorrected z_cur + bridge;
            # Post-update half-window [eta_lat, 1] applies action u_w at tau = eta_lat.
            z_pre = z_cur + bridge[1]
            z_post = z_cur + bridge[2] + rep.action.delta_u
            acc_pre = float(((mesh.forward_intensities(z_pre, test_inputs) @ W_head + b_head).argmax(-1) == ref_labels).to(torch.float64).mean().item())
            acc_post = float(((mesh.forward_intensities(z_post, test_inputs) @ W_head + b_head).argmax(-1) == ref_labels).to(torch.float64).mean().item())
            accs.append(eta_lat * acc_pre + (1.0 - eta_lat) * acc_post)
            z_cur = z_post
        return 100.0 * sum(accs[-10:]) / 10.0

    # Evaluate label-free electronic readout refit on unlabeled calibration inputs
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
        bridge = sample_brownian_bridge(step_std, drift_inc[w], nodes=(0.0, eta_lat, 1.0), seed=seed + w)
        cal_feat = mesh.forward_intensities(z_e, task_cal_inputs)
        refit.update(cal_feat, ref_cal_logits)
        z_mid = z_e + bridge[1]
        pred = refit.predict(mesh.forward_intensities(z_mid, test_inputs)).argmax(dim=-1)
        elec_accs.append(float((pred == ref_labels).to(torch.float64).mean().item()))
        z_e = z_e + bridge[2]
    elec_late10 = 100.0 * sum(elec_accs[-10:]) / 10.0

    print("\nLate-10 time-weighted accuracy under 19.04x anisotropy & eta_lat = 0.50:")
    print(f"  Uncalibrated                 : {eval_delayed_optical(None):6.2f}%")
    print(f"  Electronic readout refit     : {elec_late10:6.2f}%")
    print(f"  Scalar (MM) EKF              : {eval_delayed_optical('MM'):6.2f}%")
    print(f"  Two-block (FAB) EKF          : {eval_delayed_optical('FAB'):6.2f}%")


if __name__ == "__main__":
    main()

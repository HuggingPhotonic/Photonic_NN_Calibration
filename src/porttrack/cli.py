"""Command-line <5 s CPU demonstration script (`porttrack-demo`)."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from .architectures.clements import (
    ClementsMesh,
    random_optical_probes,
    unitary_fidelity,
)
from .core.observability import compute_observability
from .core.priors import build_photonic_fab_prior
from .tracker import PortTracker


def run_optical_demo(
    n_modes: int = 8,
    n_windows: int = 25,
    n_probes: int = 12,
    seed: int = 0,
    plot_path: Path | None = None,
) -> dict[str, dict[str, float]]:
    """Run the fast CPU Clements MZI port-tracking demonstration (<2 s on laptop CPU)."""
    t_start = time.perf_counter()
    rng = torch.Generator(device="cpu").manual_seed(seed + 1000)

    mesh = ClementsMesh(n_modes=n_modes, sigma_read=0.02, shot_coeff=0.0)
    z_ref = 0.4 * torch.randn(mesh.state_dim, dtype=torch.float64, generator=rng)
    U_ref = mesh.unitary(z_ref)
    probes = random_optical_probes(n_probes=n_probes, n_modes=n_modes, seed=seed + 2000)

    step_std = torch.cat(
        [
            torch.full((mesh.n_mzi,), 0.020, dtype=torch.float64),
            torch.full((mesh.n_mzi,), 0.100, dtype=torch.float64),
        ]
    )
    J_ref = mesh.jacobian(z_ref, probes)
    obs = compute_observability(J_ref, sigma_obs=0.02, step_var=step_std.square(), block_slices=mesh.block_slices)

    drift_inc = mesh.sample_drift_trajectory(n_windows, sigma_theta_step=0.020, sigma_phi_step=0.100, seed=seed + 3000)
    obs_noise = torch.randn(n_windows, n_probes * n_modes, dtype=torch.float64, generator=rng) * 0.02

    # Uncalibrated reference trajectory
    z_u = z_ref.clone()
    uncal_fids, uncal_th = [], []
    for w in range(n_windows):
        z_u = z_u + drift_inc[w]
        uncal_fids.append(unitary_fidelity(mesh.unitary(z_u), U_ref))
        uncal_th.append(float(torch.sqrt(torch.mean((z_u[: mesh.n_mzi] - z_ref[: mesh.n_mzi]).square())).item()))

    def metric_fn(z_cal: torch.Tensor, z_target: torch.Tensor) -> dict[str, float]:
        fid = unitary_fidelity(mesh.unitary(z_cal), U_ref)
        th_rms = float(torch.sqrt(torch.mean((z_cal[: mesh.n_mzi] - z_target[: mesh.n_mzi]).square())).item())
        return {"fidelity": fid, "theta_rms_rad": th_rms}

    print("=" * 80)
    print(" porttrack CPU Demo — Clements MZI Photonic Mesh (Physics-Informed Port Tracking)")
    print("=" * 80)
    print(f"Architecture  : {n_modes}-mode Clements MZI mesh (d = {mesh.state_dim}: {mesh.n_mzi} theta + {mesh.n_mzi} phi)")
    print(f"Probes        : K = {n_probes} unlabeled optical probes (D = {n_probes * n_modes} intensities)")
    print(f"FAB prior     : sigma_theta = 0.0953 rad, sigma_phi = pi/sqrt(3) = {math.pi/math.sqrt(3):.3f} rad (19.04x)")
    print(
        f"Observability : d_eff = {obs.d_eff:.1f}/{obs.state_dim}, "
        f"eta_{{perp,SNR}} = {obs.eta_perp_snr:.3f} "
        f"(theta: {obs.eta_blocks['theta']:.3f}, phi: {obs.eta_blocks['phi']:.3f})"
    )
    print("-" * 80)
    print(f"{'Method':<16} {'Final Fid.':>10} {'Late-10 Fid.':>13} {'theta RMS (mrad)':>17} {'CPU/win (ms)':>14}")
    print("-" * 80)

    out_summary: dict[str, dict[str, float]] = {
        "Uncalibrated": {
            "final_fidelity": uncal_fids[-1],
            "late10_fidelity": float(np.mean(uncal_fids[-10:])),
            "late10_theta_rms_mrad": 1000.0 * float(np.mean(uncal_th[-10:])),
            "median_cpu_ms": 0.0,
        }
    }
    print(
        f"{'Uncalibrated':<16} {out_summary['Uncalibrated']['final_fidelity']:>10.3f} "
        f"{out_summary['Uncalibrated']['late10_fidelity']:>13.3f} "
        f"{out_summary['Uncalibrated']['late10_theta_rms_mrad']:>17.1f} {'0.0':>14}"
    )

    trajectories: dict[str, list[float]] = {"Uncalibrated": uncal_fids}
    for mode in ("FAB", "MM", "WEAK"):
        prior = build_photonic_fab_prior(mesh.n_mzi, z_ref=z_ref, mode=mode)
        tracker = PortTracker(mesh, prior, z_ref=z_ref, solver="ekf")
        res = tracker.rollout(probes, drift_inc, obs_noise=obs_noise, metric_fn=metric_fn, seed=seed)
        trajectories[f"EKF {mode}"] = [s.metrics["fidelity"] for s in res.steps]
        out_summary[f"EKF {mode}"] = {
            "final_fidelity": res.summary["final_fidelity"],
            "late10_fidelity": res.summary["late10_fidelity"],
            "late10_theta_rms_mrad": 1000.0 * res.summary["late10_theta_rms_rad"],
            "median_cpu_ms": res.summary["median_cpu_ms"],
        }
        row = out_summary[f"EKF {mode}"]
        print(
            f"{'EKF ' + mode:<16} {row['final_fidelity']:>10.3f} {row['late10_fidelity']:>13.3f} "
            f"{row['late10_theta_rms_mrad']:>17.1f} {row['median_cpu_ms']:>14.2f}"
        )

    elapsed = time.perf_counter() - t_start
    print("-" * 80)
    print(f"Elapsed wall time: {elapsed:.2f} s  (reference interferometer phase correlation time tau ~ 1.77 s)")

    if plot_path is not None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ws = np.arange(n_windows)
        styles = {
            "Uncalibrated": ("--", "#767676"),
            "EKF FAB": ("-", "#0F4D92"),
            "EKF MM": ("-.", "#E69F00"),
            "EKF WEAK": (":", "#B64342"),
        }
        for label, vals in trajectories.items():
            ls, col = styles[label]
            ax.plot(ws, vals, ls=ls, color=col, lw=2.0, label=label)
        ax.set_xlabel("Deployment window $w$")
        ax.set_ylabel("Unitary fidelity")
        ax.set_ylim(0.0, 1.02)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=180)
        print(f"Saved trajectory plot to {plot_path.resolve()}")

    return out_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="porttrack-demo",
        description="Standalone <5 s CPU demonstration of physics-informed Bayesian port tracking.",
    )
    parser.add_argument(
        "--mode",
        choices=("optical", "all"),
        default="optical",
        help="Which demonstration mode to run (default: optical).",
    )
    parser.add_argument("--n-modes", type=int, default=8, help="Clements MZI mode count (default: 8).")
    parser.add_argument("--n-windows", type=int, default=25, help="Optical tracking windows (default: 25).")
    parser.add_argument("--n-probes", type=int, default=12, help="Unlabeled optical probes (default: 12).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--plot", type=Path, default=None, help="Optional PNG path for optical fidelity plot.")
    args = parser.parse_args(argv)

    run_optical_demo(
        n_modes=args.n_modes,
        n_windows=args.n_windows,
        n_probes=args.n_probes,
        seed=args.seed,
        plot_path=args.plot,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

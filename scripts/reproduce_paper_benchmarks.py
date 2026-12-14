#!/usr/bin/env python3
"""Unified CLI benchmark runner reproducing core Science Advances regimes on CPU.

Exports structured JSON summaries for:
  * ``optical``            : Clements MZI FAB vs MM vs WEAK vs Uncalibrated
  * ``pcm``                : 4-month IBM PCM PHYS vs Online a_hat vs Zero-mean vs GDC
  * ``proposition1``       : Exact verification of Proposition 1 excess control risk split
  * ``nis-freeze``         : Long-horizon NIS prediction-residual theta-freezing check

Usage:
    python scripts/reproduce_paper_benchmarks.py --suite all --out results_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from porttrack import (
    ClementsMesh,
    NISFreezeController,
    PortTracker,
    build_photonic_fab_prior,
    compute_excess_control_risk,
    random_optical_probes,
    unitary_fidelity,
)
from porttrack.cli import run_optical_demo, run_pcm_demo


def run_proposition1_check() -> dict[str, float]:
    """Verify Proposition 1 excess control risk decomposition on a coupled rank-1 probe."""
    J = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    sigma_obs = 0.25
    sig_th, sig_ph = 0.095, 1.814
    cov_true = torch.tensor([sig_th**2, sig_ph**2], dtype=torch.float64)
    rms2 = 0.5 * (sig_th**2 + sig_ph**2)
    cov_mm = torch.tensor([rms2, rms2], dtype=torch.float64)
    mu_true = torch.tensor([0.0, 0.3], dtype=torch.float64)
    mu_zero = torch.zeros(2, dtype=torch.float64)

    res = compute_excess_control_risk(J, sigma_obs, mu_true, cov_true, mu_zero, cov_mm)
    print("\nProposition 1 coupled-probe risk decomposition:")
    for k, v in res.items():
        print(f"  {k:<24s}: {v:.6f}")
    return res


def run_nis_freeze_check(seed: int = 0) -> dict[str, float]:
    """Verify label-free Schmidt-Kalman NIS theta-freezing triggers under curvature surge."""
    mesh = ClementsMesh(n_modes=6, sigma_read=0.02, shot_coeff=0.0)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    z_ref = 0.4 * torch.randn(mesh.state_dim, dtype=torch.float64, generator=rng)
    U_ref = mesh.unitary(z_ref)
    probes = random_optical_probes(10, 6, seed=seed + 5)

    # Filter assumes nominal 20/100 mrad drift while hardware experiences a strong curvature surge
    prior = build_photonic_fab_prior(mesh.n_mzi, z_ref=z_ref, sigma_theta_step=0.02, sigma_phi_step=0.10)
    drift = mesh.sample_drift_trajectory(40, sigma_theta_step=0.02, sigma_phi_step=0.10, seed=seed + 9)
    # Inject a persistent unmodeled phase/splitter disturbance starting at window 12
    drift[12:] = drift[12:] + mesh.sample_drift_trajectory(28, sigma_theta_step=0.12, sigma_phi_step=0.45, seed=seed + 99)

    ctrl = NISFreezeController(
        mesh.block_slices["theta"],
        nis_threshold=2.5,
        consecutive_limit=2,
        median_threshold=2.0,
        freeze_state_estimate=True,
    )
    tracker = PortTracker(mesh, prior, z_ref=z_ref, controller=ctrl)
    res = tracker.rollout(
        probes,
        drift,
        metric_fn=lambda z_c, _: {"fidelity": unitary_fidelity(mesh.unitary(z_c), U_ref)},
        seed=seed,
    )
    frozen_windows = [s.window for s in res.steps if s.action.trigger_reason is not None]
    out = {
        "final_fidelity": res.summary["final_fidelity"],
        "mean_nis": res.summary["mean_nis"],
        "first_freeze_window": float(frozen_windows[0]) if frozen_windows else -1.0,
        "frozen_windows": float(len(frozen_windows)),
    }
    print(f"\nSchmidt-Kalman NIS theta-freeze check (40 windows with window-12 drift surge): {out}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce core porttrack paper benchmarks on CPU.")
    parser.add_argument(
        "--suite",
        choices=("optical", "pcm", "proposition1", "nis-freeze", "all"),
        default="all",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    payload: dict[str, object] = {}
    if args.suite in ("optical", "all"):
        payload["optical"] = run_optical_demo(seed=args.seed)
    if args.suite in ("pcm", "all"):
        payload["pcm"] = run_pcm_demo(seed=args.seed)
    if args.suite in ("proposition1", "all"):
        payload["proposition1"] = run_proposition1_check()
    if args.suite in ("nis-freeze", "all"):
        payload["nis_freeze"] = run_nis_freeze_check(seed=args.seed)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote benchmark JSON summary to {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

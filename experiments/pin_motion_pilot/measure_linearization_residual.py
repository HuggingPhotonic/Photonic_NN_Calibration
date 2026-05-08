"""Measure linearization residual at canonical drift.

If linearized likelihood is well-specified, MLE should give:
    η_linear ≈ ||drift_in_V_probe||² / ||drift||²  ≈ 0.7 % (positive, tiny)

Empirical (cell A, D): η = -1.47, -3.85  ← NEGATIVE, large magnitude
This suggests non-linear residual r = h(z_drifted) - h(z_ref) - J·Δ is large.

This script computes:
    rel_residual = ||r|| / ||h(z_drifted) - h(z_ref)||
for canonical drift (ε=20, σ=0.01) at action=1, seed=10835.
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import torch

WORKTREE = Path("/Users/fans/code/.claude/worktrees/clean-methodology")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from src.tasks.generation.pin_motion_forward import (  # noqa
    build_pin_motion_spec, load_yan_motion_model,
    pin_motion_flat_forward, pin_motion_pack,
)
from experiments.pin_motion_pilot.stage1b_single_window import (  # noqa
    load_probe_batch, load_motion_aligned_probe_batch, sample_ar1_one_step,
)


def main():
    action = 1
    seed = 10835
    eps_scales = [1.0, 5.0, 10.0, 20.0]   # sweep
    sigma_d = 0.01
    rho_mzi, rho_nl = 0.9917, 0.9048
    probe_batch = 16

    print("[linearisation residual] loading model ...", flush=True)
    model = load_yan_motion_model(action_num=action, device="cpu")
    spec = build_pin_motion_spec(model)
    z_ref = pin_motion_pack(model, spec).to(torch.float64)
    n_z = z_ref.numel()
    print(f"[linearisation residual] n_z={n_z}", flush=True)

    # ε sweep — find the linear/nonlinear boundary
    print()
    print(f"{'ε':>6} {'probes':>15} {'||Δ||':>8} {'||h_d-h_r||':>11} {'||J·Δ||':>9} {'rel_res':>8} {'cos':>6}")
    print("-" * 80)
    for eps_scale in eps_scales:
        rng = np.random.default_rng(seed)
        z_drifted = sample_ar1_one_step(
            z_ref, n_mzi=spec.n_mzi,
            sigma_drift_mzi=sigma_d, sigma_drift_nl=sigma_d,
            rho_mzi=rho_mzi, rho_nl=rho_nl,
            eps_scale=eps_scale, rng=rng,
        ).to(torch.float64)
        delta = (z_drifted - z_ref).to(torch.float64)
        delta_norm = float(delta.norm())

        for label, probe_loader in [
            ("legacy", lambda: load_probe_batch(action, probe_batch, seed=10001)),
            ("motion_aligned", lambda: load_motion_aligned_probe_batch(
                action, probe_batch, seed=10001, frames=8, noise_sigma=0.1)),
        ]:
            x = probe_loader().to("cpu")
            with torch.no_grad():
                h_ref = pin_motion_flat_forward(model, z_ref, x, spec).to(torch.float64)
                h_drift = pin_motion_flat_forward(model, z_drifted, x, spec).to(torch.float64)
            true_diff = (h_drift - h_ref).flatten()
            true_diff_norm = float(true_diff.norm())

            from torch.autograd.functional import jvp as _jvp
            def fn(zz):
                return pin_motion_flat_forward(model, zz, x, spec).to(torch.float64).flatten()
            _, jvp_out = _jvp(fn, (z_ref.detach().clone().to(torch.float64),), (delta.to(torch.float64),))
            linear_diff = jvp_out
            linear_diff_norm = float(linear_diff.norm())

            residual = true_diff - linear_diff
            residual_norm = float(residual.norm())
            rel_residual = residual_norm / true_diff_norm if true_diff_norm > 0 else float("nan")
            cos_align = float((true_diff @ linear_diff) / (true_diff.norm() * linear_diff.norm() + 1e-30))

            print(f"{eps_scale:>6.1f} {label:>15} {delta_norm:>8.4f} {true_diff_norm:>11.4f} "
                  f"{linear_diff_norm:>9.4f} {rel_residual:>8.3f} {cos_align:>+6.3f}")

    print()
    print("Interpretation:")
    print("  rel_residual < 0.1: linear approx is good; MLE should recover drift in V_probe.")
    print("  rel_residual > 0.5: linearization breaks; VI on linearized likelihood fits noise.")
    print("  cos < 0.3: J·delta points in wrong direction → VI's MLE is at wrong location.")


if __name__ == "__main__":
    main()

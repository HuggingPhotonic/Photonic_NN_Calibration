"""Oracle-mu test: bypass VI entirely, hand the calibrator z_drifted directly.

If z_cal = z_ref + P_T(z_drifted - z_ref) recovers motion ≈ oracle, then VI is
the bottleneck (find z_drifted better). If z_cal is still bad even with
oracle-mu, the SHRINKAGE PROJECTOR P_T itself is the bottleneck.

This is the cleanest decoupling of the two failure modes.
"""
from __future__ import annotations
import sys, time
from pathlib import Path

import numpy as np
import torch

WORKTREE = Path("/Users/fans/code/.claude/worktrees/clean-methodology")
if str(WORKTREE) not in sys.path:
    sys.path.insert(0, str(WORKTREE))

from src.tasks.generation.pin_motion_calibrator import (  # noqa
    compute_pin_motion_task_basis,
)
from src.tasks.mnist_classification import (  # noqa  -- shrinkage lives here
    basis_aware_shrinkage_correction,
)
from src.tasks.generation.pin_motion_forward import (  # noqa
    build_pin_motion_spec, load_yan_motion_model,
    pin_motion_flat_forward, pin_motion_pack,
)
from experiments.pin_motion_pilot.stage1b_single_window import (  # noqa
    load_probe_batch, load_motion_aligned_probe_batch,
    sample_ar1_one_step,
)
# Driver uses the v2_full_metrics version of run_refinement_and_eval which
# returns key 'mpjpe_vs_gt'; single_window returns 'mpjpe'. Use the v2 one.
from experiments.pin_motion_pilot.stage1b_v2_full_metrics import (  # noqa
    run_refinement_and_eval,
)


def main():
    action = 1
    seed = 10835
    sigma_d = 0.01
    rho_mzi, rho_nl = 0.9917, 0.9048
    probe_batch = 16
    sigma_prior = 0.0953  # FAB prior

    print("[oracle-shrinkage] loading model ...", flush=True)
    model = load_yan_motion_model(action_num=action, device="cpu")
    spec = build_pin_motion_spec(model)
    z_ref = pin_motion_pack(model, spec).to(torch.float64)

    for eps_scale in [3.0, 20.0]:
        rng = np.random.default_rng(seed)
        z_drifted = sample_ar1_one_step(
            z_ref, n_mzi=spec.n_mzi,
            sigma_drift_mzi=sigma_d, sigma_drift_nl=sigma_d,
            rho_mzi=rho_mzi, rho_nl=rho_nl,
            eps_scale=eps_scale, rng=rng,
        ).to(torch.float64)
        delta = (z_drifted - z_ref)
        delta_norm = float(delta.norm())
        print(f"\n=== ε={eps_scale}, ||drift||={delta_norm:.4f} ===")

        # Probe set
        x = load_probe_batch(action, probe_batch, seed=10001).to("cpu")

        # Oracle mu: pretend VI gave us z_drifted exactly
        mu_oracle = z_drifted.detach().clone()
        post_std_oracle = torch.full_like(mu_oracle, sigma_prior * 0.8, dtype=torch.float64)

        # Compute P_T at z_drifted (the "perfect" task subspace)
        with torch.no_grad():
            val_target = pin_motion_flat_forward(
                model, z_ref, x, spec
            ).detach().to(torch.float64)
        P_T_oracle, _ = compute_pin_motion_task_basis(
            model=model, spec=spec, z_lin=mu_oracle,
            val_x=x, val_target=val_target,
            n_samples=int(x.shape[0]), tau=0.95,
        )
        prior_std = torch.full_like(z_ref, sigma_prior, dtype=torch.float64)
        z_cal_oracle_zero, _ = basis_aware_shrinkage_correction(
            z_true=z_drifted, z_ref=z_ref, z_hat=mu_oracle,
            post_std=post_std_oracle, effective_prior_std=prior_std,
            P_T=P_T_oracle, ortho_mode="zero",
        )
        z_cal_oracle_diag, _ = basis_aware_shrinkage_correction(
            z_true=z_drifted, z_ref=z_ref, z_hat=mu_oracle,
            post_std=post_std_oracle, effective_prior_std=prior_std,
            P_T=P_T_oracle, ortho_mode="diag",
        )
        # Identity shrinkage: z_cal = z_drifted + alpha*(z_ref - mu) with alpha=1
        # → z_cal = z_drifted + (z_ref - z_drifted) = z_ref → motion at z_ref = oracle
        z_cal_identity_alpha1 = z_ref.detach().clone()
        # Identity shrinkage with W_r damping: z_cal = z_drifted + W·(z_ref - mu)
        # where W = σ_pri²/(σ_pri²+σ_post²) per-dim. With σ_post=0.8σ_pri → W=0.61.
        w_diag = (sigma_prior**2) / (sigma_prior**2 + (sigma_prior*0.8)**2)
        z_cal_identity_w = z_drifted + w_diag * (z_ref - z_drifted)

        print(f"  ||μ_oracle − z_drifted|| = {float((mu_oracle-z_drifted).norm()):.4f}")
        print(f"  ||P_T·(z_drifted-z_ref)|| / ||z_drifted-z_ref|| = "
              f"{float((P_T_oracle.T @ (z_drifted-z_ref).to(P_T_oracle.dtype)).norm() / delta_norm):.4f}")
        print(f"  ||z_cal[basis,zero]   − z_drifted|| = {float((z_cal_oracle_zero-z_drifted).norm()):.4f}")
        print(f"  ||z_cal[basis,diag]   − z_drifted|| = {float((z_cal_oracle_diag-z_drifted).norm()):.4f}")
        print(f"  ||z_cal[id,α=1]       − z_drifted|| = {float((z_cal_identity_alpha1-z_drifted).norm()):.4f}")
        print(f"  ||z_cal[id,W={w_diag:.2f}] − z_drifted|| = {float((z_cal_identity_w-z_drifted).norm()):.4f}")

        # Motion eval — 4 cal variants + oracle + uncal
        print(f"  computing motion at z_ref / z_drifted / z_cal[*] ...", flush=True)
        t0 = time.time()
        ev_oracle = run_refinement_and_eval(
            model, z_ref, spec, action_num=action,
            iter_=3, length=200, frames=8, seed=seed, device="cpu",
        )
        ev_uncal = run_refinement_and_eval(
            model, z_drifted, spec, action_num=action,
            iter_=3, length=200, frames=8, seed=seed, device="cpu",
        )
        cal_variants = {
            "basis_zero": z_cal_oracle_zero,
            "basis_diag": z_cal_oracle_diag,
            "identity_α1": z_cal_identity_alpha1,
            "identity_W": z_cal_identity_w,
        }
        ev_cals = {
            name: run_refinement_and_eval(
                model, z_cal, spec, action_num=action,
                iter_=3, length=200, frames=8, seed=seed, device="cpu",
            )
            for name, z_cal in cal_variants.items()
        }
        print(f"  motion eval done ({time.time()-t0:.0f}s)")

        oracle_mpjpe = ev_oracle["mpjpe_vs_gt"]
        uncal_mpjpe = ev_uncal["mpjpe_vs_gt"]
        gap = uncal_mpjpe - oracle_mpjpe
        print(f"  MPJPE oracle = {oracle_mpjpe:.4f}, uncal = {uncal_mpjpe:.4f}, gap = {gap:.4f}")
        for name, ev_cal in ev_cals.items():
            cal_mpjpe = ev_cal["mpjpe_vs_gt"]
            rec = (uncal_mpjpe - cal_mpjpe) / gap if abs(gap) > 1e-9 else float("nan")
            mark = "✓ HELPS" if cal_mpjpe < uncal_mpjpe else "✗ hurts"
            print(f"    cal[{name:<12}] mpjpe={cal_mpjpe:.4f}  rec_frac={rec:+.3f}  {mark}")


if __name__ == "__main__":
    main()

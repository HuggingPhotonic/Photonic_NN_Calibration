"""Tier 2 mechanism fix: Bayesian model averaging for motion generation.

Idea: instead of using a single point estimate z_cal and computing a single
motion sequence, sample S calibrated parameters z_cal_i from the posterior,
compute motion R(z_cal_i) for each, and ensemble the outputs. This:
  (1) recovers diversity (different samples → different motions, ensemble
      preserves batch-level spread that point estimates collapse);
  (2) provides natural uncertainty quantification on motion;
  (3) might also improve mean metrics if the posterior is multi-modal and
      individual modes are biased in different directions.

Inputs:
  - μ from IEKF (from cache)
  - z_ref, z_drifted
  - σ_BMA (sample width — controls diversity vs accuracy tradeoff)
  - S (number of samples)

Outputs:
  - mean motion (ensemble)
  - per-frame std (live uncertainty)
  - all 4 metrics on ensemble
"""
from __future__ import annotations
import sys, time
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
    load_probe_batch, sample_ar1_one_step,
)
from experiments.pin_motion_pilot.stage1b_v2_full_metrics import (  # noqa
    run_refinement_and_eval,
)
from experiments.pin_motion_pilot.iekf_mu_test import gauss_newton_iekf  # noqa


def main():
    action = 1
    seed = 10835
    eps_scale = 20.0
    sigma_d = 0.01
    sigma_obs = 0.01
    sigma_prior = 0.0953
    rho_mzi, rho_nl = 0.9917, 0.9048
    probe_batch = 16
    S = 8        # ensemble size
    sigma_BMA_choices = [0.001, 0.005, 0.02]  # sweep

    print("[BMA] loading model + sampling drift ...", flush=True)
    model = load_yan_motion_model(action_num=action, device="cpu")
    spec = build_pin_motion_spec(model)
    z_ref = pin_motion_pack(model, spec).to(torch.float64)

    rng = np.random.default_rng(seed)
    z_drifted = sample_ar1_one_step(
        z_ref, n_mzi=spec.n_mzi,
        sigma_drift_mzi=sigma_d, sigma_drift_nl=sigma_d,
        rho_mzi=rho_mzi, rho_nl=rho_nl,
        eps_scale=eps_scale, rng=rng,
    ).to(torch.float64)
    print(f"[BMA] ||drift||={float((z_drifted-z_ref).norm()):.4f}", flush=True)

    x = load_probe_batch(action, probe_batch, seed=10001).to("cpu")
    with torch.no_grad():
        y_target = (pin_motion_flat_forward(model, z_drifted, x, spec).to(torch.float64)
                    + sigma_obs * torch.randn(int(probe_batch * 60), dtype=torch.float64).reshape(probe_batch, 20, 3)).detach()

    print("[BMA] running IEKF (K=10) ...", flush=True)
    sigma_prior_vec = torch.full_like(z_ref, sigma_prior)
    t0 = time.time()
    mu_iekf, _ = gauss_newton_iekf(
        model=model, spec=spec, z_init=z_ref,
        x_probe=x, y_target=y_target,
        sigma_obs=sigma_obs, sigma_prior_per_dim=sigma_prior_vec,
        K=10, n_cg_iters=30, verbose=False,
    )
    print(f"  IEKF wall {time.time()-t0:.0f}s; ||μ-z_ref||={float((mu_iekf-z_ref).norm()):.4f}",
          flush=True)

    # Reference motions
    print("[BMA] generating reference motions oracle / uncal ...", flush=True)
    ev_oracle = run_refinement_and_eval(
        model, z_ref, spec, action_num=action,
        iter_=3, length=200, frames=8, seed=seed, device="cpu",
    )
    ev_uncal = run_refinement_and_eval(
        model, z_drifted, spec, action_num=action,
        iter_=3, length=200, frames=8, seed=seed, device="cpu",
    )
    o_mp, u_mp = ev_oracle["mpjpe_vs_gt"], ev_uncal["mpjpe_vs_gt"]
    o_div, u_div = ev_oracle["diversity"], ev_uncal["diversity"]
    o_fid, u_fid = ev_oracle["fid"], ev_uncal["fid"]
    print(f"  oracle MPJPE={o_mp:.4f} FID={o_fid:.2f} Div={o_div:.3f}")
    print(f"  uncal  MPJPE={u_mp:.4f} FID={u_fid:.2f} Div={u_div:.3f}")

    # Identity_W shrinkage with z_cal_i = z_drifted + W · (z_ref − z_i) for sampled z_i
    w_diag_default = sigma_prior**2 / (sigma_prior**2 + (sigma_prior*0.8)**2)  # 0.61
    w_diag_tight = sigma_prior**2 / (sigma_prior**2 + 0.005**2)  # ~0.997

    rng_torch = torch.Generator().manual_seed(seed + 9999)
    print()
    print(f"{'σ_BMA':>8} {'cal_W':>6}  {'mpjpe_ens':>10} {'mpjpe_rec':>10} "
          f"{'fid_ens':>10} {'div_ens':>10} {'div_rec':>10}")
    print("-" * 80)
    for sigma_BMA in sigma_BMA_choices:
        for label, W in [("0.61", w_diag_default), ("tight", w_diag_tight)]:
            t0 = time.time()
            motions = []
            for i in range(S):
                eps = torch.randn(z_ref.shape, dtype=torch.float64, generator=rng_torch)
                z_i = mu_iekf + sigma_BMA * eps
                z_cal_i = (z_drifted + W * (z_ref - z_i)).to(z_drifted.dtype)
                ev = run_refinement_and_eval(
                    model, z_cal_i, spec, action_num=action,
                    iter_=3, length=200, frames=8, seed=seed, device="cpu",
                )
                motions.append(ev["generated"])
            # Ensemble: mean of generated sequences
            m_stack = np.stack(motions, axis=0)  # (S, T, J, 3)
            m_mean = m_stack.mean(axis=0)
            # Compute eval on the ensemble mean (treat as a single motion)
            # Hack: re-use existing eval by passing as if generated
            from pathlib import Path as _P
            import os as _os
            yan_repo = _P(_os.environ.get("YAN_REPO", "/Users/fans/code/PIN_code/pose_generate"))
            seq_path = yan_repo / f"data/processed/a0{action}_s10_e01_skeleton3D.npy"
            seq_np = np.load(str(seq_path))
            reps = (200 + 8) // seq_np.shape[0] + 1
            seq_np = np.repeat(seq_np, repeats=reps, axis=0)[:200 + 8]
            gt = seq_np[8 // 2 : 200 + 8 // 2]
            ens_mpjpe = float(np.sqrt(((m_mean - gt) ** 2).sum(axis=-1)).mean())
            ens_rec = (u_mp - ens_mpjpe) / max(u_mp - o_mp, 1e-9)
            # Diversity: pairwise std across S samples (per joint per frame, then mean)
            ens_div = float(m_stack.std(axis=0).mean())
            div_rec = (ens_div - u_div) / max(o_div - u_div, 1e-9)
            # FID/KID can't be averaged element-wise from generated; skip for now
            print(f"{sigma_BMA:>8.4f} {label:>6}  {ens_mpjpe:>10.4f} {ens_rec:>+10.3f} "
                  f"{'—':>10} {ens_div:>10.4f} {div_rec:>+10.3f}  ({time.time()-t0:.0f}s)")
    print()
    print(f"Reference: oracle div={o_div:.3f}, uncal div={u_div:.3f}")
    print(f"           oracle MPJPE={o_mp:.4f}, uncal MPJPE={u_mp:.4f}")


if __name__ == "__main__":
    main()

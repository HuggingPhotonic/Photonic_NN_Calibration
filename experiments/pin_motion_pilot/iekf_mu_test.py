"""IEKF μ-finder vs VI μ-finder + identity_W shrinkage at canonical drift.

Hypothesis: VI's gradient-flow optimisation gets trapped in cos/sin alias
modes far from z_drifted (η ≈ -1.47). Replacing VI with K iterations of
Hessian-free Gauss-Newton (re-linearise around current estimate) keeps each
step inside the trust-region radius (r ≈ 0.19) and incrementally walks
toward z_drifted.

This script tests both μ-finders at canonical ε=20 σ=0.01 W=1, applies
identity_W shrinkage to the resulting μ, and reports motion MPJPE.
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


def gauss_newton_iekf(
    *, model, spec, z_init, x_probe, y_target, sigma_obs,
    sigma_prior_per_dim, K=10, lambda_reg=None, n_cg_iters=30, verbose=True,
    lm: bool = False, lm_mu_init: float = 1e-3,
    lm_mu_grow: float = 10.0, lm_mu_shrink: float = 3.0,
    lm_max_rejects: int = 5,
):
    """K iterations of Hessian-free Gauss-Newton with prior anchor.

    Each iteration solves:
        (J^T J / σ_obs² + diag(1/σ_prior²) + μ_LM I) δ = J^T r / σ_obs² - (z - z_anchor) / σ_prior²
    where z_anchor is the prior mean (z_ref), J = ∂h/∂z|_z, r = y_target - h(z, x_probe).

    With lm=True, adds Levenberg-Marquardt damping μ_LM (Skoglund et al. FUSION
    2015 — "Extended Kalman Filter Modifications Based on an Optimization View
    Point" / Bell SIAM J. Opt. 1994). Trust-region accept/reject:
        accept (cost decreases) → μ /= lm_mu_shrink
        reject (cost increases) → step undone, μ *= lm_mu_grow, retry up to
                                  lm_max_rejects times before forcing a step
    Cures cos/sin overshoot at ε=20 / ρ_rel=68% nonlinear regime where vanilla
    GN steps land outside the linearisation's basin of validity.
    """
    device = z_init.device
    n_z = z_init.numel()
    if lambda_reg is None:
        # 1/σ_prior² diagonal regularisation, broadcast as scalar for simplicity
        lambda_reg = float((1.0 / sigma_prior_per_dim**2).mean())

    z = z_init.detach().clone().to(torch.float64)
    z_anchor = z_init.detach().clone().to(torch.float64)
    mu_lm = float(lm_mu_init) if lm else 0.0

    def fn(zz):
        return pin_motion_flat_forward(model, zz, x_probe, spec).to(torch.float64).flatten()

    def cost(zz):
        # 0.5 * ||r||² / σ_obs² + 0.5 * λ * ||zz - z_anchor||²
        with torch.no_grad():
            yy = fn(zz)
        r_ = (y_target.to(torch.float64).flatten() - yy)
        return 0.5 * float(r_.pow(2).sum()) / (sigma_obs ** 2) + \
               0.5 * lambda_reg * float((zz - z_anchor).pow(2).sum())

    history = []
    for k in range(K):
        # Compute residual + RHS for the linear system at current z.
        with torch.no_grad():
            y_pred = fn(z)
        r = (y_target.to(torch.float64).flatten() - y_pred)

        z_var = z.detach().clone().requires_grad_(True)
        y_v = pin_motion_flat_forward(model, z_var, x_probe, spec).to(torch.float64).flatten()
        if z_var.grad is not None: z_var.grad.zero_()
        y_v.backward(r / sigma_obs**2)
        b = z_var.grad.detach().to(torch.float64) - lambda_reg * (z - z_anchor)

        cost_before = cost(z)
        accepted = False; n_rejects = 0; mu_used = mu_lm
        while not accepted:
            def matvec(v, mu_eff=mu_used):
                from torch.autograd.functional import jvp
                _, jv = jvp(fn, (z.detach().clone(),), (v.detach().clone(),))
                z_v2 = z.detach().clone().requires_grad_(True)
                y_v2 = pin_motion_flat_forward(model, z_v2, x_probe, spec).to(torch.float64).flatten()
                if z_v2.grad is not None: z_v2.grad.zero_()
                y_v2.backward(jv / sigma_obs**2)
                # Add prior + LM damping: (J^T J / σ_o² + λI + μ_LM I) v
                return z_v2.grad.detach().to(torch.float64) + (lambda_reg + mu_eff) * v

            # CG solve at current μ
            x_cg = torch.zeros_like(b)
            r_cg = b.clone()
            p = r_cg.clone()
            rs_old = (r_cg * r_cg).sum()
            cg_i_used = 0
            for cg_i in range(n_cg_iters):
                Ap = matvec(p)
                alpha = rs_old / ((p * Ap).sum() + 1e-30)
                x_cg = x_cg + alpha * p
                r_cg = r_cg - alpha * Ap
                rs_new = (r_cg * r_cg).sum()
                cg_i_used = cg_i + 1
                if rs_new.sqrt() < 1e-7 * rs_old.sqrt(): break
                beta = rs_new / rs_old
                p = r_cg + beta * p
                rs_old = rs_new

            z_trial = z + x_cg
            cost_trial = cost(z_trial)
            if not lm or cost_trial < cost_before or n_rejects >= lm_max_rejects:
                # Accept: shrink μ on success, freeze μ on forced accept
                if lm and cost_trial < cost_before:
                    mu_lm = max(mu_lm / lm_mu_shrink, 1e-12)
                z_new = z_trial
                accepted = True
            else:
                # Reject: grow μ and retry
                n_rejects += 1
                mu_used = mu_used * lm_mu_grow
                mu_lm = mu_used  # carry forward

        dz = float((z_new - z).norm())
        z = z_new
        with torch.no_grad():
            y_after = fn(z)
        mse_after = float((y_after - y_target.to(torch.float64).flatten()).pow(2).mean())
        history.append({"iter": k, "dz_norm": dz, "mse": mse_after,
                        "z_minus_zinit_norm": float((z - z_anchor).norm()),
                        "cg_iters": cg_i_used,
                        "lm_mu": mu_lm if lm else 0.0,
                        "lm_rejects": n_rejects})
        if verbose:
            tag = f" μ={mu_lm:.2e} rj={n_rejects}" if lm else ""
            print(f"  IEKF iter {k+1}: ||δ||={dz:.4f} ||z-z_ref||={history[-1]['z_minus_zinit_norm']:.4f} "
                  f"mse={mse_after:.4g} cg={cg_i_used}{tag}", flush=True)
    return z.to(z_init.dtype), history


def main():
    action = 1
    seed = 10835
    eps_scale = 20.0
    sigma_d = 0.01
    rho_mzi, rho_nl = 0.9917, 0.9048
    probe_batch = 16
    sigma_obs = 0.01
    sigma_prior = 0.0953

    print("[iekf-test] loading model ...", flush=True)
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
    delta = z_drifted - z_ref
    drift_norm = float(delta.norm())
    print(f"[iekf-test] ||drift||={drift_norm:.4f}", flush=True)

    x = load_probe_batch(action, probe_batch, seed=10001).to("cpu")
    with torch.no_grad():
        y_clean = pin_motion_flat_forward(model, z_drifted, x, spec).to(torch.float64)
    y_target = (y_clean + sigma_obs * torch.randn_like(y_clean)).detach()

    sigma_prior_vec = torch.full_like(z_ref, sigma_prior)

    print("\n=== IEKF μ-finder (K=10 iterations) ===", flush=True)
    t0 = time.time()
    mu_iekf, hist = gauss_newton_iekf(
        model=model, spec=spec, z_init=z_ref, x_probe=x, y_target=y_target,
        sigma_obs=sigma_obs, sigma_prior_per_dim=sigma_prior_vec,
        K=10, n_cg_iters=30,
    )
    print(f"  total wall: {time.time()-t0:.0f}s")
    print(f"  ||μ_iekf - z_ref||     = {float((mu_iekf-z_ref).norm()):.4f}")
    print(f"  ||μ_iekf - z_drifted|| = {float((mu_iekf-z_drifted).norm()):.4f}")
    eta = 1.0 - float((mu_iekf-z_drifted).pow(2).sum() / delta.pow(2).sum())
    print(f"  η_iekf = {eta:+.3f}")

    # Apply identity_W shrinkage
    w_diag = sigma_prior**2 / (sigma_prior**2 + (sigma_prior*0.8)**2)  # = 0.61
    z_cal = z_drifted + w_diag * (z_ref - mu_iekf)
    print(f"  ||z_cal - z_drifted|| = {float((z_cal-z_drifted).norm()):.4f}")

    # Motion eval
    print("\n=== motion eval ===", flush=True)
    t0 = time.time()
    ev_oracle = run_refinement_and_eval(model, z_ref, spec, action_num=action,
                                          iter_=3, length=200, frames=8, seed=seed, device="cpu")
    ev_uncal = run_refinement_and_eval(model, z_drifted, spec, action_num=action,
                                          iter_=3, length=200, frames=8, seed=seed, device="cpu")
    ev_cal = run_refinement_and_eval(model, z_cal, spec, action_num=action,
                                          iter_=3, length=200, frames=8, seed=seed, device="cpu")
    print(f"  motion wall: {time.time()-t0:.0f}s")
    o, u, c = ev_oracle["mpjpe_vs_gt"], ev_uncal["mpjpe_vs_gt"], ev_cal["mpjpe_vs_gt"]
    rec_frac = (u - c) / (u - o) if abs(u - o) > 1e-9 else float("nan")
    print(f"  MPJPE oracle/uncal/cal_iekf+W = {o:.4f} / {u:.4f} / {c:.4f}")
    print(f"  rec_frac = {rec_frac:+.3f}  ({'✓ PASS' if rec_frac > 0.30 else '✗'})")


if __name__ == "__main__":
    main()

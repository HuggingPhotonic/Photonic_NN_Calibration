"""§2.5 closed-loop best result + wave-content diagnostic.

Re-runs closed_loop μ-finder + identity_W_tight at canonical ε=20 W=1,
saves cal motion to cache, compares joint 12 trajectory to oracle/uncal.
"""
from __future__ import annotations
import sys, time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "experiments/pin_motion_pilot"
for p in (str(ROOT), str(PILOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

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
from experiments.pin_motion_pilot.closed_loop_mu_finder import (  # noqa
    closed_loop_mu_finder, differentiable_refinement_short,
)


def main():
    action = 1
    seed = 10835
    eps_scale = 20.0
    sigma_d = 0.01
    sigma_obs = 0.01
    sigma_prior = 0.0953
    sigma_q_tight = 0.005
    sigma_motion = 0.05
    rho_mzi, rho_nl = 0.9917, 0.9048
    probe_batch = 16

    out_path = ROOT / "experiments/figures/pin_motion_section25_closed_loop_best.png"
    cache_path = ROOT / "experiments/figures/_cache/closed_loop_best.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if not cache_path.exists():
        print("[viz] loading model + computing motion ...", flush=True)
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
        print(f"  ||drift||={float(delta.norm()):.4f}", flush=True)

        x = load_probe_batch(action, probe_batch, seed=10001).to("cpu")
        with torch.no_grad():
            y_clean = pin_motion_flat_forward(model, z_drifted, x, spec).to(torch.float64)
        y_target = (y_clean + sigma_obs * torch.randn_like(y_clean)).detach()

        # Observe deployed device's motion (precompute y_motion_obs)
        print("  observing motion at z_drifted (reduced L=30 iter=1) ...", flush=True)
        with torch.no_grad():
            y_motion_obs = differentiable_refinement_short(
                model, z_drifted, spec, action_num=action,
                refine_length=30, refine_iter=1, refine_frames=8,
                seed=seed, device="cpu",
            )

        sigma_prior_vec = torch.full_like(z_ref, sigma_prior)
        print("  closed-loop μ-finder K=30 ...", flush=True)
        t0 = time.time()
        mu_cl, _ = closed_loop_mu_finder(
            model=model, spec=spec, z_init=z_ref,
            x_probe=x, y_probe=y_target,
            y_motion_obs=y_motion_obs.detach(),
            sigma_obs=sigma_obs, sigma_motion=sigma_motion,
            sigma_prior_per_dim=sigma_prior_vec,
            action_num=action, motion_seed=seed,
            refine_length=30, refine_iter=1, refine_frames=8,
            lambda_motion=1.0,
            K=30, lr=5e-3, verbose=False,
        )
        print(f"  closed-loop wall {time.time()-t0:.0f}s; ||μ-z_ref||={float((mu_cl-z_ref).norm()):.3f}",
              flush=True)

        # identity_W_tight shrinkage
        w_diag = sigma_prior**2 / (sigma_prior**2 + sigma_q_tight**2)
        z_cal = (z_drifted + w_diag * (z_ref - mu_cl)).to(torch.float64)
        print(f"  W={w_diag:.4f}; ||z_cal-z_ref||={float((z_cal-z_ref).norm()):.4f}; "
              f"||z_cal-z_drifted||={float((z_cal-z_drifted).norm()):.4f}", flush=True)

        print("  running full motion eval (length=200, iter=3) ...", flush=True)
        t0 = time.time()
        ev_oracle = run_refinement_and_eval(model, z_ref, spec, action_num=action,
                                              iter_=3, length=200, frames=8, seed=seed, device="cpu")
        ev_uncal = run_refinement_and_eval(model, z_drifted, spec, action_num=action,
                                              iter_=3, length=200, frames=8, seed=seed, device="cpu")
        ev_cal = run_refinement_and_eval(model, z_cal, spec, action_num=action,
                                              iter_=3, length=200, frames=8, seed=seed, device="cpu")
        print(f"  motion wall {time.time()-t0:.0f}s", flush=True)

        from pathlib import Path as _P
        import os as _os
        yan_repo = _P(_os.environ.get("YAN_REPO", "/Users/fans/code/PIN_code/pose_generate"))
        seq_path = yan_repo / f"data/processed/a0{action}_s10_e01_skeleton3D.npy"
        seq_np = np.load(str(seq_path))
        reps = (200 + 8) // seq_np.shape[0] + 1
        seq_np = np.repeat(seq_np, repeats=reps, axis=0)[:200 + 8]
        gt = seq_np[8 // 2 : 200 + 8 // 2]

        np.savez(cache_path,
                 oracle=ev_oracle["generated"], uncal=ev_uncal["generated"], cal=ev_cal["generated"], gt=gt,
                 oracle_mpjpe=ev_oracle["mpjpe_vs_gt"], uncal_mpjpe=ev_uncal["mpjpe_vs_gt"], cal_mpjpe=ev_cal["mpjpe_vs_gt"],
                 oracle_fid=ev_oracle["fid"], uncal_fid=ev_uncal["fid"], cal_fid=ev_cal["fid"],
                 oracle_kid=ev_oracle["kid_mean"], uncal_kid=ev_uncal["kid_mean"], cal_kid=ev_cal["kid_mean"],
                 oracle_div=ev_oracle["diversity"], uncal_div=ev_uncal["diversity"], cal_div=ev_cal["diversity"],
                 mu_dz_ref=float((mu_cl-z_ref).norm()),
                 drift_norm=float(delta.norm()),
                 cal_dz_drift=float((z_cal-z_drifted).norm()),
                 cal_dz_ref=float((z_cal-z_ref).norm()),
                 W=float(w_diag),
                 )
        print(f"  cached → {cache_path}", flush=True)
    else:
        print(f"[viz] loading cached {cache_path}")

    cache = np.load(cache_path)
    oracle = cache["oracle"]; uncal = cache["uncal"]; cal = cache["cal"]
    oc = oracle - oracle[:, 0:1, :]
    uc = uncal - uncal[:, 0:1, :]
    cc = cal - cal[:, 0:1, :]

    # Print joint 12 (waving hand) trajectory comparison
    print("\nJoint 12 (R hand) Y trajectory (key frames):")
    print(f"  {'frame':>5} {'oracle':>8} {'uncal':>8} {'cal':>8}")
    for t in [0, 50, 96, 150, 199]:
        print(f"  {t:>5} {oc[t,12,1]:>+8.4f} {uc[t,12,1]:>+8.4f} {cc[t,12,1]:>+8.4f}")

    # Figure: joint 12 trajectory + summary metrics
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    t = np.arange(oracle.shape[0])
    axes[0].plot(t, oc[:, 12, 1], color="tab:green", lw=2.5, label="oracle (z_ref)")
    axes[0].plot(t, uc[:, 12, 1], color="tab:gray", lw=2.0, label="uncal")
    axes[0].plot(t, cc[:, 12, 1], color="tab:blue", lw=2.0,
                  label="cal (closed-loop + idW_tight)")
    axes[0].axhline(0, color="black", lw=0.7, alpha=0.5)
    head_y = oc[:, 19, 1].mean()
    axes[0].axhline(head_y, color="cyan", ls="--", lw=1.0, alpha=0.6,
                    label=f"head height ({head_y:+.3f})")
    axes[0].set_xlabel("frame t")
    axes[0].set_ylabel("joint 12 (R hand) Y position (m)")
    axes[0].set_title("Joint 12 trajectory — wave content recovery test")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    metrics = ["MPJPE", "FID", "KID×100", "Diversity"]
    o_vals = [float(cache["oracle_mpjpe"]), float(cache["oracle_fid"]),
              float(cache["oracle_kid"])*100, float(cache["oracle_div"])]
    u_vals = [float(cache["uncal_mpjpe"]), float(cache["uncal_fid"]),
              float(cache["uncal_kid"])*100, float(cache["uncal_div"])]
    c_vals = [float(cache["cal_mpjpe"]), float(cache["cal_fid"]),
              float(cache["cal_kid"])*100, float(cache["cal_div"])]
    x_idx = np.arange(len(metrics)); width = 0.27
    axes[1].bar(x_idx - width, o_vals, width, color="tab:green", label="oracle")
    axes[1].bar(x_idx, u_vals, width, color="tab:gray", alpha=0.7, label="uncal")
    axes[1].bar(x_idx + width, c_vals, width, color="tab:blue", alpha=0.85, label="cal")
    for i, (o_, u_, c_) in enumerate(zip(o_vals, u_vals, c_vals)):
        axes[1].text(i - width, o_, f"{o_:.2g}", ha="center", va="bottom", fontsize=7)
        axes[1].text(i, u_, f"{u_:.2g}", ha="center", va="bottom", fontsize=7)
        axes[1].text(i + width, c_, f"{c_:.2g}", ha="center", va="bottom", fontsize=7)
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(metrics)
    axes[1].set_title("4 motion-quality metrics")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3, axis="y")
    axes[1].set_axisbelow(True)

    o_mp, u_mp, c_mp = o_vals[0], u_vals[0], c_vals[0]
    rec = (u_mp - c_mp) / max(u_mp - o_mp, 1e-9)
    fig.suptitle(
        f"§2.5 closed-loop sensor-fusion μ-finder + identity_W_tight (W={float(cache['W']):.3f}, ε=20)\n"
        f"single-seed result: mpjpe_rec={rec:+.3f}, FID_cal={c_vals[1]:.2f} (oracle {o_vals[1]:.2f}, uncal {u_vals[1]:.2f})\n"
        f"Joint 12 oracle peak Y={oc[:,12,1].max():+.3f},  cal peak Y={cc[:,12,1].max():+.3f}",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"wrote: {out_path}")


if __name__ == "__main__":
    main()

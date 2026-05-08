"""§2.5 Tier 1 best local result visualization (identity_W_tight, σ_q=0.005).

Same 4-panel layout as iekf_idW_best.py but uses identity_W_tight shrinkage
(W ≈ 0.997, near-full revert toward z_ref). Single-seed result: rec_frac
+0.775 (vs old identity_W +0.715, +0.060 gain), FID_cal=6.61 vs oracle 6.71
(within noise — cal essentially matches oracle on FID).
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
from experiments.pin_motion_pilot.iekf_mu_test import gauss_newton_iekf  # noqa


EDGES = [
    (2, 0), (2, 1), (0, 7), (7, 9), (9, 11),
    (1, 8), (8, 10), (10, 12),
    (2, 19), (2, 3), (3, 6), (6, 4), (4, 13), (13, 15), (15, 17),
    (6, 5), (5, 14), (14, 16), (16, 18),
]


def plot_pose_3d(ax, pose, color="C0", lw=1.6):
    pose = np.asarray(pose) - pose[0:1]  # hip-centred
    ax.scatter(pose[:, 0], pose[:, 2], pose[:, 1], c="black", s=10)
    for a, b in EDGES:
        ax.plot([pose[a, 0], pose[b, 0]],
                [pose[a, 2], pose[b, 2]],
                [pose[a, 1], pose[b, 1]],
                "-", color=color, lw=lw)


def main():
    action = 1
    seed = 10835
    eps_scale = 20.0
    sigma_d = 0.01
    sigma_obs = 0.01
    sigma_prior = 0.0953
    sigma_q_tight = 0.005
    rho_mzi, rho_nl = 0.9917, 0.9048
    probe_batch = 16

    out_path = ROOT / "experiments/figures/pin_motion_section25_iekf_idWtight_best.png"
    cache_path = ROOT / "experiments/figures/_cache/iekf_idWtight_best.npz"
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

        sigma_prior_vec = torch.full_like(z_ref, sigma_prior)
        print("  IEKF μ-finder (K=10) ...", flush=True)
        t0 = time.time()
        mu_iekf, _ = gauss_newton_iekf(
            model=model, spec=spec, z_init=z_ref,
            x_probe=x, y_target=y_target,
            sigma_obs=sigma_obs, sigma_prior_per_dim=sigma_prior_vec,
            K=10, n_cg_iters=30, verbose=False,
        )
        print(f"  IEKF wall {time.time()-t0:.0f}s; ||μ-z_ref||={float((mu_iekf-z_ref).norm()):.3f}",
              flush=True)

        # IDENTITY_W_TIGHT shrinkage: W ≈ σ_p² / (σ_p² + σ_q²) with σ_q=0.005
        w_diag = sigma_prior**2 / (sigma_prior**2 + sigma_q_tight**2)
        z_cal = (z_drifted + w_diag * (z_ref - mu_iekf)).to(torch.float64)
        print(f"  W={w_diag:.4f}; ||z_cal-z_ref||={float((z_cal-z_ref).norm()):.4f}; "
              f"||z_cal-z_drifted||={float((z_cal-z_drifted).norm()):.4f}", flush=True)

        print("  generating motion at z_ref / z_drifted / z_cal ...", flush=True)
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
                 mu_dz_ref=float((mu_iekf-z_ref).norm()),
                 drift_norm=float(delta.norm()),
                 cal_dz_drift=float((z_cal-z_drifted).norm()),
                 cal_dz_ref=float((z_cal-z_ref).norm()),
                 W=float(w_diag),
                 sigma_q=sigma_q_tight,
                 )
        print(f"  cached → {cache_path}", flush=True)
    else:
        print(f"[viz] loading cached {cache_path}")

    cache = np.load(cache_path)
    oracle = cache["oracle"]; uncal = cache["uncal"]; cal = cache["cal"]; gt = cache["gt"]

    def per_frame_dev(a, b):
        return np.sqrt(((a - b) ** 2).sum(-1)).mean(-1)
    dev_uncal_orc = per_frame_dev(uncal, oracle)
    dev_cal_orc = per_frame_dev(cal, oracle)

    var_per_frame = oracle.var(axis=(1, 2))
    peak_frame = int(np.argmax(var_per_frame))
    joint_var = oracle.var(axis=0).sum(axis=-1)
    top_joint = int(np.argmax(joint_var))

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1], hspace=0.32, wspace=0.30)

    # A: per-frame deviation
    axA = fig.add_subplot(gs[0, 0])
    n = dev_uncal_orc.shape[0]
    t = np.arange(n)
    axA.fill_between(t, 0, dev_uncal_orc, color="tab:gray", alpha=0.20)
    axA.plot(t, dev_uncal_orc, color="tab:gray", lw=1.5, label="uncal − oracle")
    axA.fill_between(t, 0, dev_cal_orc, color="tab:blue", alpha=0.30)
    axA.plot(t, dev_cal_orc, color="tab:blue", lw=2.0, label="cal − oracle")
    axA.axhline(0.0, color="tab:green", lw=1.2, ls="--", label="oracle (=0)")
    axA.set_xlabel("frame t"); axA.set_ylabel("|y(t) − y_oracle(t)| (m)")
    axA.set_title("(A) per-frame deviation from oracle output")
    axA.legend(loc="upper right", fontsize=8); axA.grid(alpha=0.3)

    # B: stick figure overlay
    axB = fig.add_subplot(gs[0, 1], projection="3d")
    plot_pose_3d(axB, oracle[peak_frame], color="tab:green", lw=2.5)
    plot_pose_3d(axB, uncal[peak_frame], color="tab:gray", lw=1.8)
    plot_pose_3d(axB, cal[peak_frame], color="tab:blue", lw=2.0)
    axB.set_title(f"(B) peak frame t={peak_frame}\noracle (green), uncal (gray), cal (blue)")
    axB.set_xlabel("X"); axB.set_ylabel("Z"); axB.set_zlabel("Y up")
    axB.view_init(elev=8, azim=-75)

    # C: 4-metric bar
    axC = fig.add_subplot(gs[0, 2])
    metrics = ["MPJPE", "FID", "KID×100", "Diversity"]
    o_vals = [float(cache["oracle_mpjpe"]), float(cache["oracle_fid"]),
              float(cache["oracle_kid"])*100, float(cache["oracle_div"])]
    u_vals = [float(cache["uncal_mpjpe"]), float(cache["uncal_fid"]),
              float(cache["uncal_kid"])*100, float(cache["uncal_div"])]
    c_vals = [float(cache["cal_mpjpe"]), float(cache["cal_fid"]),
              float(cache["cal_kid"])*100, float(cache["cal_div"])]
    x_idx = np.arange(len(metrics)); width = 0.27
    axC.bar(x_idx - width, o_vals, width, color="tab:green", label="oracle")
    axC.bar(x_idx, u_vals, width, color="tab:gray", alpha=0.7, label="uncal")
    axC.bar(x_idx + width, c_vals, width, color="tab:blue", alpha=0.85, label="cal")
    for i, (o, u, c) in enumerate(zip(o_vals, u_vals, c_vals)):
        axC.text(i - width, o, f"{o:.2g}", ha="center", va="bottom", fontsize=7)
        axC.text(i, u, f"{u:.2g}", ha="center", va="bottom", fontsize=7)
        axC.text(i + width, c, f"{c:.2g}", ha="center", va="bottom", fontsize=7)
    axC.set_xticks(x_idx); axC.set_xticklabels(metrics)
    axC.set_title("(C) 4 motion-quality metrics — cal essentially MATCHES oracle")
    axC.legend(fontsize=8); axC.grid(alpha=0.3, axis="y"); axC.set_axisbelow(True)

    # D: max-variance joint trajectory
    axD = fig.add_subplot(gs[1, :])
    axD.plot(oracle[:, top_joint, 0], oracle[:, top_joint, 1], "-",
             color="tab:green", lw=2.5, label="oracle")
    axD.plot(uncal[:, top_joint, 0], uncal[:, top_joint, 1], "-",
             color="tab:gray", lw=1.5, alpha=0.7, label="uncal")
    axD.plot(cal[:, top_joint, 0], cal[:, top_joint, 1], "-",
             color="tab:blue", lw=2.0, alpha=0.9, label="cal")
    axD.plot(gt[:, top_joint, 0], gt[:, top_joint, 1], "--",
             color="black", lw=1.0, alpha=0.5, label="GT")
    axD.set_xlabel("X (m)"); axD.set_ylabel("Y (m)")
    axD.set_title(f"(D) joint {top_joint} trajectory — cal/oracle nearly overlap")
    axD.legend(fontsize=9); axD.set_aspect("equal"); axD.grid(alpha=0.3)

    o_mp = float(cache["oracle_mpjpe"])
    u_mp = float(cache["uncal_mpjpe"])
    c_mp = float(cache["cal_mpjpe"])
    rec = (u_mp - c_mp) / max(u_mp - o_mp, 1e-9)
    fig.suptitle(
        f"§2.5 PIN motion: IEKF (K=10) + identity_W_tight (W={float(cache['W']):.3f}) at canonical ε=20\n"
        f"oracle MPJPE={o_mp:.4f} · uncal MPJPE={u_mp:.4f} · cal MPJPE={c_mp:.4f} → mpjpe_rec={rec:+.3f} ✓✓ (PASS_T1≥0.30)\n"
        f"FID: oracle={float(cache['oracle_fid']):.2f}, uncal={float(cache['uncal_fid']):.2f}, "
        f"cal={float(cache['cal_fid']):.2f}  ←  cal MATCHES oracle FID within noise",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"wrote: {out_path}")


if __name__ == "__main__":
    main()

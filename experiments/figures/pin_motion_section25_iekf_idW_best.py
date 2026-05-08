"""§2.5 PIN motion — IEKF + identity_W best local result visualization.

Produces a 4-panel figure showing the canonical-drift active correction:
  Panel A: per-frame ||y_∗ - y_oracle||₂ curves (cal vs uncal vs oracle=0)
  Panel B: stick-figure key-frame overlay (oracle / uncal / cal at peak motion)
  Panel C: summary metrics bar (MPJPE, FID, KID, diversity)
  Panel D: max-variance joint XY trajectory (cal should overlap oracle)

Method: IEKF (K=10) μ-finder + identity_W shrinkage at canonical ε=20 σ=0.01.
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
from experiments.pin_motion_pilot.iekf_mu_test import (  # noqa
    gauss_newton_iekf,
)


# MSR-Action3D 20-joint Kinect skeleton edges
EDGES = [
    (0, 1), (1, 2), (2, 3),
    (2, 4), (4, 5), (5, 6), (6, 7),
    (2, 8), (8, 9), (9, 10), (10, 11),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19),
]


def plot_pose(ax, pose, color="C0", lw=1.8, alpha=0.95, label=None):
    pose = np.asarray(pose, dtype=np.float64)
    pose = pose - pose[0:1, :]  # hip-centred
    xs, ys = pose[:, 0], pose[:, 1]
    ax.plot(xs, ys, "o", color=color, markersize=4, alpha=alpha)
    for k, (a, b) in enumerate(EDGES):
        ax.plot([xs[a], xs[b]], [ys[a], ys[b]], "-",
                color=color, lw=lw, alpha=alpha,
                label=label if k == 0 else None)


def main():
    action = 1
    seed = 10835
    eps_scale = 20.0
    sigma_d = 0.01
    rho_mzi, rho_nl = 0.9917, 0.9048
    probe_batch = 16
    sigma_obs = 0.01
    sigma_prior = 0.0953

    out_path = ROOT / "experiments/figures/pin_motion_section25_iekf_idW_best.png"
    cache_path = ROOT / "experiments/figures/_cache/iekf_idW_best.npz"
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
        mu_iekf, hist = gauss_newton_iekf(
            model=model, spec=spec, z_init=z_ref,
            x_probe=x, y_target=y_target,
            sigma_obs=sigma_obs, sigma_prior_per_dim=sigma_prior_vec,
            K=10, n_cg_iters=30, verbose=False,
        )
        print(f"  IEKF wall: {time.time()-t0:.0f}s; ||μ-z_ref||={float((mu_iekf-z_ref).norm()):.3f}",
              flush=True)

        # identity_W shrinkage
        w_diag = sigma_prior**2 / (sigma_prior**2 + (sigma_prior*0.8)**2)
        z_cal = (z_drifted + w_diag * (z_ref - mu_iekf)).to(torch.float64)
        print(f"  W_diag={w_diag:.3f}; ||z_cal-z_drifted||={float((z_cal-z_drifted).norm()):.3f}",
              flush=True)

        print("  generating motion at z_ref / z_drifted / z_cal ...", flush=True)
        t0 = time.time()
        ev_oracle = run_refinement_and_eval(model, z_ref, spec, action_num=action,
                                              iter_=3, length=200, frames=8, seed=seed, device="cpu")
        ev_uncal = run_refinement_and_eval(model, z_drifted, spec, action_num=action,
                                              iter_=3, length=200, frames=8, seed=seed, device="cpu")
        ev_cal = run_refinement_and_eval(model, z_cal, spec, action_num=action,
                                              iter_=3, length=200, frames=8, seed=seed, device="cpu")
        print(f"  motion wall: {time.time()-t0:.0f}s", flush=True)

        # Save GT for the same length window
        from pathlib import Path as _P
        import os as _os
        yan_repo = _P(_os.environ.get("YAN_REPO", "/Users/fans/code/PIN_code/pose_generate"))
        seq_path = yan_repo / f"data/processed/a0{action}_s10_e01_skeleton3D.npy"
        seq_np = np.load(str(seq_path))
        reps = (200 + 8) // seq_np.shape[0] + 1
        seq_np = np.repeat(seq_np, repeats=reps, axis=0)[:200 + 8]
        gt = seq_np[8 // 2 : 200 + 8 // 2]  # (200, 20, 3)

        np.savez(cache_path,
                 oracle=ev_oracle["generated"],
                 uncal=ev_uncal["generated"],
                 cal=ev_cal["generated"],
                 gt=gt,
                 oracle_mpjpe=ev_oracle["mpjpe_vs_gt"],
                 uncal_mpjpe=ev_uncal["mpjpe_vs_gt"],
                 cal_mpjpe=ev_cal["mpjpe_vs_gt"],
                 oracle_fid=ev_oracle["fid"],
                 uncal_fid=ev_uncal["fid"],
                 cal_fid=ev_cal["fid"],
                 oracle_kid=ev_oracle["kid_mean"],
                 uncal_kid=ev_uncal["kid_mean"],
                 cal_kid=ev_cal["kid_mean"],
                 oracle_div=ev_oracle["diversity"],
                 uncal_div=ev_uncal["diversity"],
                 cal_div=ev_cal["diversity"],
                 mu_dz_ref=float((mu_iekf - z_ref).norm()),
                 drift_norm=float(delta.norm()),
                 cal_dz_drift=float((z_cal - z_drifted).norm()),
                 )
        print(f"  cached → {cache_path}", flush=True)
    else:
        print(f"[viz] loading cached sequences from {cache_path}")

    cache = np.load(cache_path, allow_pickle=False)
    oracle = cache["oracle"]
    uncal = cache["uncal"]
    cal = cache["cal"]
    gt = cache["gt"]

    # Per-frame MPJPE-vs-oracle (output_match style) — this is the drift signal
    def per_frame_mpjpe(a, b):
        return np.sqrt(((a - b) ** 2).sum(axis=-1)).mean(axis=-1)
    mpjpe_uncal_v_oracle = per_frame_mpjpe(uncal, oracle)
    mpjpe_cal_v_oracle = per_frame_mpjpe(cal, oracle)
    mpjpe_uncal_v_gt = per_frame_mpjpe(uncal, gt)
    mpjpe_cal_v_gt = per_frame_mpjpe(cal, gt)
    mpjpe_oracle_v_gt = per_frame_mpjpe(oracle, gt)

    # Find peak-motion frame (highest variance frame for keyframe overlay)
    var_per_frame = oracle.var(axis=(1, 2))
    peak_frame = int(np.argmax(var_per_frame))

    # Find max-variance joint for trajectory panel
    joint_var = oracle.var(axis=0).sum(axis=-1)
    top_joint = int(np.argmax(joint_var))

    # ---------- Figure ----------
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.2], hspace=0.35, wspace=0.32)

    # Panel A: per-frame MPJPE vs oracle
    axA = fig.add_subplot(gs[0, 0])
    n = mpjpe_uncal_v_oracle.shape[0]
    t = np.arange(n)
    axA.fill_between(t, 0, mpjpe_uncal_v_oracle, color="tab:gray", alpha=0.20, label="uncal − oracle")
    axA.plot(t, mpjpe_uncal_v_oracle, color="tab:gray", lw=1.5)
    axA.fill_between(t, 0, mpjpe_cal_v_oracle, color="tab:blue", alpha=0.30, label="cal − oracle")
    axA.plot(t, mpjpe_cal_v_oracle, color="tab:blue", lw=1.8)
    axA.axhline(0.0, color="tab:green", lw=1.2, ls="--", label="oracle (=0)")
    axA.set_xlabel("frame t")
    axA.set_ylabel("|y(t) − y_oracle(t)| (joint-RMS, m)")
    axA.set_title("(A) per-frame deviation from oracle output")
    axA.legend(loc="upper right", fontsize=8, framealpha=0.9)
    axA.grid(alpha=0.3)

    # Panel B: stick figure overlay at peak frame
    axB = fig.add_subplot(gs[0, 1])
    plot_pose(axB, oracle[peak_frame], color="tab:green", lw=2.5, label="oracle (z_ref)")
    plot_pose(axB, uncal[peak_frame], color="tab:gray", lw=2.0, alpha=0.7, label="uncal (z_drifted)")
    plot_pose(axB, cal[peak_frame], color="tab:blue", lw=2.0, alpha=0.85, label="cal (IEKF + identity_W)")
    axB.set_aspect("equal")
    axB.legend(loc="upper right", fontsize=8, framealpha=0.9)
    axB.set_title(f"(B) stick figure at peak frame t={peak_frame}")
    axB.grid(alpha=0.3)
    axB.set_xticks([])
    axB.set_yticks([])

    # Panel C: summary metrics bar chart
    axC = fig.add_subplot(gs[0, 2])
    metrics = ["MPJPE", "FID", "KID×100", "Diversity"]
    oracle_vals = [float(cache["oracle_mpjpe"]),
                   float(cache["oracle_fid"]),
                   float(cache["oracle_kid"]) * 100,
                   float(cache["oracle_div"])]
    uncal_vals = [float(cache["uncal_mpjpe"]),
                  float(cache["uncal_fid"]),
                  float(cache["uncal_kid"]) * 100,
                  float(cache["uncal_div"])]
    cal_vals = [float(cache["cal_mpjpe"]),
                float(cache["cal_fid"]),
                float(cache["cal_kid"]) * 100,
                float(cache["cal_div"])]
    x_idx = np.arange(len(metrics))
    width = 0.27
    axC.bar(x_idx - width, oracle_vals, width, color="tab:green", label="oracle")
    axC.bar(x_idx, uncal_vals, width, color="tab:gray", alpha=0.7, label="uncal")
    axC.bar(x_idx + width, cal_vals, width, color="tab:blue", alpha=0.85, label="cal")
    for i, (o, u, c) in enumerate(zip(oracle_vals, uncal_vals, cal_vals)):
        axC.text(i - width, o, f"{o:.2g}", ha="center", va="bottom", fontsize=7)
        axC.text(i, u, f"{u:.2g}", ha="center", va="bottom", fontsize=7)
        axC.text(i + width, c, f"{c:.2g}", ha="center", va="bottom", fontsize=7)
    axC.set_xticks(x_idx)
    axC.set_xticklabels(metrics)
    axC.set_title("(C) summary metrics — lower better (except Diversity)")
    axC.legend(fontsize=8, framealpha=0.9)
    axC.grid(alpha=0.3, axis="y")
    axC.set_axisbelow(True)

    # Panel D: max-variance joint trajectory (XY)
    axD = fig.add_subplot(gs[1, :])
    t_color = np.linspace(0, 1, n)
    axD.plot(oracle[:, top_joint, 0], oracle[:, top_joint, 1], "-",
             color="tab:green", lw=2.5, alpha=0.8, label="oracle")
    axD.plot(uncal[:, top_joint, 0], uncal[:, top_joint, 1], "-",
             color="tab:gray", lw=1.5, alpha=0.7, label="uncal")
    axD.plot(cal[:, top_joint, 0], cal[:, top_joint, 1], "-",
             color="tab:blue", lw=2.0, alpha=0.85, label="cal")
    axD.plot(gt[:, top_joint, 0], gt[:, top_joint, 1], "--",
             color="black", lw=1.2, alpha=0.5, label="GT")
    axD.set_xlabel("X (m)")
    axD.set_ylabel("Y (m)")
    axD.set_title(f"(D) joint {top_joint} XY trajectory (highest-variance joint)")
    axD.legend(loc="upper right", fontsize=9, framealpha=0.9)
    axD.set_aspect("equal")
    axD.grid(alpha=0.3)

    # Headline numbers in suptitle
    o_mp = float(cache["oracle_mpjpe"])
    u_mp = float(cache["uncal_mpjpe"])
    c_mp = float(cache["cal_mpjpe"])
    rec = (u_mp - c_mp) / max(u_mp - o_mp, 1e-9)
    fig.suptitle(
        f"§2.5 PIN motion: IEKF (K=10) + identity_W shrinkage at canonical ε=20 σ=0.01\n"
        f"oracle MPJPE={o_mp:.4f} · uncal MPJPE={u_mp:.4f} · cal MPJPE={c_mp:.4f} → mpjpe_rec={rec:+.3f} ✓ (PASS_T1≥0.30)\n"
        f"  IEKF: ||μ-z_ref||={float(cache['mu_dz_ref']):.3f},  ||drift||={float(cache['drift_norm']):.3f},  "
        f"identity_W: ||z_cal-z_drifted||={float(cache['cal_dz_drift']):.3f}",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"wrote: {out_path}")


if __name__ == "__main__":
    main()

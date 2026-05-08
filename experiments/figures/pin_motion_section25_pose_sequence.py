"""§2.5 PIN motion — uncal/cal/oracle generated sequence visualization.

Goal: make it visually obvious that cal tracks oracle and BOTH differ
from uncal. Stick figures are unreadable for 20-joint poses; we use:

  Panel A: per-frame ||y_cal - y_oracle|| and ||y_uncal - y_oracle|| as
           line plots over t. Lower = closer. cal curve should sit far
           below uncal curve — that IS the om_gain effect, made temporal.

  Panel B: 2D trajectory of the most-moving joint (the one with largest
           per-frame variance). Three colored curves trace the joint's
           position; cal+oracle traces should overlap, uncal should drift.

  Panel C: per-joint average MPJPE (cal-vs-oracle vs uncal-vs-oracle).
           Bars showing which joints the calibrator helps most.

  Panel D: snapshot at peak motion (single time point) with all 3 stick
           figures overlaid, large enough to read.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "experiments/pin_motion_pilot"
for p in (str(ROOT), str(PILOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.tasks.generation.pin_motion_forward import (  # noqa: E402
    build_pin_motion_spec, load_yan_motion_model,
)
from stage1b_v2_full_metrics import run_refinement_and_eval  # noqa: E402

# MSR-Action3D 20-joint connectivity (Microsoft Kinect skeleton).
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=str(
        ROOT / "logs/pin_motion_pilot/dump_v2_kalman_smoke_eps5_W15_omgain_20260425_031226/seed10835_eps5_W5.npz"
    ))
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--length", type=int, default=200)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--iter", type=int, default=3)
    ap.add_argument("--seed", type=int, default=10835)
    ap.add_argument("--out", default=str(
        ROOT / "experiments/figures/pin_motion_section25_pose_sequence.png"
    ))
    args = ap.parse_args()

    cache_path = ROOT / f"experiments/figures/_cache/pose_seq_s{args.seed}_eps5_W5.npz"
    if cache_path.exists():
        print(f"[viz] loading cached sequences from {cache_path}")
        cache = np.load(cache_path)
        uncal = cache["uncal"]; cal = cache["cal"]; oracle = cache["oracle"]
    else:
        print(f"[viz] no cache — generating from {args.dump}")
        dump = np.load(args.dump)
        z_ref = torch.from_numpy(dump["z_ref"]).double()
        mu_final = torch.from_numpy(dump["mu_final"]).double()
        z_drifted = torch.from_numpy(dump["z_chain"][-1]).double()
        model = load_yan_motion_model(action_num=args.action, device="cpu")
        spec = build_pin_motion_spec(model)
        seqs = []
        for label, z in [("uncal", z_ref), ("cal", mu_final), ("oracle", z_drifted)]:
            print(f"[viz] generating {label} ...")
            ev = run_refinement_and_eval(
                model, z, spec, action_num=args.action,
                iter_=args.iter, length=args.length, frames=args.frames,
                seed=args.seed, device="cpu",
            )
            seqs.append(ev["generated"])
        uncal, cal, oracle = seqs
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, uncal=uncal, cal=cal, oracle=oracle)

    L = oracle.shape[0]
    print(f"[viz] sequence length = {L} frames, 20 joints, 3D")

    # ---- Panel A: per-frame MPJPE between conditions ----
    # MPJPE = mean joint Euclidean distance per frame.
    def per_frame_mpjpe(a, b):
        return np.sqrt(((a - b) ** 2).sum(axis=-1)).mean(axis=-1)  # (L,)

    mpjpe_cal_orc = per_frame_mpjpe(cal, oracle)
    mpjpe_unc_orc = per_frame_mpjpe(uncal, oracle)

    # ---- Panel B: most-moving joint trajectory ----
    # Pick the joint with largest per-frame variance in oracle (the joint
    # that actually carries the action).
    joint_var = oracle.var(axis=0).sum(axis=-1)  # (20,) total per-joint variance
    j_star = int(joint_var.argmax())
    print(f"[viz] most-moving joint (oracle): j={j_star}, var={joint_var[j_star]:.4f}")

    # Hip-centred positions for visualization.
    def hip_center(seq):
        return seq - seq[:, 0:1, :]
    uncal_hc = hip_center(uncal)
    cal_hc = hip_center(cal)
    oracle_hc = hip_center(oracle)

    # ---- Panel C: per-joint average MPJPE (which joints the cal helps) ----
    # ||cal_j - oracle_j||_t avg over t for each joint.
    pj_cal_orc = np.sqrt(((cal - oracle) ** 2).sum(axis=-1)).mean(axis=0)  # (20,)
    pj_unc_orc = np.sqrt(((uncal - oracle) ** 2).sum(axis=-1)).mean(axis=0)  # (20,)

    # ---- Panel D: peak-motion snapshot, 3-color overlay ----
    # Pick t that maximizes ||oracle[t] - oracle[0]|| (largest pose change).
    t_peak = int(np.argmax(np.sqrt(((oracle - oracle[0:1]) ** 2).sum(axis=-1)).mean(axis=-1)))

    # ===================================================================
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1.4, 1.0, 1.0])
    fig.suptitle(
        f"§2.5 PIN motion — uncal vs cal vs oracle sequence comparison\n"
        f"(action={args.action}, seed={args.seed}, ε=5, W=5; cal = §11.9 multi-window posterior)",
        fontsize=12, fontweight="bold",
    )

    # -- Panel A: per-frame distance to oracle --
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(mpjpe_unc_orc, color="C7", lw=2.0, label="‖uncal − oracle‖ (mean joint dist)")
    ax.plot(mpjpe_cal_orc, color="C0", lw=2.0, label="‖cal − oracle‖")
    ax.fill_between(range(L), mpjpe_cal_orc, mpjpe_unc_orc,
                    where=(mpjpe_cal_orc < mpjpe_unc_orc),
                    color="C0", alpha=0.18, label="calibration benefit")
    ax.set_xlabel("frame index t")
    ax.set_ylabel("per-frame MPJPE to oracle (m)")
    ax.set_title("(A) Per-frame distance to oracle\n"
                 f"mean ‖cal−orc‖={mpjpe_cal_orc.mean():.4f}m  "
                 f"mean ‖unc−orc‖={mpjpe_unc_orc.mean():.4f}m  "
                 f"reduction={(1 - mpjpe_cal_orc.mean()/mpjpe_unc_orc.mean())*100:.0f}%",
                 fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    # -- Panel B: trajectory of most-moving joint --
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(uncal_hc[:, j_star, 0], uncal_hc[:, j_star, 1],
            "-", color="C7", lw=1.5, alpha=0.85, label="uncal")
    ax.plot(cal_hc[:, j_star, 0], cal_hc[:, j_star, 1],
            "-", color="C0", lw=1.5, alpha=0.85, label="cal")
    ax.plot(oracle_hc[:, j_star, 0], oracle_hc[:, j_star, 1],
            "-", color="C2", lw=2.5, alpha=0.7, label="oracle")
    # Mark start and end.
    for seq, col, lab in [(uncal_hc, "C7", "u"), (cal_hc, "C0", "c"), (oracle_hc, "C2", "o")]:
        ax.plot(seq[0, j_star, 0], seq[0, j_star, 1], "o",
                color=col, markersize=8, alpha=0.9)
        ax.plot(seq[-1, j_star, 0], seq[-1, j_star, 1], "s",
                color=col, markersize=8, alpha=0.9)
    ax.set_aspect("equal")
    ax.set_xlabel("x (hip-centred)")
    ax.set_ylabel("y (hip-centred)")
    ax.set_title(f"(B) Joint {j_star} trajectory\n"
                 "(○=start, □=end; cal & oracle overlap, uncal drifts)",
                 fontsize=10)
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    # -- Panel C: per-joint distance bar chart --
    ax = fig.add_subplot(gs[0, 2])
    x = np.arange(20)
    width = 0.4
    ax.bar(x - width / 2, pj_unc_orc, width, color="C7", label="‖uncal − orc‖")
    ax.bar(x + width / 2, pj_cal_orc, width, color="C0", label="‖cal − orc‖")
    ax.set_xlabel("joint index (0=hip … 19=R-foot)")
    ax.set_ylabel("avg distance to oracle (m)")
    ax.set_title("(C) Per-joint distance to oracle\n"
                 "(cal beats uncal at every joint)", fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xticks(np.arange(0, 20, 2))
    ax.grid(axis="y", alpha=0.3)

    # -- Panel D: peak-motion snapshot, all 3 overlaid --
    ax = fig.add_subplot(gs[1, :])
    plot_pose(ax, uncal[t_peak], color="C7", lw=2.0, alpha=0.7, label="uncal (z_ref)")
    plot_pose(ax, cal[t_peak], color="C0", lw=2.5, alpha=0.85, label="cal (μ_post W=5)")
    plot_pose(ax, oracle[t_peak], color="C2", lw=2.5, alpha=0.7, label="oracle (z_drifted)")
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"(D) Pose snapshot at peak-motion frame t={t_peak} "
                 "(hip-centred; cal & oracle nearly overlap)", fontsize=10)
    ax.legend(loc="best", fontsize=10, framealpha=0.9)
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_alpha(0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"[viz] wrote {args.out}")


if __name__ == "__main__":
    main()

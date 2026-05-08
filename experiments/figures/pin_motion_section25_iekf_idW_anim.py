"""§2.5 best local result animation: oracle | uncal | cal stick-figure motion.

Uses Yan 2025's own limbSeq + 3D projection (per pose_generate/utils.py:39
plot_skeleton). The previous version used MSR-Action3D Kinect 20-joint
convention which is the WRONG topology for Yan's data; that gave unreadable
crossing lines.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.animation as anim
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  registers 3d projection

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiments/figures/_cache/iekf_idW_best.npz"
OUT_GIF = ROOT / "experiments/figures/pin_motion_section25_iekf_idW_anim.gif"

# Yan 2025 limbSeq (1-indexed in source, converted to 0-indexed here).
# Source: PIN_code/pose_generate/utils.py:55
LIMB_SEQ = [
    (2, 0), (2, 1), (0, 7), (7, 9), (9, 11),
    (1, 8), (8, 10), (10, 12),
    (2, 19), (2, 3), (3, 6), (6, 4), (4, 13), (13, 15), (15, 17),
    (6, 5), (5, 14), (14, 16), (16, 18),
]
# Distinct colours per limb for readability (Yan's 19 colours)
LIMB_COLORS = [
    "#FF0000", "#FF5500", "#FFAA00", "#FFFF00", "#AAFF00", "#55FF00", "#00FF00",
    "#00FF55", "#00FFAA", "#00FFFF", "#00AAFF", "#0055FF", "#0000FF", "#5500FF",
    "#AA00FF", "#FF00FF", "#FF00AA", "#FF0055", "#55AA00",
]


def main():
    if not CACHE.exists():
        raise FileNotFoundError(
            f"missing cache {CACHE}; run pin_motion_section25_iekf_idW_best.py first"
        )
    cache = np.load(CACHE)
    seqs = {
        "oracle (z_ref)": cache["oracle"],
        "uncal (z_drifted)": cache["uncal"],
        "cal (IEKF + identity_W)": cache["cal"],
    }
    title_colors = {
        "oracle (z_ref)": "tab:green",
        "uncal (z_drifted)": "tab:gray",
        "cal (IEKF + identity_W)": "tab:blue",
    }

    n_frames = next(iter(seqs.values())).shape[0]

    # Per-frame deviation curves (computed offline, displayed as live readout)
    oracle_seq = seqs["oracle (z_ref)"]
    uncal_seq = seqs["uncal (z_drifted)"]
    cal_seq = seqs["cal (IEKF + identity_W)"]
    dev_uncal = np.sqrt(((uncal_seq - oracle_seq) ** 2).sum(-1)).mean(-1)
    dev_cal = np.sqrt(((cal_seq - oracle_seq) ** 2).sum(-1)).mean(-1)

    # Axis mapping: data X→plot X (side), data Z→plot Y (depth), data Y→plot Z (up).
    # Data Y IS height with positive=up (joint 19=head at y=+0.07; joints 17/18
    # =feet at y=-0.33). DO NOT FLIP Y. Earlier negation produced upside-down.
    def remap(seq):
        out = np.empty_like(seq)
        out[..., 0] = seq[..., 0]      # plot X  ← data X (sideways)
        out[..., 1] = seq[..., 2]      # plot Y  ← data Z (depth)
        out[..., 2] = seq[..., 1]      # plot Z  ← data Y (height, NOT flipped)
        return out

    def root_centre(seq):
        return seq - seq[:, 0:1, :]

    all_pts_remapped = np.concatenate(
        [remap(root_centre(s)) for s in seqs.values()], axis=0
    )
    pad = 0.04
    xlim = (float(all_pts_remapped[..., 0].min() - pad),
             float(all_pts_remapped[..., 0].max() + pad))
    ylim = (float(all_pts_remapped[..., 1].min() - pad),
             float(all_pts_remapped[..., 1].max() + pad))
    zlim = (float(all_pts_remapped[..., 2].min() - pad),
             float(all_pts_remapped[..., 2].max() + pad))

    fig = plt.figure(figsize=(15, 6))
    fig.suptitle(
        "§2.5 PIN motion — IEKF (K=10) + identity_W shrinkage | ε=20, σ_d=0.01, action 1, seed 10835\n"
        "single-window result: mpjpe_rec=+0.715, FID_cal=10.2 (oracle 6.7, uncal 15.4)",
        fontsize=11,
    )
    axes_3d: list = []
    artists: list[dict] = []
    for col, (label, seq) in enumerate(seqs.items()):
        ax = fig.add_subplot(1, 3, col + 1, projection="3d")
        ax.set_title(label, color=title_colors[label], fontsize=11)
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_zlim(zlim)
        ax.set_box_aspect((xlim[1]-xlim[0], ylim[1]-ylim[0], zlim[1]-zlim[0]))
        ax.view_init(elev=8, azim=-75)
        ax.set_xlabel("X (m)"); ax.set_ylabel("depth (m)"); ax.set_zlabel("Z up (m)")
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        ax.grid(True, alpha=0.3)
        # 19 limb-line objects + 20 joint-marker objects
        line_objs = [ax.plot([], [], [], "-",
                              color=LIMB_COLORS[k], lw=2.6, alpha=0.95)[0]
                     for k in range(len(LIMB_SEQ))]
        joint_obj = ax.scatter([], [], [], c="black", s=14, depthshade=True)
        axes_3d.append(ax)
        artists.append({"lines": line_objs, "joints": joint_obj})

    metric_text = fig.text(
        0.5, 0.04,
        "frame 0/200  ||uncal − oracle|| = 0.000  ||cal − oracle|| = 0.000",
        ha="center", fontsize=10, family="monospace",
    )

    def update(t):
        out = []
        for ax_artists, seq in zip(artists, seqs.values()):
            pose_raw = seq[t] - seq[t, 0:1, :]  # root-centre at hip
            # Remap axes: plot uses (data X, data Z, data Y) — data Y is height
            px = pose_raw[:, 0]
            py = pose_raw[:, 2]
            pz = pose_raw[:, 1]
            for k, (a, b) in enumerate(LIMB_SEQ):
                ax_artists["lines"][k].set_data_3d(
                    [px[a], px[b]],
                    [py[a], py[b]],
                    [pz[a], pz[b]],
                )
                out.append(ax_artists["lines"][k])
            ax_artists["joints"]._offsets3d = (px, py, pz)
            out.append(ax_artists["joints"])
        metric_text.set_text(
            f"frame {t}/{n_frames}  "
            f"||uncal − oracle|| = {dev_uncal[t]:.4f} m  "
            f"||cal − oracle|| = {dev_cal[t]:.4f} m"
        )
        out.append(metric_text)
        return out

    fig.tight_layout(rect=[0, 0.07, 1, 0.92])

    # 100 frames @ 12 fps ≈ 8 s GIF
    a = anim.FuncAnimation(fig, update, frames=range(0, n_frames, 2),
                            interval=80, blit=False)
    print(f"writing GIF ({n_frames//2} frames @12fps)...")
    a.save(str(OUT_GIF), writer="pillow", fps=12,
           dpi=110, savefig_kwargs=dict(facecolor="white"))
    print(f"wrote: {OUT_GIF}")


if __name__ == "__main__":
    main()

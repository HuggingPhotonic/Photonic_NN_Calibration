"""Tier 1 (identity_W_tight) animated comparison: oracle | uncal | cal."""
from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.animation as anim
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiments/figures/_cache/iekf_idWtight_best.npz"
OUT_GIF = ROOT / "experiments/figures/pin_motion_section25_iekf_idWtight_anim.gif"

LIMB_SEQ = [
    (2, 0), (2, 1), (0, 7), (7, 9), (9, 11),
    (1, 8), (8, 10), (10, 12),
    (2, 19), (2, 3), (3, 6), (6, 4), (4, 13), (13, 15), (15, 17),
    (6, 5), (5, 14), (14, 16), (16, 18),
]
LIMB_COLORS = [
    "#FF0000", "#FF5500", "#FFAA00", "#FFFF00", "#AAFF00", "#55FF00", "#00FF00",
    "#00FF55", "#00FFAA", "#00FFFF", "#00AAFF", "#0055FF", "#0000FF", "#5500FF",
    "#AA00FF", "#FF00FF", "#FF00AA", "#FF0055", "#55AA00",
]


def main():
    if not CACHE.exists():
        raise FileNotFoundError(CACHE)
    cache = np.load(CACHE)
    seqs = {
        "oracle (z_ref)": cache["oracle"],
        "uncal (z_drifted)": cache["uncal"],
        "cal (IEKF + identity_W_tight, W=0.997)": cache["cal"],
    }
    title_colors = {
        "oracle (z_ref)": "tab:green",
        "uncal (z_drifted)": "tab:gray",
        "cal (IEKF + identity_W_tight, W=0.997)": "tab:blue",
    }
    n_frames = next(iter(seqs.values())).shape[0]
    o = seqs["oracle (z_ref)"]; u = seqs["uncal (z_drifted)"]; c = seqs["cal (IEKF + identity_W_tight, W=0.997)"]
    dev_uncal = np.sqrt(((u - o) ** 2).sum(-1)).mean(-1)
    dev_cal = np.sqrt(((c - o) ** 2).sum(-1)).mean(-1)

    def root_centre(seq):
        return seq - seq[:, 0:1, :]
    all_pts = np.concatenate([root_centre(s) for s in seqs.values()], axis=0)
    pad = 0.04
    xlim = (float(all_pts[..., 0].min() - pad), float(all_pts[..., 0].max() + pad))
    ylim = (float(all_pts[..., 2].min() - pad), float(all_pts[..., 2].max() + pad))
    zlim = (float(all_pts[..., 1].min() - pad), float(all_pts[..., 1].max() + pad))

    fig = plt.figure(figsize=(15, 6))
    o_mp = float(cache["oracle_mpjpe"]); u_mp = float(cache["uncal_mpjpe"]); c_mp = float(cache["cal_mpjpe"])
    rec = (u_mp - c_mp) / max(u_mp - o_mp, 1e-9)
    fig.suptitle(
        f"§2.5 PIN motion — IEKF (K=10) + identity_W_tight (W={float(cache['W']):.3f}) | "
        f"ε=20, σ_d=0.01, action 1, seed 10835\n"
        f"single-window result: mpjpe_rec={rec:+.3f}, "
        f"cal MPJPE={c_mp:.4f} (oracle {o_mp:.4f}, uncal {u_mp:.4f}), "
        f"diversity cal={float(cache['cal_div']):.2f} (oracle {float(cache['oracle_div']):.2f})",
        fontsize=10,
    )
    artists: list[dict] = []
    for col, (label, _seq) in enumerate(seqs.items()):
        ax = fig.add_subplot(1, 3, col + 1, projection="3d")
        ax.set_title(label, color=title_colors[label], fontsize=10)
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_zlim(zlim)
        ax.set_box_aspect((xlim[1]-xlim[0], ylim[1]-ylim[0], zlim[1]-zlim[0]))
        ax.view_init(elev=8, azim=-75)
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        ax.set_xlabel("X (m)"); ax.set_ylabel("depth"); ax.set_zlabel("Z up")
        ax.grid(True, alpha=0.3)
        line_objs = [ax.plot([], [], [], "-", color=LIMB_COLORS[k], lw=2.6, alpha=0.95)[0]
                     for k in range(len(LIMB_SEQ))]
        joint_obj = ax.scatter([], [], [], c="black", s=14, depthshade=True)
        artists.append({"lines": line_objs, "joints": joint_obj})

    metric_text = fig.text(0.5, 0.04, "", ha="center", fontsize=10, family="monospace")

    def update(t):
        out = []
        for ax_artists, seq in zip(artists, seqs.values()):
            pose_raw = seq[t] - seq[t, 0:1, :]
            px = pose_raw[:, 0]; py = pose_raw[:, 2]; pz = pose_raw[:, 1]
            for k, (a, b) in enumerate(LIMB_SEQ):
                ax_artists["lines"][k].set_data_3d(
                    [px[a], px[b]], [py[a], py[b]], [pz[a], pz[b]]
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
    a = anim.FuncAnimation(fig, update, frames=range(0, n_frames, 2),
                            interval=80, blit=False)
    print(f"writing GIF ({n_frames//2} frames @12fps)...")
    a.save(str(OUT_GIF), writer="pillow", fps=12, dpi=110,
           savefig_kwargs=dict(facecolor="white"))
    print(f"wrote: {OUT_GIF}")


if __name__ == "__main__":
    main()

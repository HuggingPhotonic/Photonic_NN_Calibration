"""§2.5 keyframe storyboard — 4 frames showing the wave action evolution.

Better than GIF for showing motion content in a single static image. Picks
frames at 0%, 33%, peak (≈48%), and 100% of the wave action.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiments/figures/_cache/iekf_idWtight_best.npz"
OUT = ROOT / "experiments/figures/pin_motion_section25_iekf_idWtight_keyframes.png"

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
    cache = np.load(CACHE)
    oracle = cache["oracle"]; uncal = cache["uncal"]; cal = cache["cal"]

    # Find peak wave frame (joint 12 = waving right hand at highest Y)
    centred_oracle = oracle - oracle[:, 0:1, :]
    peak_frame = int(centred_oracle[:, 12, 1].argmax())

    # 4 key frames spanning the motion
    n = oracle.shape[0]
    frame_picks = [0, n // 4, peak_frame, n - 1]
    frame_labels = [f"start (t=0)", f"rising (t={frame_picks[1]})",
                     f"PEAK wave (t={peak_frame})", f"end (t={n-1})"]

    seqs = {
        "oracle": (oracle, "tab:green"),
        "uncal": (uncal, "tab:gray"),
        "cal": (cal, "tab:blue"),
    }

    # Axis limits
    all_centred = np.concatenate(
        [s - s[:, 0:1, :] for s, _ in seqs.values()], axis=0)
    pad = 0.04
    xlim = (float(all_centred[..., 0].min() - pad),
             float(all_centred[..., 0].max() + pad))
    ylim = (float(all_centred[..., 2].min() - pad),
             float(all_centred[..., 2].max() + pad))
    zlim = (float(all_centred[..., 1].min() - pad),
             float(all_centred[..., 1].max() + pad))

    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(3, 4, hspace=0.05, wspace=0.05)

    for row, (seq_name, (seq_data, _color)) in enumerate(seqs.items()):
        for col, (t, label) in enumerate(zip(frame_picks, frame_labels)):
            ax = fig.add_subplot(gs[row, col], projection="3d")
            pose = seq_data[t] - seq_data[t, 0:1, :]
            px = pose[:, 0]; py = pose[:, 2]; pz = pose[:, 1]
            for k, (a, b) in enumerate(LIMB_SEQ):
                ax.plot([px[a], px[b]], [py[a], py[b]], [pz[a], pz[b]],
                        "-", color=LIMB_COLORS[k], lw=2.5)
            ax.scatter(px, py, pz, c="black", s=10)
            ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_zlim(zlim)
            ax.set_box_aspect((xlim[1]-xlim[0], ylim[1]-ylim[0], zlim[1]-zlim[0]))
            ax.view_init(elev=8, azim=-75)
            ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
            ax.grid(True, alpha=0.3)
            if row == 0:
                ax.set_title(label, fontsize=11)
            if col == 0:
                # Color row label
                colors = {"oracle": "tab:green", "uncal": "tab:gray", "cal": "tab:blue"}
                ax.text2D(-0.15, 0.5, seq_name,
                          transform=ax.transAxes, fontsize=14,
                          color=colors[seq_name], rotation=90,
                          va="center", ha="center", fontweight="bold")

    o_mp = float(cache["oracle_mpjpe"]); u_mp = float(cache["uncal_mpjpe"]); c_mp = float(cache["cal_mpjpe"])
    rec = (u_mp - c_mp) / max(u_mp - o_mp, 1e-9)
    fig.suptitle(
        f"§2.5 PIN motion 'high arm wave' (action 1, seed 10835)  —  "
        f"IEKF + identity_W_tight (W={float(cache['W']):.3f}, ε=20)\n"
        f"4 key frames spanning the wave action  —  joint 12 (right hand) peak Y at frame {peak_frame}\n"
        f"mpjpe_rec={rec:+.3f}  |  oracle MPJPE={o_mp:.4f}, uncal {u_mp:.4f}, cal {c_mp:.4f}",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT, dpi=130, bbox_inches="tight")
    print(f"wrote: {OUT}")


if __name__ == "__main__":
    main()

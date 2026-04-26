"""§11.13.1 per-window motion animation (early vs late window).

Reads an npz dump from §11.13.1 driver containing:
  - oracle_generated: (length, 20, 3)
  - uncal_generated_per_window: (W, length, 20, 3)
  - cal_generated_per_window:   (W, length, 20, 3)

Generates 2×3 GIF:
  Row 1: window w=0 (early deployment)  — oracle | uncal | cal
  Row 2: window w=W-1 (late deployment) — oracle | uncal | cal

User expectation:
  - uncal at w=W-1: semantics destroyed (can't tell action class)
  - cal at w=W-1: semantics preserved (still recognizable)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.animation as anim
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="seed{N}_eps{E}_W{W}.npz")
    ap.add_argument("--out", default=str(
        ROOT / "experiments/figures/pin_motion_section25_perwindow_anim.gif"))
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--trail", type=int, default=8)
    args = ap.parse_args()

    d = np.load(args.npz)
    oracle = d["oracle_generated"]                # (length, 20, 3)
    uncal_pw = d["uncal_generated_per_window"]    # (W, length, 20, 3)
    cal_pw = d["cal_generated_per_window"]        # (W, length, 20, 3)
    W = uncal_pw.shape[0]
    L = oracle.shape[0]

    # Two windows to show: w=0 (early) and w=W-1 (late)
    windows = [0, W - 1]
    seqs = [
        ("oracle", oracle, "C2"),                       # row1col1
        (f"uncal w=0", uncal_pw[0], "C7"),               # row1col2
        (f"cal w=0", cal_pw[0], "C0"),                   # row1col3
        ("oracle", oracle, "C2"),                        # row2col1 (same)
        (f"uncal w={W-1}", uncal_pw[-1], "crimson"),     # row2col2 (degraded)
        (f"cal w={W-1}", cal_pw[-1], "steelblue"),       # row2col3
    ]

    # Hip-centre each
    centred = []
    for name, s, c in seqs:
        s = np.asarray(s, dtype=np.float64)
        s = s - s[:, 0:1, :]
        centred.append((name, s, c))

    # Color joints by mean height (rainbow)
    ref_seq = centred[0][1]
    rank = np.argsort(np.argsort(ref_seq.mean(axis=0)[:, 1]))
    colors_dot = plt.cm.viridis(rank / 19.0)

    # Global axes
    all_pts = np.concatenate([s for _, s, _ in centred], axis=0)
    xmin, xmax = all_pts[..., 0].min() - 0.05, all_pts[..., 0].max() + 0.05
    ymin, ymax = all_pts[..., 1].min() - 0.05, all_pts[..., 1].max() + 0.05

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
    fig.suptitle(
        "§11.13.1 per-window motion: oracle constant; uncal degrades w=0→W-1; cal stays close to oracle",
        fontsize=11, fontweight="bold")

    scatters = []
    for i, (name, s, col) in enumerate(centred):
        ax = axes[i // 3, i % 3]
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name, fontsize=10, color=col, fontweight="bold")
        for sp in ("top","right","bottom","left"):
            ax.spines[sp].set_color(col); ax.spines[sp].set_linewidth(2)
        sc = ax.scatter(np.zeros(20), np.zeros(20), s=70, c=colors_dot,
                        edgecolor="black", linewidths=0.5)
        scatters.append(sc)

    frame_indices = list(range(0, L, args.stride))

    def update(t):
        for i, (_, s, _) in enumerate(centred):
            scatters[i].set_offsets(s[t, :, :2])
        return scatters

    a = anim.FuncAnimation(fig, update, frames=frame_indices,
                           interval=1000 / args.fps, blit=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"writing {args.out} ({len(frame_indices)} frames @ {args.fps} fps)...")
    a.save(args.out, writer=anim.PillowWriter(fps=args.fps), dpi=110,
           savefig_kwargs=dict(facecolor="white"))
    print(f"done; {Path(args.out).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()

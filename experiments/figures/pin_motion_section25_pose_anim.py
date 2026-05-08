"""§2.5 PIN motion — animated GIF: uncal vs cal vs oracle pose evolution.

Three side-by-side panels (uncal / cal / oracle), each showing 20 joints
as colored dots with a 15-frame ghost trail. Color = joint index (rainbow
ordering: bottom→top of body), so reader can read posture from dot heights.

GIF visually proves the §11.9 claim:
  cal panel and oracle panel evolve in lock-step;
  uncal panel evolves on a different trajectory.

Avoids the question of correct skeleton topology by NOT drawing edges
(Yan's joint convention does not match standard Microsoft Kinect order).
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
    ap.add_argument("--cache", default=str(
        ROOT / "experiments/figures/_cache/pose_seq_s10835_eps5_W5.npz"))
    ap.add_argument("--out", default=str(
        ROOT / "experiments/figures/pin_motion_section25_pose_anim.gif"))
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--trail", type=int, default=15,
                    help="ghost-trail length (past frames shown)")
    ap.add_argument("--stride", type=int, default=2,
                    help="render every k-th frame (lower = smoother but bigger)")
    args = ap.parse_args()

    cache = np.load(args.cache)
    gt_path = ROOT / "experiments/figures/_cache/gt_action1_seed10835.npy"
    gt = np.load(gt_path) if gt_path.exists() else None
    # Order tells the methodology story:
    # GT (target the user wants to reproduce) → uncal (naive: looks like GT
    # because pristine model trained to GT) → oracle (actual drifted hardware
    # output, differs from GT) → cal (our prediction, should track oracle).
    seqs = {}
    if gt is not None:
        seqs["GT (target)"] = gt
    seqs["uncal (z_ref)\nlooks like GT — but WRONG"] = cache["uncal"]
    seqs["oracle (z_drifted)\nactual hardware output"] = cache["oracle"]
    seqs["cal (μ_post W=5)\ntracks oracle — RIGHT"]   = cache["cal"]
    L = next(iter(seqs.values())).shape[0]
    print(f"[anim] {L} frames, 20 joints, {len(seqs)} conditions")

    # Hip-centre each sequence so frames are comparable.
    centred = {k: v - v[:, 0:1, :] for k, v in seqs.items()}

    # Per-joint color: rank joints by mean height (y) and assign rainbow.
    ref = centred["oracle (z_drifted)\nactual hardware output"]
    mean_y = ref.mean(axis=0)[:, 1]                    # (20,)
    rank = np.argsort(np.argsort(mean_y))              # 0..19, low → high
    cmap = plt.cm.viridis
    colors = cmap(rank / 19.0)                         # (20, 4) RGBA

    # Global axis limits.
    all_pts = np.concatenate(list(centred.values()), axis=0)
    pad = 0.05
    xmin, xmax = float(all_pts[..., 0].min()) - pad, float(all_pts[..., 0].max()) + pad
    ymin, ymax = float(all_pts[..., 1].min()) - pad, float(all_pts[..., 1].max()) + pad

    # Per-frame distance to oracle (the ACTUAL deployment output).
    def mpjpe(a, b):
        return np.sqrt(((a - b) ** 2).sum(axis=-1)).mean(axis=-1)
    key_uncal  = "uncal (z_ref)\nlooks like GT — but WRONG"
    key_oracle = "oracle (z_drifted)\nactual hardware output"
    key_cal    = "cal (μ_post W=5)\ntracks oracle — RIGHT"
    cal_orc = mpjpe(centred[key_cal],   centred[key_oracle])
    unc_orc = mpjpe(centred[key_uncal], centred[key_oracle])

    n_panels = len(seqs)
    fig, axes = plt.subplots(1, n_panels, figsize=(3.4 * n_panels + 1.5, 6.5),
                             gridspec_kw={"wspace": 0.04, "top": 0.85})
    if n_panels == 1:
        axes = [axes]
    fig.suptitle(
        "§2.5 PIN motion — calibrator's job: predict actual drifted hardware output, NOT pretty motion",
        fontsize=12, fontweight="bold", y=0.97,
    )
    fig.text(0.5, 0.92,
             "(action=1 high-arm-wave, ε=5 drift, W=5 multi-window posterior)",
             ha="center", fontsize=10, color="dimgray")

    keys = list(centred.keys())
    title_artists = []
    scatter_now = []
    scatter_trail = []
    # Color-code panel borders by methodology role.
    spine_color = {
        "GT (target)":                                          ("dimgray", 1.5),
        "uncal (z_ref)\nlooks like GT — but WRONG":             ("crimson", 2.5),
        "oracle (z_drifted)\nactual hardware output":           ("seagreen", 2.5),
        "cal (μ_post W=5)\ntracks oracle — RIGHT":              ("steelblue", 2.5),
    }
    title_color = {k: v[0] for k, v in spine_color.items()}

    for k, ax in enumerate(axes):
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        col, lw = spine_color.get(keys[k], ("gray", 1.0))
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_color(col)
            ax.spines[sp].set_linewidth(lw)
        # Trail layer (drawn behind), 20 joints × trail-length, init invisible.
        sc_trail = ax.scatter(np.zeros(20 * args.trail),
                              np.zeros(20 * args.trail),
                              s=8, c=np.zeros((20 * args.trail, 4)),
                              alpha=0.0)
        # Current-frame dots (drawn on top), 20 joints, full color.
        sc_now = ax.scatter(np.zeros(20), np.zeros(20),
                            s=70, c=colors, edgecolor="black", linewidths=0.5)
        scatter_trail.append(sc_trail)
        scatter_now.append(sc_now)
        title_artists.append(
            ax.set_title(keys[k], fontsize=10,
                         color=title_color.get(keys[k], "black"),
                         fontweight="bold")
        )

    metric_text = fig.text(0.5, 0.04,
                           "", ha="center", fontsize=10, family="monospace")
    fig.text(0.5, 0.005,
             "key: cal (right) tracks oracle (centre-right); uncal (centre-left) tracks GT instead — wrong target",
             ha="center", fontsize=9, color="dimgray", style="italic")

    frame_indices = list(range(0, L, args.stride))
    print(f"[anim] rendering {len(frame_indices)} frames at fps={args.fps}, stride={args.stride}")

    # Per-joint trail colors with fading alpha (older = more transparent).
    trail_alphas = np.linspace(0.05, 0.45, args.trail)  # oldest→newest

    def update(t):
        for k, key in enumerate(keys):
            seq = centred[key]
            now = seq[t, :, :2]                 # (20, 2)
            scatter_now[k].set_offsets(now)
            # Build trail: past `trail` frames (or fewer near start).
            t0 = max(0, t - args.trail + 1)
            past = seq[t0:t + 1, :, :2]         # (n_past, 20, 2)
            n_past = past.shape[0]
            if n_past > 0:
                trail_pts = past.reshape(-1, 2)  # (n_past*20, 2)
                trail_col = np.tile(colors, (n_past, 1)).copy()  # (n_past*20, 4)
                # Fade older points: alpha[frame] for each block of 20.
                if n_past < args.trail:
                    a = trail_alphas[-n_past:]
                else:
                    a = trail_alphas
                trail_col[:, 3] = np.repeat(a, 20)
                # Pad to fixed size if shorter.
                if trail_pts.shape[0] < 20 * args.trail:
                    pad_n = 20 * args.trail - trail_pts.shape[0]
                    pad_pts = np.full((pad_n, 2), -100.0)  # off-screen
                    pad_col = np.zeros((pad_n, 4))
                    trail_pts = np.vstack([pad_pts, trail_pts])
                    trail_col = np.vstack([pad_col, trail_col])
                scatter_trail[k].set_offsets(trail_pts)
                scatter_trail[k].set_facecolors(trail_col)
        metric_text.set_text(
            f"frame t={t:>3d} / {L}    "
            f"||cal − oracle||={cal_orc[t]:.4f} m    "
            f"||uncal − oracle||={unc_orc[t]:.4f} m    "
            f"reduction={(1 - cal_orc[t]/max(unc_orc[t], 1e-9))*100:+.0f}%"
        )
        return scatter_now + scatter_trail + [metric_text]

    a = anim.FuncAnimation(fig, update, frames=frame_indices,
                           interval=1000 / args.fps, blit=False)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"[anim] writing GIF: {args.out}")
    a.save(args.out, writer=anim.PillowWriter(fps=args.fps),
           dpi=110, savefig_kwargs=dict(facecolor="white"))
    print(f"[anim] done; {Path(args.out).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()

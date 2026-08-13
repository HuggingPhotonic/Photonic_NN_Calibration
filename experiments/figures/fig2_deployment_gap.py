#!/usr/bin/env python3
"""Fig.2 — consolidated deployment-gap evidence across three task types, all REAL.

Three stacked groups, each = a probe-response row + a task-content row, showing
the uncalibrated deployment drift signature:
  a. Clements classification — system probe response + 10-way MNIST confusion.
  b. Clements reconstruction — probe response + reconstructed MNIST image (RMSE).
  c. PIN motion generation (Hand clap) — probe response + generated skeleton
     sequence (per-frame L1).  [rendered only when the Nandi motion npz exists]

All curves/maps come from the project's real models under the canonical Brownian
drift: Clements meshes drift ANISOTROPICALLY (θ-block σ=0.02, φ-block σ=0.10),
the PIN motion model drifts under its AR(1) scales (ε=20). Data generators:
_gen_ed_confusion_probe.py (clem_cls confusion+probe, clem probe),
_gen_ed_recon_images.py (clem recon), and _gen_fig2_motion.py (Nandi: motion).
Editable-text SVG/PDF/PNG; Arial-primary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paper_style import apply_paper_style, PALETTE  # noqa: E402
from _ed_per_arch_common import window_ramp, minimal_line_axes  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

DARK = PALETTE["neutral_dark"]
CONF = np.load(HERE / "_ed_confusion.npz")
PROBE = np.load(HERE / "_ed_probe.npz")
RECON = np.load(HERE / "_ed_recon_images.npz")
_MOTION_PATH = HERE / "_fig2_motion.npz"
MOTION = np.load(_MOTION_PATH) if _MOTION_PATH.exists() else None

# MSR-Action3D 20-joint skeleton bone edges (pin_motion_section25_closed_loop_anim).
LIMB_SEQ = [(2, 0), (2, 1), (0, 7), (7, 9), (9, 11), (1, 8), (8, 10), (10, 12),
            (2, 19), (2, 3), (3, 6), (6, 4), (4, 13), (13, 15), (15, 17),
            (6, 5), (5, 14), (14, 16), (16, 18)]


# Fonts target ~70-80% of the 10 pt body text on the placed page. The figure is
# ~12.5 in wide and shrinks to ~7 in in print (≈0.56×), so script sizes ~13-15
# render at ~7-8 pt on-page.
FS_TITLE, FS_LABEL, FS_TICK, FS_CORNER = 14, 14, 12, 20


def _corner(fig, top, letter):
    """Panel letter (a/b/c) in the group's top-left corner — no group title."""
    fig.text(0.012, top + .035, letter, ha="left", va="top",
             fontweight="bold", fontsize=FS_CORNER)


def _probe_row(fig, left, right, top, h, probe, col_titles, win_colors, ylabel, ymax=None):
    gs = fig.add_gridspec(1, 5, left=left, right=right, top=top, bottom=top - h, wspace=.40)
    px = np.arange(probe.shape[1])
    yhi = float(ymax) if ymax is not None else max(1.12, float(probe.max()) * 1.05)
    for col, title in enumerate(col_titles):
        ax = fig.add_subplot(gs[0, col])
        if col == 0:
            ax.plot(px, probe[0], color=DARK, lw=1.5)
            ax.set_ylabel(ylabel, fontsize=FS_LABEL)
        else:
            ax.plot(px, probe[0], color=DARK, lw=0.7, ls="--", alpha=0.5)
            ax.plot(px, probe[col], color=win_colors[col - 1], lw=1.0)
        ax.set_title(title, fontsize=FS_TITLE)
        ax.set_ylim(0, yhi); ax.set_xticks([])
        minimal_line_axes(ax)
        ax.tick_params(labelsize=FS_TICK)


def _group_clem_cls(fig, top):
    color = PALETTE["blue"]
    wins = CONF["clem_cls_windows"].tolist()
    cols = ["GT"] + [f"W{w}" for w in wins]
    wc = window_ramp(color, len(wins))
    cm = CONF["clem_cls_cm"]
    _probe_row(fig, .07, .93, top, .085, PROBE["clem_cls_probe"], cols, wc, "System probe response")
    gs = fig.add_gridspec(1, 5, left=.07, right=.90, top=top - .115, bottom=top - .25, wspace=.18)
    im = None
    for col, title in enumerate(cols):
        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(cm[col], cmap="Blues", vmin=0, vmax=1, aspect="equal")
        ax.set_xticks([0, 3, 6, 9]); ax.set_yticks([0, 3, 6, 9])
        ax.tick_params(labelsize=FS_TICK, length=2); ax.set_xlabel("Pred", fontsize=FS_LABEL)
        if col == 0:
            ax.set_ylabel("True", fontsize=FS_LABEL)
    cax = fig.add_axes([0.905, top - .25, 0.01, .135])
    cb = fig.colorbar(im, cax=cax); cb.set_label("Row share", fontsize=FS_LABEL); cb.ax.tick_params(labelsize=FS_TICK)
    _corner(fig, top, "a")


def _group_clem_recon(fig, top):
    color = PALETTE["blue"]
    wins = RECON["clem_windows"].tolist()
    cols = ["GT"] + [f"W{w}" for w in wins]
    wc = window_ramp(color, len(wins))
    imgs = RECON["clem_imgs"]; rmse = RECON["clem_rmse"]; tgt = RECON["input_digit"]
    _probe_row(fig, .07, .93, top, .085, PROBE["clem_probe"], cols, wc, "Probe response")
    gs = fig.add_gridspec(1, 5, left=.07, right=.93, top=top - .115, bottom=top - .25, wspace=.12)
    for col, title in enumerate(cols):
        ax = fig.add_subplot(gs[0, col])
        if col == 0:
            ax.imshow(tgt, cmap="gray", vmin=0, vmax=1, aspect="equal")
            ax.set_xlabel("ground truth", fontsize=FS_LABEL)
        else:
            ax.imshow(imgs[col], cmap="gray", vmin=0, vmax=1, aspect="equal")
            ax.set_xlabel(f"RMSE {rmse[col]:.2f}", fontsize=FS_LABEL)
        ax.set_xticks([]); ax.set_yticks([])
    _corner(fig, top, "b")


def _skeleton(ax, pose, color):
    """Draw one 20-joint stick figure (x = pose[:,0], up = pose[:,1])."""
    p = pose - pose[0:1]
    for a, b in LIMB_SEQ:
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=color, lw=1.4, solid_capstyle="round")
    ax.scatter(p[:, 0], p[:, 1], s=4, color=color, zorder=3)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _group_pin_motion(fig, top):
    color = PALETTE["orange"]
    wins = MOTION["motion_windows"].tolist()
    cols = ["GT"] + [f"W{w}" for w in wins]
    wc = window_ramp(color, len(wins))
    poses = MOTION["motion_poses"]      # (5, n_show, 20, 3): [oracle, w1..w4]
    mp = MOTION["motion_mpjpe"]         # (5,) per-state mean MPJPE
    # Top row: per-frame pose error trajectory — the single-forward probe is
    # drift-robust for the motion model (the drift only amplifies through the
    # autoregressive rollout), so we show how the generated pose diverges from
    # ground truth across the sequence: oracle stays low, drifted windows rise.
    ferr = MOTION["motion_frame_err"]   # (5, length) per-frame MPJPE
    _probe_row(fig, .07, .93, top, .085, ferr, cols, wc, "Per-frame MPJPE",
               ymax=float(ferr.max()) * 1.12)
    n_show = poses.shape[1]
    gs = fig.add_gridspec(1, 5, left=.07, right=.93, top=top - .115, bottom=top - .25, wspace=.10)
    for col, title in enumerate(cols):
        sub = gs[0, col].subgridspec(1, n_show, wspace=.02)
        cc = DARK if col == 0 else wc[col - 1]
        for f in range(n_show):
            _skeleton(fig.add_subplot(sub[0, f]), poses[col, f], cc)
        xc = .07 + (col + 0.5) * (.93 - .07) / 5
        fig.text(xc, top - .258, f"MPJPE {mp[col]:.3f}", ha="center", va="top", fontsize=FS_LABEL)
    _corner(fig, top, "c")


def main() -> None:
    apply_paper_style(font_size=14)
    have_c = MOTION is not None
    if have_c:
        fig = plt.figure(figsize=(12.5, 15.0)); tops = [0.95, 0.625, 0.30]
        _group_clem_cls(fig, tops[0]); _group_clem_recon(fig, tops[1]); _group_pin_motion(fig, tops[2])
    else:
        fig = plt.figure(figsize=(12.5, 10.2)); tops = [0.94, 0.46]
        _group_clem_cls(fig, tops[0]); _group_clem_recon(fig, tops[1])
        print("[fig2] motion npz absent — rendering groups a+b only (run _gen_fig2_motion on Nandi for c)")

    out = HERE.parent.parent / "figures" / "regenerated" / "fig2_deployment_gap"
    for ext in (".svg", ".pdf", ".png"):
        fig.savefig(str(out) + ext, bbox_inches="tight", **({"dpi": 300} if ext == ".png" else {}))
    plt.close(fig)
    print(f"saved {out}.svg/.pdf/.png  (groups: {'a+b+c' if have_c else 'a+b'})")


if __name__ == "__main__":
    main()

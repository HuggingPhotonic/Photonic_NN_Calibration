"""§2.5 PIN motion ε=0 sanity check visualization.

At ε=0 (no drift), z_drifted ≡ z_ref by construction. Therefore:
  - oracle = run_yan(z_ref, ·)    = same as uncal
  - cal    = run_yan(μ_post, ·)   ≈ uncal (μ_post ≈ z_ref under no drift)
All three pose sequences must be visually identical (within VI noise).

If they ARE identical, the experimental setup is correct: the
"uncal looks better than oracle" effect at ε>0 is purely from the
drift hypothesis being applied via z_drifted. If they DIFFER, there
is a real bug in the pipeline (likelihood model, noise injection,
etc.) that needs fixing before any §11.9 claims stand.

Generates a 4-panel snapshot at one peak time, color-coded as in
the main viz: GT (gray) | uncal (red) | oracle (green) | cal (blue).
At ε=0, all 4 panels should look identical.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-glob", default="logs/pin_motion_pilot/dump_v2_kalman_eps0_sanity_*/seed10835_eps0_W1.npz")
    ap.add_argument("--seed", type=int, default=10835)
    ap.add_argument("--action", type=int, default=1)
    ap.add_argument("--length", type=int, default=200)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--iter", type=int, default=3)
    ap.add_argument("--out", default=str(
        ROOT / "experiments/figures/pin_motion_section25_eps0_sanity.png"))
    args = ap.parse_args()

    dumps = sorted(ROOT.glob(args.dump_glob))
    if not dumps:
        raise FileNotFoundError(f"No dump matching {args.dump_glob}")
    dump_path = dumps[-1]
    print(f"[sanity] using dump: {dump_path}")
    dump = np.load(dump_path)
    z_ref = torch.from_numpy(dump["z_ref"]).double()
    mu_final = torch.from_numpy(dump["mu_final"]).double()
    z_drifted = torch.from_numpy(dump["z_chain"][-1]).double()

    print(f"[sanity] ||z_drifted - z_ref|| = {(z_drifted - z_ref).norm().item():.6f}")
    print(f"[sanity]  (must be 0.000000 at ε=0)")
    print(f"[sanity] ||mu_final - z_ref||  = {(mu_final - z_ref).norm().item():.6f}")
    print(f"[sanity]  (small = VI converged near prior mean = z_ref)")

    cache_path = ROOT / "experiments/figures/_cache/pose_seq_eps0_sanity.npz"
    if cache_path.exists():
        print(f"[sanity] loading cached sequences")
        c = np.load(cache_path)
        uncal, cal, oracle = c["uncal"], c["cal"], c["oracle"]
    else:
        print(f"[sanity] generating sequences (3 refinements ~5 min)")
        model = load_yan_motion_model(action_num=args.action, device="cpu")
        spec = build_pin_motion_spec(model)
        seqs = []
        for label, z in [("uncal", z_ref), ("cal", mu_final), ("oracle", z_drifted)]:
            ev = run_refinement_and_eval(
                model, z, spec, action_num=args.action,
                iter_=args.iter, length=args.length, frames=args.frames,
                seed=args.seed, device="cpu",
            )
            print(f"  {label}: mpjpe vs GT = {ev['mpjpe_vs_gt']:.6f}")
            seqs.append(ev["generated"])
        uncal, cal, oracle = seqs
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, uncal=uncal, cal=cal, oracle=oracle)

    gt_path = ROOT / "experiments/figures/_cache/gt_action1_seed10835.npy"
    gt = np.load(gt_path)

    # Pairwise differences (should all be ≈0 at ε=0)
    def mpjpe_pairwise(a, b):
        d = np.sqrt(((a - b) ** 2).sum(axis=-1)).mean()
        return float(d)

    print("\n[sanity] pairwise mean joint distance:")
    print(f"  ‖uncal - oracle‖ = {mpjpe_pairwise(uncal, oracle):.6f}  (must be ≈0)")
    print(f"  ‖cal   - oracle‖ = {mpjpe_pairwise(cal, oracle):.6f}  (must be small)")
    print(f"  ‖uncal - cal‖    = {mpjpe_pairwise(uncal, cal):.6f}  (must be small)")
    print(f"  ‖oracle - GT‖    = {mpjpe_pairwise(oracle, gt):.6f}  (compare ε>0 case)")

    # ----- Build the 4-panel snapshot -----
    seqs = {
        "GT (target)": gt,
        "uncal (z_ref)\nlooks like GT — WRONG?": uncal,
        "oracle (z_drifted=z_ref at ε=0)\nactual hardware": oracle,
        "cal (μ_post)\ntracks oracle — RIGHT?": cal,
    }
    centred = {k: v - v[:, 0:1, :] for k, v in seqs.items()}
    ref = centred["oracle (z_drifted=z_ref at ε=0)\nactual hardware"]
    rank = np.argsort(np.argsort(ref.mean(axis=0)[:, 1]))
    colors = plt.cm.viridis(rank / 19.0)

    all_pts = np.concatenate(list(centred.values()), axis=0)
    pad = 0.05
    xmin, xmax = all_pts[..., 0].min() - pad, all_pts[..., 0].max() + pad
    ymin, ymax = all_pts[..., 1].min() - pad, all_pts[..., 1].max() + pad

    spine = {
        "GT (target)":                                          ("dimgray", 1.5),
        "uncal (z_ref)\nlooks like GT — WRONG?":                ("crimson", 2.5),
        "oracle (z_drifted=z_ref at ε=0)\nactual hardware":     ("seagreen", 2.5),
        "cal (μ_post)\ntracks oracle — RIGHT?":                 ("steelblue", 2.5),
    }

    L = oracle.shape[0]
    t_show = L // 2  # mid-frame snapshot
    keys = list(centred.keys())

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 6))
    fig.suptitle(
        f"§2.5 PIN motion ε=0 SANITY CHECK — at zero drift, all 3 conditions must coincide\n"
        f"(action=1 seed=10835 W=1; t={t_show}/{L})",
        fontsize=12, fontweight="bold",
    )

    for k, ax in enumerate(axes):
        pts = centred[keys[k]][t_show, :, :2]
        ax.scatter(pts[:, 0], pts[:, 1], s=120, c=colors,
                   edgecolor="black", linewidths=0.7)
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        col, lw = spine[keys[k]]
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_color(col); ax.spines[sp].set_linewidth(lw)
        ax.set_title(keys[k], fontsize=10, color=col, fontweight="bold")

    fig.text(0.5, 0.02,
             f"||uncal-oracle||={mpjpe_pairwise(uncal, oracle):.5f}  "
             f"||cal-oracle||={mpjpe_pairwise(cal, oracle):.5f}  "
             f"||uncal-cal||={mpjpe_pairwise(uncal, cal):.5f}  "
             f"(all should be ≈ 0; cal can have tiny VI noise)",
             ha="center", fontsize=10, family="monospace")

    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140, bbox_inches="tight", facecolor="white")
    print(f"[sanity] wrote {args.out}")


if __name__ == "__main__":
    main()

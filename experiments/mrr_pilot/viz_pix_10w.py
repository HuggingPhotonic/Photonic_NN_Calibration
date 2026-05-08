"""Visualise 10w pixel-composite trajectory for §2.3 MRR recon.

Per the user's §2.3-visualisation rule (memory feedback_recon_viz_focus_calibration):
focus on calibration recovery — NOT GT-vs-oracle architecture ceiling.

Produces a 2-panel figure:
  (top)    per-window RMSE: raw / frozen / cal / oracle ceiling
  (bottom) per-window recovery % = (raw−cal)/(raw−oracle)·100,
           with floor-fired windows shaded

Plus a 3-row reconstruction strip at the terminal window w=W-1:
  [frozen | cal | oracle] on the SAME samples, so the reader sees the
  drift damage (frozen), the calibration recovery (cal), and the
  architecture ceiling (oracle).

Inputs:
  - JSON: outputs/mrr_recon_smoke_pix_10w/seed_000.json (run_recon output)
  - ckpt: outputs/mrr_pilot_signed_hybrid_recon/reconstructor.pt
  - config: experiments/mrr_pilot/nandi_recon_abl/M1_fab_scale_pix_10w.yaml
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.calibrator import MRRPhysicsConfig, build_mrr_bank_topology
from src.tasks.mnist_classification import load_mnist_subset
from src.tasks.mnist_reconstruction import HybridSignedMRRReconstructor


RESULT_DIR = Path("outputs/mrr_recon_smoke_pix_10w")
RESULT_JSON = RESULT_DIR / "seed_000.json"
CKPT = Path("outputs/mrr_pilot_signed_hybrid_recon/reconstructor.pt")
CFG_PATH = Path("experiments/mrr_pilot/nandi_recon_abl/M1_fab_scale_pix_10w.yaml")
PRETRAIN_CFG = Path("experiments/mrr_pilot/config_mrr_signed_hybrid_n16_recon_pretrain.yaml")
OUT_TRAJ = RESULT_DIR / "viz_trajectory.png"
OUT_STRIP = RESULT_DIR / "viz_recon_strip_w9.png"
N_SHOW = 6


def _build_model() -> HybridSignedMRRReconstructor:
    cfg = yaml.safe_load(PRETRAIN_CFG.read_text())
    mrr_cfg = cfg["mrr"]
    task_cfg = cfg["task"]
    physics = MRRPhysicsConfig(**mrr_cfg.get("physics", {}))
    seed = int(cfg.get("rng", {}).get("pretrain_prime", 31337))
    gen_a = torch.Generator().manual_seed(seed)
    topology_a = build_mrr_bank_topology(
        rows=int(mrr_cfg["rows_a"]),
        cols=int(mrr_cfg["cols_a"]),
        physics=physics,
        generator=gen_a,
    )
    model = HybridSignedMRRReconstructor(
        topology_a,
        image_size=int(task_cfg.get("image_size", 28)),
        mrr_in_dim=int(task_cfg.get("mrr_in_dim", mrr_cfg["cols_a"])),
        dct_k_side=int(task_cfg.get("dct_k_side", 8)),
        power_floor=float(task_cfg.get("power_floor", 0.01)),
        init_theta_mean=float(task_cfg.get("init_theta_mean", 0.0)),
        init_std=float(task_cfg.get("init_std", 0.3)),
    )
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model, seed


def plot_trajectory(data: dict) -> None:
    oracle = -float(data["oracle_acc"])
    raw = np.array([-x for x in data["acc_raw_per_window"]])
    mode = data["mode_fabrication_scale"]
    n_w = len(mode)
    ws = np.arange(n_w)
    frozen = np.array([-m["acc_true"] for m in mode])
    cal = np.array([-m["acc_cal"] for m in mode])
    floor = np.array([bool(m["floor_fired"]) for m in mode])
    recovery = np.where(
        (raw - oracle) > 1e-12,
        (raw - cal) / (raw - oracle) * 100.0,
        0.0,
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 6.2), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    # top — RMSE trajectories
    ax1.axhline(oracle, color="k", ls="--", lw=1.3, label=f"oracle ceiling = {oracle:.3f}")
    ax1.plot(ws, raw, "-o", color="#888", lw=1.3, ms=4, label="raw (open-loop drift)")
    ax1.plot(ws, frozen, "-s", color="#d62728", lw=1.5, ms=5, label="frozen (closed-loop, no cal)")
    ax1.plot(ws, cal, "-D", color="#1f77b4", lw=1.8, ms=5.5, label="cal (pixel-composite IEKF)")
    # shade floor-fired windows
    for w, fl in enumerate(floor):
        if fl:
            ax1.axvspan(w - 0.4, w + 0.4, color="orange", alpha=0.12, zorder=0)
    ax1.set_ylabel("RMSE (lower = better)")
    ax1.set_title(
        "§2.3 MRR recon — pixel-composite IEKF 10w smoke (1 seed, fabrication_scale)"
        f"\nconfig: B={128} · σ_pix=3.0 · iekf=3 · shrinkage",
        fontsize=10,
    )
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # bottom — recovery %
    colors = ["#1f77b4" if not fl else "#ff7f0e" for fl in floor]
    ax2.bar(ws, recovery, color=colors, edgecolor="k", lw=0.5, alpha=0.85)
    ax2.axhline(0, color="k", lw=0.5)
    ax2.axhline(100, color="k", ls=":", lw=0.8, alpha=0.5)
    ax2.set_ylabel("recovery %\n(raw→oracle)")
    ax2.set_xlabel("window")
    ax2.set_ylim(-5, 110)
    ax2.set_xticks(ws)
    ax2.grid(True, axis="y", alpha=0.3)
    # annotate mean
    ax2.text(
        0.02, 0.92,
        f"mean recovery = {recovery.mean():.1f}%   "
        f"last-window = {recovery[-1]:.1f}%   "
        f"floor-fired windows (orange) = {int(floor.sum())}/{n_w}",
        transform=ax2.transAxes, fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
    )
    fig.tight_layout()
    fig.savefig(OUT_TRAJ, dpi=140)
    print(f"wrote {OUT_TRAJ}")
    print(
        f"  raw mean={raw.mean():.3f} | frozen mean={frozen.mean():.3f}"
        f" | cal mean={cal.mean():.3f} | oracle={oracle:.3f}"
    )
    print(
        f"  last-window: raw={raw[-1]:.3f} frozen={frozen[-1]:.3f}"
        f" cal={cal[-1]:.3f} oracle={oracle:.3f}"
    )


def _save_recon_strip(data: dict) -> None:
    """Generate [frozen | cal | oracle] reconstructions at w=n_w-1.

    We don't have the z vectors per-window saved, so we re-derive them by
    replaying the drift/control stream with the same seeds as run_recon.
    Simpler approach: use the RMSE numbers from the JSON to annotate each
    row, and for the images themselves we run the model at:
      - oracle: z = z_ref (ckpt's ideal_params)
      - frozen / cal: we don't have z saved, so we approximate by using
        z_ref + unknown_drift. Skip the image grid if z not available;
        emit trajectory-only for now.
    """
    # With only the JSON we cannot re-derive the exact z at each window
    # (that requires re-running run_recon with all RNG streams aligned).
    # Emit a textual note; leave the image-strip generation to a separate
    # run that dumps z per-window.
    print(
        "  NOTE: per-window z vectors are not persisted in the JSON, so a "
        "3-row recon strip at w=last requires re-running with a θ-dump hook. "
        "Skipping strip for now — trajectory plot is the primary §2.3 figure."
    )


def main() -> None:
    data = json.loads(RESULT_JSON.read_text())
    plot_trajectory(data)
    _save_recon_strip(data)


if __name__ == "__main__":
    main()

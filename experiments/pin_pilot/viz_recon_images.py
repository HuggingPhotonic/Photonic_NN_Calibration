"""Render reconstruction images at oracle / uncal / cal for selected drift windows.

Complements `viz_local_smoke_recon.py` (scalar dashboard) by showing the
actual decoded 4×4 grayscale images. The §2.3 paper figure for the
regression task lives here: side-by-side panels of the same 6 test
images at oracle / uncal / cal across multiple drift windows make the
recovery visually unambiguous.

Approach
--------
The smoke JSON only stores per-window scalars, not the latent vectors.
Re-runs the calibration loop programmatically using the same helpers as
`smoke_10w_recon`, with the same seeds. VI uses a smaller `--vi-max-steps`
(default 300) to keep the viz cheap; cal-RMSE is qualitatively the same
as the original 1000-step smoke.

Usage:
    PYTHONPATH=. python -m experiments.pin_pilot.viz_recon_images \
        --output-dir experiments/pin_pilot/artifacts/local_smoke_10w_recon \
        --target-windows 0,4,7,9 \
        --n-samples 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

_WORKTREE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_WORKTREE_ROOT))

from experiments.pin_pilot.smoke_10w_recon import (  # noqa: E402
    DATASET_KEEP_MAPS,
    PRIOR_MODE_MAP,
    REGIME_SCALES,
    FourClassReconDataset,
    _build_prior_with_inflation,
    _load_recon_model,
    _materialise,
    sample_ar1_drift,
    sample_probe_batch,
    shrinkage_correction,
    run_vi_recon_composite,
)
from src.calibrator.base import ELBOTolerance  # noqa: E402
from src.calibrator.pin_hybrid import (  # noqa: E402
    PaperDevicePINChipConfig,
    pin_pack_params,
)
from src.priors.modes import build_prior_spec  # noqa: E402
from src.priors.pin_hybrid_scales import build_pin_drift_tensors  # noqa: E402
from src.tasks.pin_reconstruction import (  # noqa: E402
    evaluate_pin_reconstruction,
    pin_recon_flat_forward,
)

mpl.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150,
    "font.size": 8.5, "axes.titlesize": 9,
    "axes.labelsize": 8, "legend.fontsize": 7,
})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        default=Path("experiments/pin_pilot/artifacts/local_smoke_10w_recon"))
    parser.add_argument("--ckpt-path", type=Path,
                        default=Path("data/pin/ckpt_fashion_mnist4_recon/fashion_mnist4_recon_best.pt"))
    parser.add_argument("--fashion-root", type=Path,
                        default=Path("/Users/fans/code/Photonic neural network deployment reliability/datasets/FashionMNIST/raw"))
    parser.add_argument("--target-windows", type=str, default="0,4,7,9",
                        help="Comma-separated window indices to render.")
    parser.add_argument("--n-samples", type=int, default=6)
    parser.add_argument("--n-windows", type=int, default=10)
    parser.add_argument("--val-n", type=int, default=512)
    parser.add_argument("--vi-max-steps", type=int, default=300,
                        help="Smaller than the smoke (1000) to keep the viz cheap; "
                             "cal-RMSE is qualitatively the same.")
    parser.add_argument("--vi-nmc", type=int, default=4)
    parser.add_argument("--probe-n", type=int, default=64)
    parser.add_argument("--probe-sigma", type=float, default=1e-2)
    parser.add_argument("--label-sigma", type=float, default=0.1)
    parser.add_argument("--init-log-std", type=float, default=-3.5)
    parser.add_argument("--regime", default="transient")
    parser.add_argument("--prior-mode", default="fab")
    parser.add_argument("--fab-std-mzi", type=float, default=5e-3)
    parser.add_argument("--fab-std-mrr", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--drift-seed-base", type=int, default=4242)
    parser.add_argument("--val-seed-base", type=int, default=1717)
    parser.add_argument("--vi-seed-base", type=int, default=7777)
    parser.add_argument("--probe-seed-base", type=int, default=3131)
    parser.add_argument("--probe-obs-seed-base", type=int, default=5151)
    parser.add_argument("--sample-seed", type=int, default=20260425)
    args = parser.parse_args()

    target_windows = [int(x) for x in args.target_windows.split(",")]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cfg = PaperDevicePINChipConfig(
        coeff_path=str(_WORKTREE_ROOT / "data" / "pin" / "coefficient.mat"),
    )
    model = _load_recon_model(args.ckpt_path, cfg)
    z_ref, spec = pin_pack_params(model)
    n_mzi, n_mrr = spec.n_mzi_total, spec.n_mrr

    # Test data + sample selection.
    keep_map = DATASET_KEEP_MAPS["fashion_mnist"]
    ds = FourClassReconDataset(
        args.fashion_root, train=False, keep_map=keep_map,
        image_size=int(model.image_size),
    )
    test_x_in, test_x_tgt, test_y = _materialise(ds)
    sample_rng = torch.Generator().manual_seed(args.sample_seed)
    # Pick `n_samples` test images, balanced across the 4 classes when possible.
    # Round-robin pick so all 4 classes are represented before doubling up.
    per_class = max(1, (args.n_samples + 3) // 4)
    by_class = []
    for cls in range(4):
        idx = torch.where(test_y == cls)[0]
        if idx.numel() == 0:
            by_class.append([])
            continue
        pick = idx[torch.randperm(idx.numel(), generator=sample_rng)[: per_class]]
        by_class.append(pick.tolist())
    sel: list[int] = []
    for k in range(per_class):
        for cls in range(4):
            if k < len(by_class[cls]):
                sel.append(by_class[cls][k])
            if len(sel) >= args.n_samples:
                break
        if len(sel) >= args.n_samples:
            break
    sel = sel[: args.n_samples]
    sample_x_in = test_x_in[sel]
    sample_x_tgt = test_x_tgt[sel]
    sample_y = test_y[sel]
    class_names = {0: "T-shirt", 1: "Trouser", 5: "Sandal", 9: "Ankle-boot"}
    inv_keep = {v: k for k, v in keep_map.items()}
    sample_labels = [class_names[inv_keep[int(y)]] for y in sample_y]
    print(f"Sample selection ({args.n_samples}): {sample_labels}")

    # Drift trajectory.
    mzi_scale, mrr_scale = REGIME_SCALES[args.regime]
    drift = build_pin_drift_tensors(
        n_mzi=n_mzi, n_mrr=n_mrr, mzi_scale=mzi_scale, mrr_scale=mrr_scale,
        dtype=torch.float64,
    )
    fab_std = torch.cat([
        torch.full((n_mzi,), float(args.fab_std_mzi), dtype=torch.float64),
        torch.full((n_mrr,), float(args.fab_std_mrr), dtype=torch.float64),
    ])
    drift_rng = torch.Generator().manual_seed(args.drift_seed_base + args.seed)
    val_rng = torch.Generator().manual_seed(args.val_seed_base + args.seed)
    vi_gen = torch.Generator().manual_seed(args.vi_seed_base + args.seed)
    probe_obs_rng = torch.Generator().manual_seed(args.probe_obs_seed_base + args.seed)
    traj = sample_ar1_drift(
        rho_vec=drift.rho, step_std=drift.drift_std,
        n_windows=args.n_windows, rng=drift_rng,
    )
    val_idx = torch.randperm(test_x_in.shape[0], generator=val_rng)[: args.val_n]
    val_x = test_x_in[val_idx]
    val_target = test_x_tgt[val_idx]
    val_scale = float(
        val_x.reshape(val_x.shape[0], -1).abs().pow(2).sum(-1).sqrt().mean().item()
    )
    probe_x = sample_probe_batch(
        n_probes=args.probe_n, probe_seed=args.probe_seed_base + args.seed,
        dtype=torch.complex128, target_scale=val_scale,
    )

    # Oracle reconstructions (one-shot, used in every panel).
    with torch.no_grad():
        recon_oracle = pin_recon_flat_forward(model, z_ref, sample_x_in, spec)
        m_oracle_full = evaluate_pin_reconstruction(
            model, test_x_in, test_x_tgt, z=z_ref, spec=spec,
        )

    # Per-window cal loop. We MUST step through every window so the rng
    # streams replicate the smoke; we only collect reconstruction images
    # for the target windows.
    prior_mode_enum = PRIOR_MODE_MAP[args.prior_mode]
    panel_data = {}  # w -> dict with recon_uncal/recon_cal/metrics
    for w in range(args.n_windows):
        z_true = z_ref + traj[w]
        prior_mean = z_ref.clone()
        prior_std = _build_prior_with_inflation(
            prior_mean=z_ref, fab_std=fab_std, window_index=w,
            rho_vec=drift.rho, step_std=drift.drift_std,
        )
        prior = build_prior_spec(prior_std.clone(), mode=prior_mode_enum, mean=prior_mean.clone())

        with torch.no_grad():
            probe_recon_true = pin_recon_flat_forward(model, z_true, probe_x, spec)
        noise = torch.randn(probe_recon_true.shape, generator=probe_obs_rng,
                            dtype=probe_recon_true.dtype)
        probe_obs = probe_recon_true + float(args.probe_sigma) * noise

        if w not in target_windows:
            print(f"  w={w:2d} | drift_l2={traj[w].norm().item():.3f}  (skip VI)")
            continue

        tolerance = ELBOTolerance(
            rel_tol=1e-3, patience_steps=10, min_steps=30,
            max_steps=int(args.vi_max_steps), smoothing=10,
        )
        posterior = run_vi_recon_composite(
            model=model, spec=spec, prior=prior,
            val_x=val_x, val_target=val_target,
            label_sigma=float(args.label_sigma),
            probe_x=probe_x, probe_obs=probe_obs,
            probe_sigma=float(args.probe_sigma),
            tolerance=tolerance,
            init_log_std=float(args.init_log_std),
            lr=3e-3, n_mc=int(args.vi_nmc), vi_generator=vi_gen,
        )
        z_hat = posterior.mean.detach()
        post_std = posterior.std.detach()
        z_cal, _ = shrinkage_correction(
            z_true=z_true, z_ref=z_ref, z_hat=z_hat,
            post_std=post_std, effective_prior_std=prior_std,
        )

        with torch.no_grad():
            recon_uncal = pin_recon_flat_forward(model, z_true, sample_x_in, spec)
            recon_cal = pin_recon_flat_forward(model, z_cal, sample_x_in, spec)
            m_u = evaluate_pin_reconstruction(model, test_x_in, test_x_tgt, z=z_true, spec=spec)
            m_c = evaluate_pin_reconstruction(model, test_x_in, test_x_tgt, z=z_cal, spec=spec)

        rec_frac = ((m_u["rmse"] - m_c["rmse"]) /
                    max(m_u["rmse"] - m_oracle_full["rmse"], 1e-9))
        panel_data[w] = {
            "recon_uncal": recon_uncal.cpu().numpy(),
            "recon_cal": recon_cal.cpu().numpy(),
            "rmse_uncal": float(m_u["rmse"]),
            "rmse_cal": float(m_c["rmse"]),
            "psnr_uncal": float(m_u["psnr"]),
            "psnr_cal": float(m_c["psnr"]),
            "drift_l2": float(traj[w].norm().item()),
            "rec_frac": float(rec_frac),
        }
        print(f"  w={w:2d} | drift_l2={traj[w].norm().item():.3f}  "
              f"uncal={m_u['rmse']:.4f}  cal={m_c['rmse']:.4f}  rec={rec_frac*100:5.1f}%")

    # ----------------- Render figure -----------------
    n_w = len(target_windows)
    n_row_per_w = 3  # uncal / cal (oracle is shared across the figure)
    # Layout: rows = (target | oracle) + n_w * 2 (uncal_w + cal_w)
    rows = 2 + 2 * n_w
    cols = args.n_samples
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.4))
    if rows == 1:
        axes = axes[None, :]

    def _imshow(ax, im, title=None, cmap="gray", vmin=0, vmax=1):
        ax.imshow(im.squeeze(), cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks([]); ax.set_yticks([])
        if title is not None:
            ax.set_title(title, fontsize=8)

    target_np = sample_x_tgt.cpu().numpy()
    oracle_np = recon_oracle.cpu().numpy()

    # Row 0: targets.
    for c in range(cols):
        _imshow(axes[0, c], target_np[c], title=sample_labels[c])
    axes[0, 0].set_ylabel("target", fontsize=9)
    # Row 1: oracle.
    for c in range(cols):
        _imshow(axes[1, c], oracle_np[c])
    axes[1, 0].set_ylabel(
        f"oracle\nrmse={m_oracle_full['rmse']:.3f}\npsnr={m_oracle_full['psnr']:.1f}dB",
        fontsize=8,
    )

    # Per-window rows: uncal then cal.
    for wi, w in enumerate(target_windows):
        if w not in panel_data:
            continue
        pd = panel_data[w]
        r_u = 2 + 2 * wi
        r_c = 2 + 2 * wi + 1
        for c in range(cols):
            _imshow(axes[r_u, c], pd["recon_uncal"][c])
            _imshow(axes[r_c, c], pd["recon_cal"][c])
        axes[r_u, 0].set_ylabel(
            f"uncal w={w}\ndrift={pd['drift_l2']:.2f}\nrmse={pd['rmse_uncal']:.3f}",
            fontsize=8, color="#c62828",
        )
        axes[r_c, 0].set_ylabel(
            f"cal w={w}\nrec={pd['rec_frac']*100:.0f}%\nrmse={pd['rmse_cal']:.3f}",
            fontsize=8, color="#2e7d32",
        )

    fig.suptitle(
        f"PIN-FashionMNIST §2.3 RECON — reconstruction images at oracle / uncal / cal "
        f"(local 10w × 1 seed; vi_max={args.vi_max_steps})",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = args.output_dir / "viz_recon_images.png"
    plt.savefig(out_path, bbox_inches="tight")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

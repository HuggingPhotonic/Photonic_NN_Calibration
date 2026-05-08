"""10-window Brownian-drift smoke for Hybrid PCNN with Bayesian calibration.

Three-line contract (mirrors `experiments/mrr_pilot/run.py` style):

  * oracle[w] = acc at z_ref (no drift) — upper bound
  * uncal[w]  = acc at z_ref + cum_drift (no correction) — lower bound
  * cal[w]    = acc at z_cal = z_true + w · (z_ref - z_hat), where z_hat is
                the per-ring posterior mean from eye-basis probes and w is
                the per-coord Kalman shrinkage gain σ_pri²/(σ_pri² + σ_post²)

Observation model:
  Per-ring eye-basis probe. For each of the 3136 rings we observe the signed
  weight F_i = T_drop(θ_i) − T_through(θ_i) with Gaussian read noise σ_obs.
  This is the cheapest identifiable probe protocol — one-hot input per ring,
  balanced photodetection on drop/through ports. F_i depends only on z_i, so
  the 3136-D likelihood factorizes → mean-field VI is essentially exact.

Inference:
  PCNNKernelCalibrator (src/calibrator/pcnn.py) fitted as a single 3136-ring
  "mega-bank" (wavelength grid = 49-λ grid tiled 64× across Cout filters).
  Mathematically equivalent to 64 independent 49-dim problems but runs as
  one vectorised VI pass per window.

Prior:
  Per-window independent (no Kalman chaining across windows in this smoke):
  z ~ N(z_ref, σ_cum(w)²)  with  σ_cum(w) = step_std · √(w+1).
  A chained relay is a straightforward extension (see TransitionMode in
  src/priors/modes.py) — we start with FROZEN-equivalent to keep the
  per-window call site identical to MRR-Hybrid.

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot.smoke_10w_cal \
        --checkpoint outputs/pcnn_pilot_hybrid/classifier.pt \
        --output-dir outputs/pcnn_pilot_hybrid/smoke_10w_cal
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.calibrator import build_pcnn_conv_topology
from src.calibrator.base import ELBOTolerance, JointObservation
from src.calibrator.pcnn import (
    PCNNBankTopology,
    PCNNKernelCalibrator,
    pcnn_bank_weight_vector,
)
from src.likelihood.joint import NoiseModel
from src.priors.modes import PriorMode, PriorSpec
from src.tasks.classification.pcnn_mnist import HybridPCNNClassifier
from src.tasks.mnist_classification import (
    evaluate_accuracy,
    load_mnist_subset,
    shrinkage_correction,
)


def sample_brownian_drift(
    step_std: float, n_params: int, n_windows: int, rng: torch.Generator
) -> torch.Tensor:
    """cum[w] = Σ_{k≤w} step_std · ε_k — returns (n_windows, n_params)."""
    traj = torch.empty(n_windows, n_params)
    cum = torch.zeros(n_params)
    for w in range(n_windows):
        eps = torch.randn(n_params, generator=rng)
        cum = cum + step_std * eps
        traj[w] = cum
    return traj


def calibrate_window(
    bank_topo: PCNNBankTopology,
    z_true: torch.Tensor,
    z_ref: torch.Tensor,
    prior_std: torch.Tensor,
    obs_sigma: float,
    obs_gen: torch.Generator,
    vi_lr: float,
    vi_nmc: int,
    vi_max_steps: int,
    vi_gen: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Fit mean-field VI posterior over all rings, apply shrinkage, return z_cal."""
    with torch.no_grad():
        F_true = pcnn_bank_weight_vector(bank_topo, z_true)
    F_obs = F_true + obs_sigma * torch.randn(F_true.shape[-1], generator=obs_gen)

    obs = JointObservation(
        intensity_mean=F_obs,
        intensity_var=torch.full_like(F_obs, obs_sigma ** 2),
    )
    noise = NoiseModel(intensity_sigma=torch.tensor(obs_sigma))
    calibrator = PCNNKernelCalibrator(
        topology=bank_topo,
        noise=noise,
        prior_mean_fab=z_ref.clone(),
        prior_std_fab=prior_std.clone(),
    )
    prior = PriorSpec(
        mode=PriorMode.WEAK_GAUSSIAN,
        mean=z_ref.clone(),
        std=prior_std.clone(),
    )
    tolerance = ELBOTolerance(
        rel_tol=1e-3,
        patience_steps=10,
        min_steps=30,
        max_steps=vi_max_steps,
        smoothing=10,
    )
    posterior = calibrator.fit_window(
        obs, prior, tolerance, lr=vi_lr, n_mc=vi_nmc, vi_generator=vi_gen
    )
    z_hat = posterior.mean.detach()
    post_std = posterior.std.detach()
    z_cal, shrink_w = shrinkage_correction(
        z_true=z_true,
        z_ref=z_ref,
        z_hat=z_hat,
        post_std=post_std,
        effective_prior_std=prior_std,
    )
    return {
        "z_cal": z_cal,
        "z_hat": z_hat,
        "post_std": post_std,
        "shrink_w": shrink_w,
        "F_obs": F_obs,
        "vi_report": posterior.convergence,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=str, default="dataset_tmp")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-windows", type=int, default=10)
    parser.add_argument("--test-n", type=int, default=2000)
    parser.add_argument("--step-std-rad", type=float, default=0.03)
    parser.add_argument("--obs-sigma", type=float, default=0.01)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--drift-seed-base", type=int, default=4242)
    parser.add_argument("--obs-seed-base", type=int, default=9999)
    parser.add_argument("--vi-seed-base", type=int, default=7777)
    parser.add_argument("--vi-lr", type=float, default=5e-3)
    parser.add_argument("--vi-nmc", type=int, default=4)
    parser.add_argument("--vi-max-steps", type=int, default=500)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ckpt["architecture"] != "HybridPCNNClassifier":
        raise ValueError(f"expected HybridPCNNClassifier, got {ckpt['architecture']}")
    K = int(ckpt["kernel_size"])
    Cout = int(ckpt["out_channels"])
    n_classes = int(ckpt["n_classes"])
    acc_ckpt = float(ckpt["accuracy_ideal"])
    print(
        f"loaded {args.checkpoint}: K={K} Cout={Cout} n_classes={n_classes} "
        f"acc_ideal={acc_ckpt:.3f} photonic={ckpt['photonic_trainable']}"
    )

    topology = build_pcnn_conv_topology(
        in_channels=1, out_channels=Cout, kernel_size=K, padding=K // 2
    )
    model = HybridPCNNClassifier(topology, n_classes=n_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    z_ref = model.ideal_params.detach().clone()
    n_params = z_ref.numel()
    N_per_bank = topology.n_weights_per_kernel  # Cin·K·K
    assert n_params == Cout * N_per_bank, (
        f"n_params mismatch: {n_params} != {Cout}*{N_per_bank}"
    )

    # Mega-bank topology: replicate the 49-λ grid 64× for a flat 3136-ring view.
    # Each ring's physics is identical to the corresponding (bank, slot) in the
    # conv topology, so pcnn_bank_weight_vector(mega, z) == flatten of
    # pcnn_conv_weight_matrix(conv, z).
    bank_topo = PCNNBankTopology(
        n_weights=n_params,
        physics=topology.physics,
        lambda_grid_m=topology.lambda_grid_m.repeat(Cout),
    )

    test_data = load_mnist_subset(
        args.dataset_root, train=False, n_samples=args.test_n,
        seed=ckpt["pretrain_seed"],
    )
    acc_oracle = evaluate_accuracy(model, test_data, z_ref)
    print(f"oracle acc (z_ref) = {acc_oracle:.4f}  (ckpt {acc_ckpt:.4f})")

    results = {
        "checkpoint": str(args.checkpoint),
        "architecture": ckpt["architecture"],
        "kernel_size": K,
        "out_channels": Cout,
        "n_classes": n_classes,
        "n_params_photonic": n_params,
        "N_per_bank": N_per_bank,
        "accuracy_oracle": float(acc_oracle),
        "n_windows": args.n_windows,
        "step_std_rad": args.step_std_rad,
        "obs_sigma": args.obs_sigma,
        "n_seeds": args.n_seeds,
        "drift_seed_base": args.drift_seed_base,
        "vi_lr": args.vi_lr,
        "vi_nmc": args.vi_nmc,
        "vi_max_steps": args.vi_max_steps,
        "test_n": int(args.test_n),
        "seeds": [],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    for sid in range(args.n_seeds):
        drift_rng = torch.Generator().manual_seed(args.drift_seed_base + sid)
        obs_rng = torch.Generator().manual_seed(args.obs_seed_base + sid)
        vi_gen = torch.Generator().manual_seed(args.vi_seed_base + sid)

        traj = sample_brownian_drift(
            args.step_std_rad, n_params, args.n_windows, drift_rng
        )
        per_window = []
        for w in range(args.n_windows):
            z_true = z_ref + traj[w]
            cum_std = args.step_std_rad * ((w + 1) ** 0.5)
            prior_std = torch.full((n_params,), cum_std)
            out = calibrate_window(
                bank_topo, z_true, z_ref, prior_std,
                args.obs_sigma, obs_rng,
                args.vi_lr, args.vi_nmc, args.vi_max_steps, vi_gen,
            )
            z_cal = out["z_cal"]
            z_hat = out["z_hat"]
            post_std = out["post_std"]
            shrink_w = out["shrink_w"]
            vi_report = out["vi_report"]

            acc_u = evaluate_accuracy(model, test_data, z_true)
            acc_c = evaluate_accuracy(model, test_data, z_cal)
            rec = {
                "window": int(w),
                "cum_step_std_rad": float(cum_std),
                "drift_l2": float(traj[w].norm().item()),
                "posterior_mean_shift_l2": float((z_hat - z_ref).norm().item()),
                "residual_true_minus_hat_l2": float((z_true - z_hat).norm().item()),
                "post_std_mean": float(post_std.mean().item()),
                "shrink_w_mean": float(shrink_w.mean().item()),
                "accuracy_oracle": float(acc_oracle),
                "accuracy_uncal": float(acc_u),
                "accuracy_cal": float(acc_c),
                "delta_cal_vs_uncal": float(acc_c - acc_u),
                "delta_cal_vs_oracle": float(acc_c - acc_oracle),
                "vi_converged": bool(getattr(vi_report, "converged", False)),
                "vi_steps": int(getattr(vi_report, "steps", -1)),
            }
            per_window.append(rec)
            print(
                f"  seed={sid} w={w:2d} "
                f"uncal={acc_u:.4f} cal={acc_c:.4f} oracle={acc_oracle:.4f} "
                f"Δc-u={acc_c - acc_u:+.4f} "
                f"w̄={shrink_w.mean().item():.2f} "
                f"vi_steps={rec['vi_steps']}"
            )
        results["seeds"].append(
            {"seed": int(args.drift_seed_base + sid), "windows": per_window}
        )

    # Per-window summary across seeds
    summary = []
    for w in range(args.n_windows):
        us = [s["windows"][w]["accuracy_uncal"] for s in results["seeds"]]
        cs = [s["windows"][w]["accuracy_cal"] for s in results["seeds"]]
        u_mean = sum(us) / len(us)
        c_mean = sum(cs) / len(cs)
        # recovered_frac: fraction of uncal→oracle gap closed by cal
        denom = acc_oracle - u_mean
        rec_frac = (c_mean - u_mean) / denom if abs(denom) > 1e-9 else 0.0
        summary.append(
            {
                "window": int(w),
                "uncal_mean": float(u_mean),
                "uncal_min": float(min(us)),
                "uncal_max": float(max(us)),
                "cal_mean": float(c_mean),
                "cal_min": float(min(cs)),
                "cal_max": float(max(cs)),
                "delta_cal_vs_uncal_mean": float(c_mean - u_mean),
                "recovered_frac_of_uncal_oracle_gap": float(rec_frac),
            }
        )
    results["summary"] = summary

    out_json = args.output_dir / "smoke_10w_cal.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_json}")

    print(
        "\nwindow  uncal    cal      oracle   Δ(c-u)   rec%%"
    )
    for r in summary:
        print(
            f"  w{r['window']:2d}   {r['uncal_mean']:.4f}  {r['cal_mean']:.4f}  "
            f"{acc_oracle:.4f}  {r['delta_cal_vs_uncal_mean']:+.4f}  "
            f"{r['recovered_frac_of_uncal_oracle_gap']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()

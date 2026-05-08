"""10-window Brownian-drift smoke for the Hybrid PCNN classifier.

Minimal drift arc — does NOT yet fit a Bayesian calibrator; that is the
follow-up once the drift-damage curve is quantified. Current outputs:

  * oracle[w] = accuracy when the 3136 photonic detunes stay at z_ref
                (pretrained state). Should be flat at the pretrain acc.
  * uncal[w]  = accuracy when detunes drift by a Brownian path with
                step σ = `drift.theta_step_std_rad` per window, no
                correction applied. Curve shows the drift-damage signal.

The Linear(64, 10) head is FROZEN — drift acts only on the 3136 photonic
detunes, so the cal/uncal/oracle delta is a pure photonic-state contrast
(consistent with §2.3 pilot convention).

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot.smoke_10w_drift \
        --checkpoint outputs/pcnn_pilot_hybrid/classifier.pt \
        --output-dir outputs/pcnn_pilot_hybrid/smoke_10w
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.calibrator import build_pcnn_conv_topology
from src.tasks.classification.pcnn_mnist import HybridPCNNClassifier
from src.tasks.mnist_classification import (
    evaluate_accuracy,
    load_mnist_subset,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=str, default="dataset_tmp")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-windows", type=int, default=10)
    parser.add_argument("--test-n", type=int, default=2000)
    parser.add_argument("--step-std-rad", type=float, default=0.03)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--drift-seed-base", type=int, default=4242)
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
        f"loaded {args.checkpoint}: arch={ckpt['architecture']}  K={K} Cout={Cout}  "
        f"acc_ideal={acc_ckpt:.3f}  photonic/electronic="
        f"{ckpt['photonic_trainable']}/{ckpt['electronic_trainable']}"
    )

    topology = build_pcnn_conv_topology(
        in_channels=1, out_channels=Cout, kernel_size=K, padding=K // 2
    )
    model = HybridPCNNClassifier(topology, n_classes=n_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    z_ref = model.ideal_params.detach().clone()
    n_params = z_ref.numel()

    test_data = load_mnist_subset(
        args.dataset_root, train=False, n_samples=args.test_n, seed=ckpt["pretrain_seed"]
    )
    acc_oracle = evaluate_accuracy(model, test_data, z_ref)
    print(f"oracle test acc (z_ref) = {acc_oracle:.4f}  (ckpt reported {acc_ckpt:.4f})")

    results = {
        "checkpoint": str(args.checkpoint),
        "architecture": ckpt["architecture"],
        "kernel_size": K,
        "out_channels": Cout,
        "n_classes": n_classes,
        "n_params_photonic": n_params,
        "accuracy_oracle": float(acc_oracle),
        "n_windows": args.n_windows,
        "step_std_rad": args.step_std_rad,
        "n_seeds": args.n_seeds,
        "drift_seed_base": args.drift_seed_base,
        "test_n": int(args.test_n),
        "seeds": [],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    for seed_id in range(args.n_seeds):
        rng = torch.Generator().manual_seed(args.drift_seed_base + seed_id)
        traj = sample_brownian_drift(
            args.step_std_rad, n_params, args.n_windows, rng
        )  # (W, N)
        per_window = []
        for w in range(args.n_windows):
            z_uncal = z_ref + traj[w]
            acc_u = evaluate_accuracy(model, test_data, z_uncal)
            cum_step_std = args.step_std_rad * ((w + 1) ** 0.5)
            per_window.append(
                {
                    "window": int(w),
                    "cum_step_std_rad": float(cum_step_std),
                    "drift_l2": float(traj[w].norm().item()),
                    "accuracy_uncal": float(acc_u),
                    "accuracy_oracle": float(acc_oracle),
                    "delta_uncal_vs_oracle": float(acc_u - acc_oracle),
                }
            )
            print(
                f"  seed={seed_id}  w={w:2d}  drift_l2={traj[w].norm().item():6.3f}  "
                f"acc_uncal={acc_u:.4f}  Δ={acc_u - acc_oracle:+.4f}"
            )
        results["seeds"].append(
            {"seed": int(args.drift_seed_base + seed_id), "windows": per_window}
        )

    summary_per_w = []
    for w in range(args.n_windows):
        accs = [s["windows"][w]["accuracy_uncal"] for s in results["seeds"]]
        summary_per_w.append(
            {
                "window": int(w),
                "uncal_mean": float(sum(accs) / len(accs)),
                "uncal_min": float(min(accs)),
                "uncal_max": float(max(accs)),
            }
        )
    results["summary"] = summary_per_w

    out_json = args.output_dir / "smoke_10w_drift.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_json}")

    print("\nwindow  uncal_mean  uncal_min  uncal_max  Δ_vs_oracle")
    for row in summary_per_w:
        print(
            f"  w{row['window']:2d}   {row['uncal_mean']:.4f}    "
            f"{row['uncal_min']:.4f}    {row['uncal_max']:.4f}   "
            f"{row['uncal_mean'] - acc_oracle:+.4f}"
        )


if __name__ == "__main__":
    main()

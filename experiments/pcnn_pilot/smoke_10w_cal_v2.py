"""10-window PCNN calibrated smoke — v2 with **adapt** + **composite**.

Fixes the v1 failure (cal < uncal) by adding two levers that are the
PCNN analogues of the MRR-signed-hybrid amendments on the same
info-theoretic bottleneck:

  * **composite** (labels channel in VI): the ELBO observes classification
    log-likelihood on a held val subset (x_val, y_val), in addition to the
    per-ring F probes. Task gradients distinguish the two cos-basins of
    F(θ₀ + z) = F(θ₀ − z), so posterior locks onto the correct drift sign.

  * **adapt** (basis-aware shrinkage): instead of per-coord Kalman gain,
    project the correction residual (z_ref − z_hat) into the top-k task
    subspace P_T computed from the gradient covariance at z_current, and
    zero the orthogonal complement. Sign-ambiguous dims with low task
    sensitivity fall outside P_T → no amplification of drift in dead
    directions.

P_T is recomputed **every window** (dynamic task basis) — the P_T rotation
memo (2026-04-21) showed α_cross(P_T(w=9), P_T(w=0)) = 0.37, so a static
basis would mis-correct late-window drift. Computation: G_T(z_current) =
(1/N) Σ ∇_z L(x_i, y_i; z_current) (same)ᵀ  via autograd on the model
forward pass, then eigh + top-k with τ = 0.95 cumulative energy.

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot.smoke_10w_cal_v2 \
        --checkpoint outputs/pcnn_pilot_hybrid/classifier.pt \
        --output-dir outputs/pcnn_pilot_hybrid/smoke_10w_cal_v2
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.calibrator import build_pcnn_conv_topology
from src.calibrator.base import ELBOTolerance, JointObservation, _kl_diag_gaussian
from src.calibrator.pcnn import (
    PCNNBankTopology,
    pcnn_bank_weight_vector,
)
from src.inference.vi import fit_vi
from src.likelihood.joint import NoiseModel, joint_log_likelihood
from src.priors.modes import PriorMode, PriorSpec
from src.tasks.classification.pcnn_mnist import HybridPCNNClassifier
from src.tasks.mnist_classification import (
    basis_aware_shrinkage_correction,
    evaluate_accuracy,
    load_mnist_subset,
    shrinkage_correction,
)


def sample_brownian_drift(
    step_std: float, n_params: int, n_windows: int, rng: torch.Generator
) -> torch.Tensor:
    traj = torch.empty(n_windows, n_params)
    cum = torch.zeros(n_params)
    for w in range(n_windows):
        eps = torch.randn(n_params, generator=rng)
        cum = cum + step_std * eps
        traj[w] = cum
    return traj


def compute_task_basis(
    model: HybridPCNNClassifier,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    z_lin: torch.Tensor,
    *,
    n_samples: int,
    tau: float,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """P_T(z_lin) = top-k eigvecs of gradient-covariance G_T (1/N Σ g gᵀ).

    Matches task_recovery_pilot/run.py::_compute_task_basis. Uses CE loss
    per-sample gradients on a val subsample; top-k by cumulative energy τ.
    """
    n = min(int(n_samples), int(val_x.shape[0]))
    xs = val_x[:n]
    ys = val_y[:n]
    n_params = int(z_lin.numel())
    G = torch.zeros(n_params, n_params, dtype=torch.float64)
    for j in range(n):
        z = z_lin.detach().clone().to(torch.float32).requires_grad_(True)
        logits = model(xs[j : j + 1], params=z)
        loss = F.cross_entropy(logits, ys[j : j + 1])
        (g,) = torch.autograd.grad(loss, z)
        g64 = g.detach().to(torch.float64).view(-1, 1)
        G += g64 @ g64.T
    G = G / max(n, 1)
    eigvals, eigvecs = torch.linalg.eigh(G)
    order = torch.argsort(eigvals, descending=True)
    eigvals_desc = eigvals[order].clamp_min(0.0)
    eigvecs_desc = eigvecs[:, order]
    total = float(eigvals_desc.sum().item())
    if total <= 0.0:
        k = 1
    else:
        cum = torch.cumsum(eigvals_desc, dim=0) / total
        k = int((cum < tau).sum().item()) + 1
    k = max(k, 1)
    P_T = eigvecs_desc[:, :k].contiguous().to(torch.float32)
    info = {
        "k_task": int(k),
        "eig_top": eigvals_desc[: min(k, 8)].to(torch.float32).tolist(),
        "total_energy": total,
    }
    return P_T, info


def run_vi_composite(
    *,
    bank_topo: PCNNBankTopology,
    model: HybridPCNNClassifier,
    z_ref: torch.Tensor,
    z_true: torch.Tensor,
    val_x: torch.Tensor | None,
    val_y: torch.Tensor | None,
    prior_std: torch.Tensor,
    obs_sigma: float,
    obs_gen: torch.Generator,
    vi_gen: torch.Generator,
    vi_lr: float,
    vi_nmc: int,
    vi_max_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor]:
    """VI with intensity (F probes) + optional labels (CE on val) channel."""
    n_params = int(z_ref.numel())
    with torch.no_grad():
        F_true = pcnn_bank_weight_vector(bank_topo, z_true)
    F_obs = F_true + obs_sigma * torch.randn(n_params, generator=obs_gen)

    use_labels = val_x is not None and val_y is not None
    obs = JointObservation(
        intensity_mean=F_obs,
        intensity_var=torch.full_like(F_obs, obs_sigma ** 2),
        labels=(val_y if use_labels else None),
    )
    noise = NoiseModel(intensity_sigma=torch.tensor(obs_sigma))
    prior = PriorSpec(
        mode=PriorMode.WEAK_GAUSSIAN,
        mean=z_ref.clone(),
        std=prior_std.clone(),
    )

    init_mean = prior.mean.clone()
    init_log_std = torch.full_like(prior.std, math.log(0.1))

    def elbo_fn(q_mean: torch.Tensor, q_std: torch.Tensor) -> torch.Tensor:
        eps = torch.randn(
            (vi_nmc,) + q_mean.shape,
            device=q_mean.device,
            dtype=q_mean.dtype,
            generator=vi_gen,
        )
        lls = []
        for i in range(vi_nmc):
            z = q_mean + q_std * eps[i]
            pred_intensity = pcnn_bank_weight_vector(bank_topo, z)
            if use_labels:
                pred_logits = model(val_x, params=z)
            else:
                pred_logits = None
            ll = joint_log_likelihood(
                obs,
                predicted_label_logits=pred_logits,
                predicted_intensity=pred_intensity,
                predicted_probe=None,
                noise=noise,
            )
            lls.append(ll.total)
        ell = torch.stack(lls).mean()
        kl = _kl_diag_gaussian(q_mean, q_std, prior.mean, prior.std)
        return ell - kl

    tolerance = ELBOTolerance(
        rel_tol=1e-3,
        patience_steps=10,
        min_steps=30,
        max_steps=vi_max_steps,
        smoothing=10,
    )
    q_mean, q_std, report = fit_vi(init_mean, init_log_std, elbo_fn, tolerance, lr=vi_lr)
    return q_mean, q_std, report, F_obs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=str, default="dataset_tmp")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-windows", type=int, default=10)
    parser.add_argument("--test-n", type=int, default=2000)
    parser.add_argument("--val-n", type=int, default=512,
                        help="Val subset for composite labels + task-basis.")
    parser.add_argument("--step-std-rad", type=float, default=0.03)
    parser.add_argument("--obs-sigma", type=float, default=0.01)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--drift-seed-base", type=int, default=4242)
    parser.add_argument("--obs-seed-base", type=int, default=9999)
    parser.add_argument("--vi-seed-base", type=int, default=7777)
    parser.add_argument("--vi-lr", type=float, default=5e-3)
    parser.add_argument("--vi-nmc", type=int, default=4)
    parser.add_argument("--vi-max-steps", type=int, default=500)
    parser.add_argument("--composite-batch", type=int, default=256,
                        help="Samples used in VI labels channel per step.")
    parser.add_argument("--task-basis-batch", type=int, default=128,
                        help="Samples used to estimate P_T each window.")
    parser.add_argument("--task-basis-tau", type=float, default=0.95)
    parser.add_argument("--enable-composite", action="store_true",
                        help="Add labels channel to VI (default on).")
    parser.add_argument("--enable-adapt", action="store_true",
                        help="Use basis-aware shrinkage (default on).")
    parser.add_argument("--no-composite", dest="enable_composite",
                        action="store_false")
    parser.add_argument("--no-adapt", dest="enable_adapt",
                        action="store_false")
    parser.set_defaults(enable_composite=True, enable_adapt=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"flags: composite={args.enable_composite} adapt={args.enable_adapt}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ckpt["architecture"] != "HybridPCNNClassifier":
        raise ValueError(f"expected HybridPCNNClassifier, got {ckpt['architecture']}")
    K = int(ckpt["kernel_size"])
    Cout = int(ckpt["out_channels"])
    n_classes = int(ckpt["n_classes"])
    acc_ckpt = float(ckpt["accuracy_ideal"])

    topology = build_pcnn_conv_topology(
        in_channels=1, out_channels=Cout, kernel_size=K, padding=K // 2
    )
    model = HybridPCNNClassifier(topology, n_classes=n_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    # Freeze all Parameters so autograd.grad on (x, z) only touches z.
    for p in model.parameters():
        p.requires_grad_(False)
    z_ref = model.ideal_params.detach().clone()
    n_params = z_ref.numel()
    N_per_bank = topology.n_weights_per_kernel
    print(
        f"loaded {args.checkpoint}: K={K} Cout={Cout} "
        f"n_params={n_params} acc_ideal={acc_ckpt:.3f}"
    )

    bank_topo = PCNNBankTopology(
        n_weights=n_params,
        physics=topology.physics,
        lambda_grid_m=topology.lambda_grid_m.repeat(Cout),
    )

    # Val split: take val_n images from test_n that we DON'T use for oracle
    # accuracy. Keep test_n for acc eval.
    pretrain_seed = int(ckpt["pretrain_seed"])
    test_data = load_mnist_subset(
        args.dataset_root, train=False,
        n_samples=args.test_n, seed=pretrain_seed,
    )
    # Val from training split so we don't leak into test.
    val_data = load_mnist_subset(
        args.dataset_root, train=True,
        n_samples=args.val_n, seed=pretrain_seed + 1,
    )
    val_x, val_y = val_data.x, val_data.y

    acc_oracle = evaluate_accuracy(model, test_data, z_ref)
    print(f"oracle acc = {acc_oracle:.4f}  (ckpt {acc_ckpt:.4f})  val_n={args.val_n}")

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
        "val_n": int(args.val_n),
        "composite_batch": int(args.composite_batch),
        "task_basis_batch": int(args.task_basis_batch),
        "task_basis_tau": float(args.task_basis_tau),
        "enable_composite": bool(args.enable_composite),
        "enable_adapt": bool(args.enable_adapt),
        "vi_lr": args.vi_lr,
        "vi_nmc": args.vi_nmc,
        "vi_max_steps": args.vi_max_steps,
        "seeds": [],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    # Sub-batch for VI composite channel (smaller than val_n to keep per-step
    # autograd tractable with 3136 latents).
    comp_n = min(int(args.composite_batch), int(val_x.shape[0]))
    tb_n = min(int(args.task_basis_batch), int(val_x.shape[0]))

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

            # VI (composite if enabled)
            vi_val_x = val_x[:comp_n] if args.enable_composite else None
            vi_val_y = val_y[:comp_n] if args.enable_composite else None
            z_hat, post_std, vi_report, F_obs = run_vi_composite(
                bank_topo=bank_topo, model=model,
                z_ref=z_ref, z_true=z_true,
                val_x=vi_val_x, val_y=vi_val_y,
                prior_std=prior_std,
                obs_sigma=args.obs_sigma,
                obs_gen=obs_rng, vi_gen=vi_gen,
                vi_lr=args.vi_lr, vi_nmc=args.vi_nmc,
                vi_max_steps=args.vi_max_steps,
            )
            z_hat = z_hat.detach()
            post_std = post_std.detach()

            # Shrinkage (adapt if enabled)
            if args.enable_adapt:
                # P_T at z_hat — best available estimate of current state.
                P_T, pt_info = compute_task_basis(
                    model, val_x, val_y, z_hat,
                    n_samples=tb_n, tau=args.task_basis_tau,
                )
                z_cal, sh_info = basis_aware_shrinkage_correction(
                    z_true=z_true, z_ref=z_ref, z_hat=z_hat,
                    post_std=post_std,
                    effective_prior_std=prior_std,
                    P_T=P_T, ortho_mode="zero",
                )
                k_task = int(pt_info["k_task"])
                frac_in_T = float(sh_info.get("frac_energy_in_T", 0.0))
                shrink_w_mean = None  # basis-aware doesn't produce scalar gain
            else:
                z_cal, shrink_w = shrinkage_correction(
                    z_true=z_true, z_ref=z_ref, z_hat=z_hat,
                    post_std=post_std,
                    effective_prior_std=prior_std,
                )
                k_task = None
                frac_in_T = None
                shrink_w_mean = float(shrink_w.mean().item())

            acc_u = evaluate_accuracy(model, test_data, z_true)
            acc_c = evaluate_accuracy(model, test_data, z_cal)

            rec = {
                "window": int(w),
                "cum_step_std_rad": float(cum_std),
                "drift_l2": float(traj[w].norm().item()),
                "posterior_mean_shift_l2": float((z_hat - z_ref).norm().item()),
                "residual_true_minus_hat_l2": float((z_true - z_hat).norm().item()),
                "post_std_mean": float(post_std.mean().item()),
                "accuracy_oracle": float(acc_oracle),
                "accuracy_uncal": float(acc_u),
                "accuracy_cal": float(acc_c),
                "delta_cal_vs_uncal": float(acc_c - acc_u),
                "delta_cal_vs_oracle": float(acc_c - acc_oracle),
                "vi_converged": bool(getattr(vi_report, "converged", False)),
                "vi_steps": int(getattr(vi_report, "steps_taken", -1)),
                "k_task": k_task,
                "frac_energy_in_T": frac_in_T,
                "shrink_w_mean": shrink_w_mean,
            }
            per_window.append(rec)
            adapt_str = f"k={k_task} frac_T={frac_in_T:.2f}" if args.enable_adapt else f"w̄={shrink_w_mean:.2f}"
            print(
                f"  seed={sid} w={w:2d} "
                f"uncal={acc_u:.4f} cal={acc_c:.4f} "
                f"Δc-u={acc_c - acc_u:+.4f}  {adapt_str}  vi={rec['vi_steps']}"
            )

        results["seeds"].append(
            {"seed": int(args.drift_seed_base + sid), "windows": per_window}
        )

    # Summary per window across seeds
    summary = []
    for w in range(args.n_windows):
        us = [s["windows"][w]["accuracy_uncal"] for s in results["seeds"]]
        cs = [s["windows"][w]["accuracy_cal"] for s in results["seeds"]]
        u_mean = sum(us) / len(us)
        c_mean = sum(cs) / len(cs)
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

    tag = (
        ("composite" if args.enable_composite else "nocomp")
        + "_"
        + ("adapt" if args.enable_adapt else "noadapt")
    )
    out_json = args.output_dir / f"smoke_10w_cal_v2_{tag}.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_json}  ({tag})")

    print("\nwindow  uncal    cal      oracle   Δ(c-u)   rec%%")
    for r in summary:
        print(
            f"  w{r['window']:2d}   {r['uncal_mean']:.4f}  {r['cal_mean']:.4f}  "
            f"{acc_oracle:.4f}  {r['delta_cal_vs_uncal_mean']:+.4f}  "
            f"{r['recovered_frac_of_uncal_oracle_gap']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()

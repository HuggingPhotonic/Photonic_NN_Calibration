"""TODO(legacy-cleanup): currently imports ClementsMNISTClassifier (removed).
Port to HybridClementsClassifier before next layerwise analysis run.

Method G: layer-wise drift parameterization + cautious controller.

Ports two ideas from the old project
(`online_calibration/online_bayes_clements_classification_mnist_v10.py`):

  1. **Layer-wise latent**: VI optimizes a 32-dim drift (16 layers x
     {θ, φ}) instead of 240 per-MZI phases. Expansion to per-MZI via
     `mzi_to_layer` indexing. Justification: Brownian drift is
     empirically low-dimensional (thermal / mechanical modes couple
     whole layers), so collapsing to 32 dims dramatically reduces the
     null space and tightens the posterior.

  2. **Cautious controller**: deadzone `ReLU(|μ| - 0.5σ)` + per-step
     clamp (±0.10 rad) replacing plain James-Stein shrinkage. Prevents
     the controller from acting on noisy posteriors (the failure mode
     that crashed v2 at w=2: cal = 0.24 < uncal = 0.45).

This eval runs OPEN-LOOP against a baseline json (z_true trajectory
fixed by the intensity VI baseline), so that any accuracy delta is
attributable only to VI parameterization + controller policy — the
drift sequence itself is identical. This mirrors `eval_phase_sensitive.py`
open-loop convention.

Usage
-----
    python -m experiments.task_recovery_pilot.eval_layerwise \
        --config experiments/task_recovery_pilot/config_clements_mnist_ba_v2.yaml \
        --baseline-json outputs/task_recovery_ba_v2/seed_000.json \
        --seed 0 \
        --val-n 1024 --floor-tol-sigma 1.0 \
        --out-dir outputs/method_layerwise_ba_v2
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from src.calibrator.base import ELBOTolerance, _kl_diag_gaussian
from src.calibrator.clements import (
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)
from src.inference.vi import fit_vi
from src.tasks.mnist_classification import (
    ClementsMNISTClassifier,
    evaluate_accuracy,
    load_mnist_test_val_split,
)

from experiments.task_recovery_pilot.diagnostic_laplace import (
    build_fab_std_tensor,
)


# ----------------------------------------------------------------------
# Layer index helpers

def build_mzi_to_layer(mesh) -> torch.Tensor:
    """Index map [n_mzi] → layer id. For n_modes=16 returns tensor of
    shape (120,) with values in {0,...,15} matching ClementsMesh
    `pair_layers` iteration order (layer-major, intra-layer)."""
    idxs: list[int] = []
    for li, layer in enumerate(mesh.pair_layers):
        for _ in layer:
            idxs.append(li)
    return torch.tensor(idxs, dtype=torch.long)


def expand_layer_to_mzi(
    z_layer: torch.Tensor, mzi_to_layer: torch.Tensor, n_mzi: int
) -> torch.Tensor:
    """Expand (2*L,) layer-wise latent to (2*n_mzi,) per-MZI vector.

    z_layer packing: [θ_layer (L,), φ_layer (L,)]
    output packing:  [θ_mzi   (n_mzi,), φ_mzi  (n_mzi,)]
    """
    L = z_layer.numel() // 2
    theta_layer = z_layer[:L]
    phi_layer = z_layer[L:]
    theta_mzi = theta_layer[mzi_to_layer]
    phi_mzi = phi_layer[mzi_to_layer]
    return torch.cat([theta_mzi, phi_mzi], dim=0)


def reduce_mzi_to_layer(
    z_mzi: torch.Tensor, mzi_to_layer: torch.Tensor, n_layers: int
) -> torch.Tensor:
    """Average per-MZI values into per-layer means. Used to collapse
    fab_std (given per-MZI by the prior machinery) into layer-wise
    prior widths. Uses scatter_mean-like aggregation via bincount."""
    n_mzi = mzi_to_layer.numel()
    assert z_mzi.shape[0] == 2 * n_mzi
    theta = z_mzi[:n_mzi]
    phi = z_mzi[n_mzi:]
    # mean(theta) within each layer
    layer_counts = torch.bincount(mzi_to_layer, minlength=n_layers).float()
    theta_sum = torch.zeros(n_layers, dtype=z_mzi.dtype)
    phi_sum = torch.zeros(n_layers, dtype=z_mzi.dtype)
    theta_sum.scatter_add_(0, mzi_to_layer, theta)
    phi_sum.scatter_add_(0, mzi_to_layer, phi)
    theta_layer = theta_sum / layer_counts.clamp_min(1.0)
    phi_layer = phi_sum / layer_counts.clamp_min(1.0)
    return torch.cat([theta_layer, phi_layer], dim=0)


# ----------------------------------------------------------------------
# Layer-wise VI with intensity likelihood

def fit_layerwise_intensity_vi(
    *,
    mesh,
    input_field: torch.Tensor,
    z_ref: torch.Tensor,
    observation: torch.Tensor,  # (n_modes, n_modes) real intensity
    sigma_read: float,
    shot_coeff: float,
    mzi_to_layer: torch.Tensor,
    n_layers: int,
    prior_layer_mean: torch.Tensor,  # (2L,)
    prior_layer_std: torch.Tensor,   # (2L,)
    tolerance: ELBOTolerance,
    vi_generator: torch.Generator | None,
    lr: float,
    n_mc: int,
    init_std: float = 0.1,
):
    n_mzi = mesh.n_mzi
    latent_dim = 2 * n_layers

    init_mean = prior_layer_mean.detach().clone()
    init_log_std = torch.full_like(prior_layer_std, math.log(init_std))

    def elbo_fn(q_mean: torch.Tensor, q_std: torch.Tensor) -> torch.Tensor:
        eps = torch.randn(
            (n_mc, latent_dim),
            device=q_mean.device,
            dtype=q_mean.dtype,
            generator=vi_generator,
        )
        lls = []
        for i in range(n_mc):
            z_layer = q_mean + q_std * eps[i]
            z_drift = expand_layer_to_mzi(z_layer, mzi_to_layer, n_mzi)
            z_full = z_ref + z_drift
            U = clements_unitary(mesh, z_full)
            pred_int = intensity_from_unitary(U, input_field)
            # Gaussian likelihood with signal-dependent shot noise.
            # Matches run.py line 380-383: sigma_obs^2 = sigma_read^2 +
            # shot_coeff * I_clean (clamped non-negative).
            var = sigma_read * sigma_read + shot_coeff * pred_int.clamp_min(0.0)
            ll = -0.5 * ((pred_int - observation).pow(2) / var + var.log()).sum()
            lls.append(ll)
        ell = torch.stack(lls).mean()
        kl = _kl_diag_gaussian(q_mean, q_std, prior_layer_mean, prior_layer_std)
        return ell - kl

    mean, std, report = fit_vi(init_mean, init_log_std, elbo_fn, tolerance, lr=lr)
    return mean, std, report


# ----------------------------------------------------------------------
# Cautious controller (old project lines 1030-1044).

def cautious_control(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    n_layers: int,
    *,
    sigma_deadzone: float = 0.5,
    max_step_theta: float = 0.10,
    max_step_phi: float = 0.10,
) -> torch.Tensor:
    """Deadzone-gated, clamped per-step control.

    mu, sigma: (2L,) layer-wise posterior moments.
    Returns desired effective increment (2L,) to SUBTRACT from z_true
    to push toward z_ref.
    """
    sig = torch.relu(mu.abs() - sigma_deadzone * sigma)
    conf = torch.clamp(sig / (mu.abs() + 1e-8), 0.0, 1.0)
    desired = mu * conf
    desired[:n_layers] = torch.clamp(desired[:n_layers], -max_step_theta, max_step_theta)
    desired[n_layers:] = torch.clamp(desired[n_layers:], -max_step_phi, max_step_phi)
    return desired


# ----------------------------------------------------------------------
# Per-window driver

def _obs_generator(seed: int, obs_prime: int, window: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed * obs_prime + window)


def _block_rms(vec: torch.Tensor) -> float:
    return float(vec.pow(2).mean().sqrt().item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--baseline-json", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-n", type=int, default=1024)
    ap.add_argument("--floor-tol-sigma", type=float, default=1.0)
    ap.add_argument(
        "--sigma-deadzone", type=float, default=0.5,
        help="Cautious controller deadzone in units of σ.",
    )
    ap.add_argument(
        "--max-theta-step", type=float, default=0.10,
        help="Per-step layer-wise θ control clamp (rad).",
    )
    ap.add_argument(
        "--max-phi-step", type=float, default=0.30,
        help="Per-step layer-wise φ control clamp (rad). Larger than θ "
             "because phi drift is 12× larger per window (0.6 vs 0.05 rad).",
    )
    ap.add_argument(
        "--n-iter-max", type=int, default=3000,
        help="Hard max VI steps.",
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.baseline_json, "r", encoding="utf-8") as f:
        baseline_recs = json.load(f)

    seed_recs = sorted(
        (r for r in baseline_recs if r["seed"] == args.seed),
        key=lambda r: r["window"],
    )
    if not seed_recs:
        raise SystemExit(f"no baseline records for seed {args.seed}")

    n_modes = int(cfg["mesh"]["n_modes"])
    mesh = build_clements_mesh(n_modes)
    input_field = torch.eye(n_modes, dtype=torch.complex64)
    sigma_read = float(cfg["noise"]["intensity_sigma"])
    shot_coeff = float(cfg["noise"]["shot_coeff"])
    obs_prime = int(cfg["rng"]["obs_prime"])

    mzi_to_layer = build_mzi_to_layer(mesh)
    n_layers = len(mesh.pair_layers)
    latent_dim = 2 * n_layers
    print(
        f"mesh N={n_modes} n_mzi={mesh.n_mzi} n_layers={n_layers} "
        f"latent_dim={latent_dim} (vs per-MZI {mesh.n_params})"
    )

    fab_std = build_fab_std_tensor(mesh, cfg["prior"])  # (240,)
    fab_std_layer = reduce_mzi_to_layer(fab_std, mzi_to_layer, n_layers)
    print(
        f"fab_std_layer θ mean={fab_std_layer[:n_layers].mean():.4f}  "
        f"φ mean={fab_std_layer[n_layers:].mean():.4f}"
    )

    # --- Load ckpt + classifier -----------------------------------------
    ckpt_path = Path(cfg["pretrain_output"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt["mesh_n_modes"] != n_modes:
        raise SystemExit("ckpt mesh mismatch")
    task_cfg = cfg["task"]
    model = ClementsMNISTClassifier(
        mesh,
        hidden=int(task_cfg.get("hidden", 48)),
        n_classes=int(task_cfg.get("n_classes", 10)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    z_ref = model.ideal_params.detach().clone()
    pretrain_seed = int(ckpt["pretrain_seed"])
    test_data, val_data = load_mnist_test_val_split(
        task_cfg["dataset_root"],
        test_n=int(task_cfg["test_n"]),
        val_n=int(args.val_n),
        seed=pretrain_seed,
    )
    acc_oracle = evaluate_accuracy(model, test_data, z_ref)
    print(f"acc_oracle(z_ref) = {acc_oracle:.3f}")

    # --- VI tolerances / RNG --------------------------------------------
    vi_cfg = cfg["vi"]
    tol = ELBOTolerance(
        rel_tol=vi_cfg["rel_tol"],
        patience_steps=vi_cfg["patience_steps"],
        min_steps=vi_cfg["min_steps"],
        max_steps=min(int(vi_cfg["max_steps"]), int(args.n_iter_max)),
        smoothing=vi_cfg["smoothing"],
    )
    vi_prime_offset = int(cfg["rng"]["vi_prime_offset"])
    vi_prime_seed_mult = int(cfg["rng"]["vi_prime_seed"])

    # --- Transition = Brownian random-walk predict in layer space.
    # Each window adds layer-wise drift step variance.
    drift_cfg = cfg["drift"]
    step_std_theta = float(drift_cfg["theta_step_std_rad"])
    step_std_phi = float(drift_cfg["phi_step_std_rad"])
    step_std_layer = torch.cat([
        torch.full((n_layers,), step_std_theta),
        torch.full((n_layers,), step_std_phi),
    ])

    relay_mean = torch.zeros(latent_dim)
    relay_std = fab_std_layer.clone()

    records: list[dict[str, Any]] = []

    for rec in seed_recs:
        w = int(rec["window"])
        z_true = torch.tensor(rec["z_true"], dtype=torch.float32)

        # Regenerate intensity observation at z_true (same noise seed).
        U_true = clements_unitary(mesh, z_true)
        I_clean = intensity_from_unitary(U_true, input_field)
        obs_gen = _obs_generator(args.seed, obs_prime, w)
        shot_var = shot_coeff * I_clean.clamp_min(0.0)
        sigma_obs = torch.sqrt(torch.tensor(sigma_read**2) + shot_var)
        I_obs = I_clean + sigma_obs * torch.randn(I_clean.shape, generator=obs_gen)

        # Prior: physics_relay in layer space.
        if w == 0:
            prior_mean = torch.zeros(latent_dim)
            prior_std = fab_std_layer.clone()
        else:
            prior_mean = relay_mean.clone()
            prior_std = torch.sqrt(relay_std.pow(2) + step_std_layer.pow(2))

        vi_seed = vi_prime_offset + args.seed * vi_prime_seed_mult + w
        vi_gen = torch.Generator().manual_seed(vi_seed)

        t0 = time.perf_counter()
        mu, sigma, report = fit_layerwise_intensity_vi(
            mesh=mesh,
            input_field=input_field,
            z_ref=z_ref,
            observation=I_obs,
            sigma_read=sigma_read,
            shot_coeff=shot_coeff,
            mzi_to_layer=mzi_to_layer,
            n_layers=n_layers,
            prior_layer_mean=prior_mean,
            prior_layer_std=prior_std,
            tolerance=tol,
            vi_generator=vi_gen,
            lr=float(vi_cfg["lr"]),
            n_mc=int(vi_cfg["n_mc"]),
        )
        dt_ms = 1000.0 * (time.perf_counter() - t0)

        # Cautious controller.
        ctrl_layer = cautious_control(
            mu, sigma, n_layers,
            sigma_deadzone=args.sigma_deadzone,
            max_step_theta=args.max_theta_step,
            max_step_phi=args.max_phi_step,
        )
        ctrl_mzi = expand_layer_to_mzi(ctrl_layer, mzi_to_layer, mesh.n_mzi)
        z_cal_candidate = z_true - ctrl_mzi

        # Safety floor (binomial-aware, same as eval_phase_sensitive).
        val_acc_at_state = evaluate_accuracy(model, val_data, z_true)
        val_acc_at_candidate = evaluate_accuracy(model, val_data, z_cal_candidate)
        n_val = len(val_data)
        p_hat = max(min(val_acc_at_state, 1.0 - 1e-6), 1e-6)
        binom_std = (p_hat * (1.0 - p_hat) / n_val) ** 0.5
        floor_threshold = val_acc_at_state - args.floor_tol_sigma * binom_std
        safety_floor_used = val_acc_at_candidate < floor_threshold
        if safety_floor_used:
            z_cal = z_true
            applied_ctrl = torch.zeros_like(ctrl_layer)
        else:
            z_cal = z_cal_candidate
            applied_ctrl = ctrl_layer

        acc_cal = evaluate_accuracy(model, test_data, z_cal)
        acc_uncal = rec["acc_uncal"]

        # Layer-wise drift truth (for diagnostic): reduce z_true-z_ref.
        z_drift_true = z_true - z_ref
        z_drift_true_layer = reduce_mzi_to_layer(z_drift_true, mzi_to_layer, n_layers)
        rms_mu = float((mu - z_drift_true_layer).pow(2).mean().sqrt().item())

        # Update relay for next window.
        relay_mean = mu - applied_ctrl
        relay_std = sigma

        rec_out = {
            "seed": args.seed,
            "window": w,
            "dt_ms": dt_ms,
            "converged": bool(report.converged),
            "steps": int(report.steps_taken),
            "final_elbo": float(report.final_elbo),
            "acc_oracle": rec["acc_oracle"],
            "acc_uncal": acc_uncal,
            "acc_cal_per_mzi_baseline": rec["acc_cal"],
            "acc_cal_layerwise": acc_cal,
            "safety_floor_used": bool(safety_floor_used),
            "val_acc_at_state": val_acc_at_state,
            "val_acc_at_candidate": val_acc_at_candidate,
            "rms_posterior_layer": rms_mu,
            "sigma_layer_rms": _block_rms(sigma),
            "ctrl_norm": float(ctrl_layer.norm().item()),
            "applied_ctrl_norm": float(applied_ctrl.norm().item()),
            "mu_post": mu.tolist(),
            "sigma_post": sigma.tolist(),
        }
        records.append(rec_out)

        line = (
            f"w={w:2d}  oracle={rec['acc_oracle']:.3f} "
            f"uncal={acc_uncal:.3f} "
            f"cal_per_mzi={rec['acc_cal']:.3f} "
            f"cal_layerwise={acc_cal:.3f}  "
            f"rms_μ={rms_mu:.3f}  σ̄={rec_out['sigma_layer_rms']:.3f}  "
            f"‖ctrl‖={rec_out['ctrl_norm']:.3f}  steps={report.steps_taken:4d} "
            f"dt={dt_ms:.0f}ms"
        )
        if safety_floor_used:
            line += " FLOOR"
        print(line, flush=True)

    out_path = args.out_dir / "records.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

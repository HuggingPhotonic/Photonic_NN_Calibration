"""TODO(legacy-cleanup): currently imports ClementsMNISTClassifier (removed).
Port to HybridClementsClassifier before next δ-reparam re-run.
See project memory `project_three_methods_triangulated` for method rationale.

Method R evaluation: δ-reparameterized VI across the 10-window pilot.

Runs `DeltaReparamVI` (Gaussian and, optionally, mixture variants) on
the same config / prior / mesh / probes / drift trajectory / RNG seeds
as the baseline VI. Plugs μ_δ into the existing shrinkage controller
via z_hat = z_ref − μ_δ, σ_post = σ_δ, and writes a per-window JSON
plus a sidecar comparison against the baseline VI record.

Design
------
* NO modification to run.py. The VI baseline is not touched.
* Same I_obs stream as baseline: `seed * obs_prime + w` seeds a per-
  window torch Generator identically to run.py.
* Same VI eps stream: `vi_prime_offset + seed * vi_prime_seed + w`
  seeds the δ-VI generator identically to how run.py seeds the baseline
  VI generator, so the z-VI vs δ-VI paired comparison is honest at the
  MC-noise level.
* PHYSICS_RELAY bookkeeping (posterior mean relay + Kalman std
  inflation with brownian drift) is re-implemented here to match
  run.py exactly. Closed-loop control increments accumulate across
  windows just like the baseline.
* Core δ-VI module is architecture-agnostic; only this evaluation
  script knows about Clements.

Usage
-----
    python -m experiments.task_recovery_pilot.eval_delta_reparam \
        --config experiments/task_recovery_pilot/config_clements_mnist_smoke.yaml \
        --baseline outputs/task_recovery_pilot_smoke/seed_000.json \
        --out-dir outputs/method_r \
        [--q-family gaussian|mixture_gaussian] [--K 2] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.calibrator import (
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)
from src.calibrator.clements import ClementsMesh
from src.calibrator.posterior import DeltaReparamVI
from src.priors.fabrication import fabrication_monte_carlo, load_coupler_lut
from src.tasks.mnist_classification import (
    ClementsMNISTClassifier,
    evaluate_accuracy,
    load_mnist_test_val_split,
    shrinkage_correction,
)


# -- Helpers copied (minimally) from run.py so we never touch run.py itself ----

def build_fab_std_tensor(mesh: ClementsMesh, prior_cfg: dict) -> torch.Tensor:
    fab_cfg = prior_cfg["fabrication"]
    lut_path = Path(fab_cfg["coupler_lut_path"]).resolve()
    matrix_key = fab_cfg["coupler_matrix_key"]
    luts = load_coupler_lut(lut_path, matrix_keys=(matrix_key,))
    value_clamp = fab_cfg.get("theta_value_clamp")
    clamps = {matrix_key: tuple(value_clamp)} if value_clamp else None
    rng = np.random.default_rng(int(fab_cfg["mc_seed"]))
    res = fabrication_monte_carlo(
        {matrix_key: luts[matrix_key]},
        nominal_geometry={k: float(v) for k, v in fab_cfg["nominal_geometry"].items()},
        sigma_geometry={k: float(v) for k, v in fab_cfg["std_geometry"].items()},
        n_samples=int(fab_cfg["n_mc_samples"]),
        rng=rng,
        fit_gmm=False,
        clip_to_lut_domain=bool(fab_cfg["clip_to_lut_domain"]),
        value_clamps=clamps,
    )
    theta_std = float(res.sample_std[matrix_key])
    phi_std = float(fab_cfg["phi_std_rad"])
    fab_std = torch.empty(mesh.n_params, dtype=torch.float32)
    fab_std[: mesh.n_mzi] = theta_std
    fab_std[mesh.n_mzi :] = phi_std
    return fab_std


def build_block_std(mesh: ClementsMesh, block_cfg: dict) -> torch.Tensor:
    std = torch.empty(mesh.n_params, dtype=torch.float32)
    std[: mesh.n_mzi] = float(block_cfg["theta_std_rad"])
    std[mesh.n_mzi :] = float(block_cfg["phi_std_rad"])
    return std


def sample_brownian_drift(
    step_std: torch.Tensor, n_windows: int, rng: torch.Generator
) -> torch.Tensor:
    n_params = step_std.shape[0]
    traj = torch.empty(n_windows, n_params)
    cum = torch.zeros(n_params)
    for w in range(n_windows):
        eps = torch.randn(n_params, generator=rng)
        cum = cum + step_std * eps
        traj[w] = cum
    return traj


def sample_control_trajectory(
    control_std: torch.Tensor, n_windows: int, rng: torch.Generator
) -> torch.Tensor:
    n_params = control_std.shape[0]
    traj = torch.empty(n_windows, n_params)
    for w in range(n_windows):
        traj[w] = control_std * torch.randn(n_params, generator=rng)
    return traj


# -- Clements-specific adapters (scope-limited to this eval script) -----------

def make_clements_forward(mesh: ClementsMesh, input_field: torch.Tensor):
    """Return a callable z -> identity-basis intensity, flat."""
    def fwd(z: torch.Tensor) -> torch.Tensor:
        U = clements_unitary(mesh, z)
        I_pred = intensity_from_unitary(U, input_field)
        return I_pred
    return fwd


def make_gaussian_loglik(I_obs: torch.Tensor, sigma_read: float, shot_coeff: float):
    """Same heteroscedastic likelihood as ClementsCalibrator.likelihood —
    shot-var uses the OBSERVED intensity (not predicted) to avoid the
    ELBO-cheating attractor at pred≈0 mentioned in clements.py.
    """
    read_var = torch.full_like(I_obs, sigma_read * sigma_read)
    shot_var = shot_coeff * I_obs.clamp_min(0.0)
    sigma = (read_var + shot_var).sqrt().clamp_min(1e-12)

    def ll(obs: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        # Diagonal Gaussian log-prob summed across all dims.
        return (-0.5 * ((obs - pred) / sigma).pow(2) - sigma.log() - 0.5 * math.log(2.0 * math.pi)).sum()

    return ll


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument(
        "--baseline",
        type=Path,
        default=Path("outputs/task_recovery_pilot_smoke/seed_000.json"),
        help="Baseline VI seed_NNN.json — used for per-window comparison only.",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/method_r"))
    ap.add_argument("--q-family", choices=("gaussian", "mixture_gaussian"), default="gaussian")
    ap.add_argument("--K", type=int, default=1, help="Mixture components (ignored for gaussian)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    with open(args.baseline, "r", encoding="utf-8") as f:
        baseline_records = json.load(f)
    baseline_by_window = {r["window"]: r for r in baseline_records if r["seed"] == args.seed}
    if not baseline_by_window:
        raise ValueError(f"no seed={args.seed} in {args.baseline}")

    out_dir: Path = args.out_dir / args.q_family
    if args.q_family == "mixture_gaussian":
        out_dir = out_dir / f"K{args.K}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load classifier checkpoint (z_ref, state_dict).
    ckpt_path = Path(cfg["pretrain_output"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    n_modes = int(cfg["mesh"]["n_modes"])
    mesh = build_clements_mesh(n_modes)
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
        val_n=int(task_cfg.get("val_n", 200)),
        seed=pretrain_seed,
    )

    # Fabrication std + drift + control config — match run.py exactly.
    fab_std = build_fab_std_tensor(mesh, cfg["prior"])
    drift_cfg = cfg["drift"]
    drift_mode = drift_cfg.get("mode", "brownian")
    if drift_mode != "brownian":
        raise ValueError(
            f"only drift_mode='brownian' is currently supported by this eval script (got {drift_mode!r})"
        )
    drift_std_vec = torch.empty(mesh.n_params, dtype=torch.float32)
    drift_std_vec[: mesh.n_mzi] = float(drift_cfg["theta_step_std_rad"])
    drift_std_vec[mesh.n_mzi :] = float(drift_cfg["phi_step_std_rad"])
    control_std_vec = build_block_std(mesh, cfg["control"])

    input_field = torch.eye(n_modes, dtype=torch.complex64)
    sigma_read = float(cfg["noise"]["intensity_sigma"])
    shot_coeff = float(cfg["noise"]["shot_coeff"])
    vi_cfg = cfg["vi"]

    n_windows = int(cfg["drift"]["n_windows"])
    rng_cfg = cfg.get("rng", {})
    obs_prime = int(rng_cfg.get("obs_prime", 1000))
    control_prime = int(rng_cfg.get("control_prime", 7919))
    vi_prime_offset = int(rng_cfg.get("vi_prime_offset", 10_000_000))
    vi_prime_seed_mult = int(rng_cfg.get("vi_prime_seed", 10_000))

    # Replay drift + control trajectories with the SAME seeds as run.py.
    gen = torch.Generator().manual_seed(args.seed)
    drift_traj = sample_brownian_drift(drift_std_vec, n_windows, gen)
    control_gen = torch.Generator().manual_seed(args.seed * control_prime)
    control_traj = sample_control_trajectory(control_std_vec, n_windows, control_gen)

    relay_mean = z_ref.clone()
    relay_std = fab_std.clone()
    control_cumulative = torch.zeros_like(z_ref)

    # Provenance.
    prov = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": "delta_reparam_vi",
        "q_family": args.q_family,
        "K": int(args.K) if args.q_family == "mixture_gaussian" else 1,
        "config_path": str(args.config),
        "baseline_path": str(args.baseline),
        "seed": int(args.seed),
        "n_windows": n_windows,
        "note": (
            "Method R: VI on δ = z_ref − z. Architecture-agnostic core lives in "
            "src/calibrator/posterior/delta_reparam_vi.py; this script is the "
            "Clements/MNIST pilot adapter that reproduces run.py's RNG, prior-"
            "propagation, and shrinkage-controller logic without modifying run.py."
        ),
    }
    with open(out_dir / "run_provenance.json", "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)

    records: list[dict[str, Any]] = []

    print(
        f"method_r  q={args.q_family}  K={args.K}  seed={args.seed}  "
        f"n_windows={n_windows}  out={out_dir}"
    )

    for w in range(n_windows):
        # Exact-same hardware state as run.py.
        z_uncal = z_ref + drift_traj[w] + control_traj[w]
        z_true = z_uncal + control_cumulative

        # Exact-same probe observation as run.py.
        U_true = clements_unitary(mesh, z_true)
        I_clean = intensity_from_unitary(U_true, input_field)
        shot_var = shot_coeff * I_clean.clamp_min(0.0)
        sigma_obs = torch.sqrt(sigma_read * sigma_read + shot_var)
        obs_gen = torch.Generator().manual_seed(args.seed * obs_prime + w)
        I_obs = I_clean + sigma_obs * torch.randn(I_clean.shape, generator=obs_gen)

        # PHYSICS_RELAY prior propagation (brownian branch) — matches run.py.
        if w == 0:
            effective_prior_mean = z_ref
            effective_prior_std = fab_std
        else:
            effective_prior_mean = relay_mean
            effective_prior_std = torch.sqrt(
                relay_std * relay_std
                + drift_std_vec * drift_std_vec
                + control_std_vec * control_std_vec
            )

        # δ-VI on the drift. The prior on δ = z_ref − z has:
        #   mean = z_ref − effective_prior_mean  (this is the prior's
        #          expected drift from the reference at window w)
        #   std  = effective_prior_std           (linear reparam preserves std)
        # NB: the δ-VI CLASS assumes prior mean = 0 (it's literally
        # defined relative to z_ref). To re-use the class with an
        # arbitrary prior-mean-in-z, we pass the shifted reference
        # z_ref_eff = effective_prior_mean and then remap the posterior
        # back to the global z-coordinate at the end. This keeps the
        # δ-VI class's "δ has prior mean 0" invariant while allowing
        # the calibrator to track PHYSICS_RELAY's non-trivial prior mean.
        z_ref_for_vi = effective_prior_mean.clone()
        prior_std_delta = effective_prior_std.clone()

        fwd = make_clements_forward(mesh, input_field)
        ll = make_gaussian_loglik(I_obs, sigma_read, shot_coeff)

        vi = DeltaReparamVI(
            forward_model=fwd,
            likelihood_logprob=ll,
            z_ref=z_ref_for_vi,
            prior_std=prior_std_delta,
            q_family=args.q_family,
            K=int(args.K) if args.q_family == "mixture_gaussian" else 1,
            # init_sigma defaults to prior_std, matching the "start at
            # the prior" principle (μ_δ=0, σ_δ=σ_prior).
        )
        vi_seed = vi_prime_offset + args.seed * vi_prime_seed_mult + w
        vi_gen = torch.Generator().manual_seed(vi_seed)
        result = vi.fit(
            I_obs,
            n_iter=int(vi_cfg["max_steps"]),
            lr=float(vi_cfg["lr"]),
            n_mc=int(vi_cfg["n_mc"]),
            min_iter=int(vi_cfg["min_steps"]),
            rel_tol=float(vi_cfg["rel_tol"]),
            patience_steps=int(vi_cfg["patience_steps"]),
            smoothing=int(vi_cfg["smoothing"]),
            vi_generator=vi_gen,
        )

        # Re-map δ-VI output back to z-space under z_ref_for_vi:
        #   z_hat = z_ref_for_vi − μ_δ
        # σ is unchanged (linear reparam).
        z_hat = result.mu_z  # already z_ref_for_vi − mu_delta
        post_std = result.sigma_z

        residual = z_hat - z_true
        rms_residual = float(torch.sqrt(torch.mean(residual.pow(2))).item())

        # Shrinkage controller — same API as run.py, no modifications.
        z_cal_candidate, shrink_w = shrinkage_correction(
            z_true=z_true,
            z_ref=z_ref,
            z_hat=z_hat,
            post_std=post_std,
            effective_prior_std=effective_prior_std,
        )
        control_increment_candidate = z_cal_candidate - z_true

        # Safety floor on held-out val data, same as run.py.
        val_acc_at_state = evaluate_accuracy(model, val_data, z_true)
        val_acc_at_candidate = evaluate_accuracy(model, val_data, z_cal_candidate)
        safety_floor_used = val_acc_at_candidate < val_acc_at_state
        if safety_floor_used:
            z_cal = z_true
            control_increment = torch.zeros_like(control_increment_candidate)
        else:
            z_cal = z_cal_candidate
            control_increment = control_increment_candidate

        # Close the loop.
        control_cumulative = control_cumulative + control_increment
        relay_mean = z_hat + control_increment
        relay_std = post_std

        # Task metrics (same z_true, same test set).
        acc_oracle = evaluate_accuracy(model, test_data, z_ref)
        acc_uncal = evaluate_accuracy(model, test_data, z_uncal)
        acc_cal = evaluate_accuracy(model, test_data, z_cal)

        gap = acc_oracle - acc_uncal
        recovery = float("nan") if gap < 0.02 else (acc_cal - acc_uncal) / gap

        # Pull baseline record for comparison (same window).
        b = baseline_by_window.get(w, {})
        rec = {
            "seed": args.seed,
            "window": w,
            "q_family": args.q_family,
            "K": int(args.K) if args.q_family == "mixture_gaussian" else 1,
            # Method R posterior
            "mu_delta_rms": float(torch.sqrt(torch.mean(result.mu_delta.pow(2))).item()),
            "sigma_delta_rms": float(torch.sqrt(torch.mean(result.sigma_delta.pow(2))).item()),
            "rms_residual": rms_residual,
            "posterior_mean": z_hat.tolist(),
            "posterior_std": post_std.tolist(),
            # Convergence
            "converged": bool(result.converged),
            "steps": int(result.steps_taken),
            "final_elbo": float(result.final_elbo),
            "reason": result.reason,
            # Controller diagnostics
            "w_mean": float(shrink_w.mean().item()),
            "w_theta_mean": float(shrink_w[: mesh.n_mzi].mean().item()),
            "w_phi_mean": float(shrink_w[mesh.n_mzi :].mean().item()),
            "safety_floor_used": bool(safety_floor_used),
            "control_increment_rms": float(
                torch.sqrt(torch.mean(control_increment.pow(2))).item()
            ),
            "control_cumulative_rms": float(
                torch.sqrt(torch.mean(control_cumulative.pow(2))).item()
            ),
            # Task metrics
            "acc_oracle": acc_oracle,
            "acc_uncal": acc_uncal,
            "acc_cal": acc_cal,
            "recovery_ratio": recovery,
            # Baseline for direct apples-to-apples comparison (copied from baseline JSON)
            "baseline_rms_residual": b.get("rms_residual"),
            "baseline_acc_cal": b.get("acc_cal"),
            "baseline_final_elbo": b.get("final_elbo"),
            "baseline_steps": b.get("steps"),
            "baseline_w_mean": b.get("w_mean"),
            "baseline_safety_floor_used": b.get("safety_floor_used"),
            # Full-vector fields for downstream diagnostics
            "z_ref": z_ref.tolist(),
            "z_uncal": z_uncal.tolist(),
            "z_true": z_true.tolist(),
            "control_cumulative": control_cumulative.tolist(),
        }

        # Mixture-only details
        if args.q_family == "mixture_gaussian" and result.mixture_weights is not None:
            rec["mixture_weights"] = result.mixture_weights.tolist()
            rec["mu_delta_components"] = result.mu_delta_components.tolist()
            rec["sigma_delta_components_rms"] = [
                float(torch.sqrt(torch.mean(s.pow(2))).item())
                for s in result.sigma_delta_components
            ]
            # Does any component land near z_true?
            # z_k = z_ref_for_vi − μ_δ^(k); check ‖z_k − z_true‖.
            comp_z = z_ref_for_vi.unsqueeze(0) - result.mu_delta_components
            comp_dist = (comp_z - z_true.unsqueeze(0)).pow(2).mean(dim=1).sqrt()
            rec["component_dist_to_ztrue"] = comp_dist.tolist()
            rec["best_component_dist_to_ztrue"] = float(comp_dist.min().item())

        records.append(rec)

        floor_str = " FLOOR" if safety_floor_used else ""
        base_cal = b.get("acc_cal", float("nan"))
        base_rms = b.get("rms_residual", float("nan"))
        delta_cal = acc_cal - base_cal if isinstance(base_cal, (int, float)) else float("nan")
        print(
            f"w={w:2d}  oracle={acc_oracle:.3f}  uncal={acc_uncal:.3f}  "
            f"cal={acc_cal:.3f} (Δ={delta_cal:+.3f} vs baseline)  "
            f"rms={rms_residual:.3f} (baseline={base_rms:.3f})  "
            f"elbo={result.final_elbo:.2f}  steps={result.steps_taken}{floor_str}",
            flush=True,
        )

    out_path = out_dir / f"seed_{args.seed:03d}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

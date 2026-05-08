"""TODO(legacy-cleanup): currently imports ClementsMNISTClassifier (removed).
Port to HybridClementsClassifier before next Kalman / IEKF re-run.
See project memory `project_three_methods_triangulated` for method rationale.

Method E evaluation: closed-form linearized Kalman posterior vs
baseline VI, on the §2.3 task-recovery smoke (seed 0, 10 windows).

This script does NOT re-run VI and does NOT modify `run.py`. It loads
the baseline seed_000.json to get z_ref, z_true, z_hat_VI, and the
baseline accuracy / residual metrics, then regenerates I_obs at z_true
using the exact seed formula `seed * obs_prime + w` (matching run.py
line 382 and diagnostic_laplace.py lines ~162-168 byte-for-byte), and
runs `LinearizedKalman.fit` to produce mu_Kalman and std_Kalman.

Three posterior configurations are reported:
  * kalman_frozen      : 1 Gauss-Newton step, prior = (z_ref, fab_std)
                         every window. FROZEN transition baseline.
  * kalman_relay       : 1 Gauss-Newton step, prior mean = previous
                         Kalman posterior mean, prior std = physics-
                         relay Kalman-predict of previous Kalman std.
                         Matches run.py's PHYSICS_RELAY transition.
  * iekf_relay         : 5 IEKF steps, same relay as kalman_relay.

Downstream of the posterior, two controller variants are evaluated:
  * shrinkage          : identical controller as run.py — w_i = sigma_p^2
                         / (sigma_p^2 + sigma_post^2), z_cal = z_true +
                         w * (z_ref - z_hat).
  * noshrink (gain=1)  : z_cal = z_true + (z_ref - z_hat). This is the
                         raw blind correction with no Bayesian damping.

No retraining. We reuse the saved classifier.pt and load the identical
(test_n, val_n, pretrain_seed) MNIST split as run.py.

Outputs
-------
  * outputs/method_e/eval_kalman.log        stdout tee
  * outputs/method_e/kalman_records.json    per-window per-config records
  * outputs/method_e_report.md              final report

Usage
-----
    python -m experiments.task_recovery_pilot.eval_kalman \
        --config experiments/task_recovery_pilot/config_clements_mnist_smoke.yaml \
        --baseline-json outputs/task_recovery_pilot_smoke/seed_000.json \
        --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from src.calibrator.clements import (
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)
from src.calibrator.posterior import LinearizedKalman
from src.tasks.mnist_classification import (
    ClementsMNISTClassifier,
    evaluate_accuracy,
    load_mnist_test_val_split,
    shrinkage_correction,
)

from experiments.task_recovery_pilot._kalman_clements_adapter import (
    make_clements_forward,
    make_vi_compatible_obs_noise,
)
from experiments.task_recovery_pilot.diagnostic_laplace import (
    build_fab_std_tensor,
    neg_log_posterior,
)


def regen_I_obs(
    *,
    mesh,
    input_field: torch.Tensor,
    z_true: torch.Tensor,
    sigma_read: float,
    shot_coeff: float,
    seed: int,
    obs_prime: int,
    window: int,
) -> torch.Tensor:
    """Reproduce the exact I_obs seen by VI in run.py.

    Uses the same seed formula (`seed * obs_prime + w`) and the same
    noise model (read + shot on the CLEAN intensity) as run.py line 382
    and diagnostic_laplace.py lines 160-168. Returns (N, N) shape.
    """
    with torch.no_grad():
        U_true = clements_unitary(mesh, z_true)
        I_clean = intensity_from_unitary(U_true, input_field)
        shot_var = shot_coeff * I_clean.clamp_min(0.0)
        sigma_obs = torch.sqrt(
            torch.full_like(I_clean, sigma_read * sigma_read) + shot_var
        )
        obs_gen = torch.Generator().manual_seed(seed * obs_prime + window)
        I_obs = I_clean + sigma_obs * torch.randn(I_clean.shape, generator=obs_gen)
    return I_obs


def run_kalman_on_window(
    *,
    mesh,
    input_field: torch.Tensor,
    I_obs_flat: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
    linearization_point: torch.Tensor,
    iterations: int,
    sigma_read: float,
    shot_coeff: float,
):
    """Wire the Clements forward + VI-compatible noise through the
    architecture-agnostic LinearizedKalman. Returns the result object.
    """
    fwd = make_clements_forward(mesh, input_field)
    noise = make_vi_compatible_obs_noise(
        I_obs_flat, sigma_read=sigma_read, shot_coeff=shot_coeff
    )
    kf = LinearizedKalman(
        forward_model=fwd,
        prior_mean=prior_mean,
        prior_std=prior_std,
        obs_noise_fn=noise,
        iterations=iterations,
    )
    return kf.fit(I_obs_flat, linearization_point=linearization_point)


def physics_relay_std(
    *,
    prev_std: torch.Tensor,
    drift_step_std: torch.Tensor,
    control_std: torch.Tensor,
) -> torch.Tensor:
    """Brownian physics-relay Kalman predict std. Matches run.py lines
    ~396-403 exactly: sqrt(prev^2 + drift^2 + ctrl^2).
    """
    return torch.sqrt(
        prev_std.pow(2) + drift_step_std.pow(2) + control_std.pow(2)
    )


def build_block_std(n_mzi: int, n_params: int, theta_std: float, phi_std: float) -> torch.Tensor:
    v = torch.empty(n_params, dtype=torch.float32)
    v[:n_mzi] = theta_std
    v[n_mzi:] = phi_std
    return v


def nll_at(
    params: torch.Tensor,
    *,
    mesh,
    input_field,
    I_obs,
    sigma_read,
    shot_coeff,
    prior_mean,
    prior_std,
) -> float:
    """Gaussian neg-log-posterior at `params`. Identical math to
    diagnostic_laplace.neg_log_posterior — imported from there.
    """
    return float(
        neg_log_posterior(
            params,
            mesh=mesh,
            input_field=input_field,
            I_obs=I_obs,
            sigma_read=sigma_read,
            shot_coeff=shot_coeff,
            prior_mean=prior_mean,
            prior_std=prior_std,
        ).item()
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/task_recovery_pilot/config_clements_mnist_smoke.yaml"),
    )
    ap.add_argument(
        "--baseline-json",
        type=Path,
        default=Path("outputs/task_recovery_pilot_smoke/seed_000.json"),
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out-dir", type=Path, default=Path("outputs/method_e"),
    )
    ap.add_argument("--iekf-iters", type=int, default=5)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.baseline_json, "r", encoding="utf-8") as f:
        baseline_recs = json.load(f)

    # Filter to the requested seed + sort by window.
    seed_recs = sorted(
        (r for r in baseline_recs if r["seed"] == args.seed),
        key=lambda r: r["window"],
    )
    if not seed_recs:
        raise SystemExit(f"no baseline records for seed {args.seed}")
    n_windows = len(seed_recs)

    n_modes = int(cfg["mesh"]["n_modes"])
    mesh = build_clements_mesh(n_modes)
    input_field = torch.eye(n_modes, dtype=torch.complex64)
    sigma_read = float(cfg["noise"]["intensity_sigma"])
    shot_coeff = float(cfg["noise"]["shot_coeff"])
    obs_prime = int(cfg["rng"]["obs_prime"])

    # Per-window drift / control stds for the physics-relay propagation.
    drift_cfg = cfg["drift"]
    drift_step_std = build_block_std(
        mesh.n_mzi,
        mesh.n_params,
        float(drift_cfg["theta_step_std_rad"]),
        float(drift_cfg["phi_step_std_rad"]),
    )
    ctrl_cfg = cfg["control"]
    control_std = build_block_std(
        mesh.n_mzi,
        mesh.n_params,
        float(ctrl_cfg["theta_std_rad"]),
        float(ctrl_cfg["phi_std_rad"]),
    )

    # Fabrication prior from the same LUT pushforward as diagnostic_laplace.
    fab_std = build_fab_std_tensor(mesh, cfg["prior"])
    print(
        f"mesh N={n_modes} n_params={mesh.n_params} "
        f"fab θ={fab_std[0].item():.4f} φ={fab_std[-1].item():.4f} "
        f"drift θ={drift_step_std[0].item():.4f} φ={drift_step_std[-1].item():.4f} "
        f"ctrl θ={control_std[0].item():.4f} φ={control_std[-1].item():.4f}"
    )

    # Load classifier + MNIST subsets identical to run.py.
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
    assert torch.allclose(
        z_ref, torch.tensor(seed_recs[0]["z_ref"], dtype=torch.float32), atol=1e-6
    ), "z_ref in baseline does not match classifier's ideal_params"
    pretrain_seed = int(ckpt["pretrain_seed"])
    test_data, val_data = load_mnist_test_val_split(
        task_cfg["dataset_root"],
        test_n=int(task_cfg["test_n"]),
        val_n=int(task_cfg.get("val_n", 200)),
        seed=pretrain_seed,
    )
    acc_oracle = evaluate_accuracy(model, test_data, z_ref)
    print(
        f"classifier loaded; acc_oracle(z_ref) = {acc_oracle:.3f}  "
        f"(ckpt ideal = {ckpt.get('accuracy_ideal'):.3f})"
    )

    # Relay state for each config (mean, std). Independent chains — they
    # do NOT cross-pollinate so each config's posterior is driven only by
    # its own previous output.
    relay_state: dict[str, dict[str, torch.Tensor]] = {
        "kalman_frozen": {"mean": z_ref.clone(), "std": fab_std.clone()},
        "kalman_relay":  {"mean": z_ref.clone(), "std": fab_std.clone()},
        "iekf_relay":    {"mean": z_ref.clone(), "std": fab_std.clone()},
    }
    iters_by_cfg = {
        "kalman_frozen": 1,
        "kalman_relay":  1,
        "iekf_relay":    args.iekf_iters,
    }

    records: list[dict[str, Any]] = []
    for w_idx, rec in enumerate(seed_recs):
        w = int(rec["window"])
        z_true = torch.tensor(rec["z_true"], dtype=torch.float32)
        z_hat_vi = torch.tensor(rec["posterior_mean"], dtype=torch.float32)
        std_vi = torch.tensor(rec["posterior_std"], dtype=torch.float32)

        I_obs_2d = regen_I_obs(
            mesh=mesh,
            input_field=input_field,
            z_true=z_true,
            sigma_read=sigma_read,
            shot_coeff=shot_coeff,
            seed=args.seed,
            obs_prime=obs_prime,
            window=w,
        )
        I_obs_flat = I_obs_2d.flatten()

        # Sanity: record the baseline VI residual and NLL for comparison.
        rms_vi = float((z_hat_vi - z_true).pow(2).mean().sqrt().item())
        # For NLL reporting, use the SAME prior as the baseline saw at
        # this window (FROZEN at w=0 trivially; for w>=1 we don't have
        # the exact VI-chain relay state in the JSON beyond the previous
        # posterior mean, so we approximate with (z_ref, fab_std). This
        # is a benign approximation for NLL reporting only — the Kalman
        # NLL above uses its OWN prior self-consistently.)
        vi_nll_frozen = nll_at(
            z_hat_vi,
            mesh=mesh,
            input_field=input_field,
            I_obs=I_obs_2d,
            sigma_read=sigma_read,
            shot_coeff=shot_coeff,
            prior_mean=z_ref,
            prior_std=fab_std,
        )

        per_cfg: dict[str, Any] = {}
        for cfg_name, iters in iters_by_cfg.items():
            # Pick the prior for this config.
            if cfg_name == "kalman_frozen":
                prior_mean = z_ref.clone()
                prior_std = fab_std.clone()
            else:
                if w == 0:
                    prior_mean = z_ref.clone()
                    prior_std = fab_std.clone()
                else:
                    prior_mean = relay_state[cfg_name]["mean"].clone()
                    prior_std = physics_relay_std(
                        prev_std=relay_state[cfg_name]["std"],
                        drift_step_std=drift_step_std,
                        control_std=control_std,
                    )

            t0 = time.perf_counter()
            res = run_kalman_on_window(
                mesh=mesh,
                input_field=input_field,
                I_obs_flat=I_obs_flat,
                prior_mean=prior_mean,
                prior_std=prior_std,
                linearization_point=z_ref.clone() if cfg_name == "kalman_frozen" else prior_mean.clone(),
                iterations=iters,
                sigma_read=sigma_read,
                shot_coeff=shot_coeff,
            )
            dt_ms = 1000.0 * (time.perf_counter() - t0)

            mu = res.mu_post
            sd = res.std_post_diag
            rms_mu_true = float((mu - z_true).pow(2).mean().sqrt().item())
            rms_mu_ref = float((mu - z_ref).pow(2).mean().sqrt().item())

            # NLL recomputed with the FROZEN (z_ref, fab_std) prior so
            # all configs are on a common reference and directly
            # comparable to VI's NLL above.
            nll_frozen = nll_at(
                mu,
                mesh=mesh,
                input_field=input_field,
                I_obs=I_obs_2d,
                sigma_read=sigma_read,
                shot_coeff=shot_coeff,
                prior_mean=z_ref,
                prior_std=fab_std,
            )

            # Shrinkage controller (uses Kalman's posterior as z_hat).
            # Match run.py exactly: w_i = sigma_prior^2 / (sigma_prior^2
            # + sigma_post^2). Prior std used here is the effective prior
            # std this config saw.
            z_cal_shrink, shrink_w = shrinkage_correction(
                z_true=z_true,
                z_ref=z_ref,
                z_hat=mu,
                post_std=sd,
                effective_prior_std=prior_std,
            )

            # No-shrink: full blind correction, z_cal = z_true + (z_ref - z_hat).
            z_cal_noshrink = z_true + (z_ref - mu)

            # Accuracies (no safety floor — we want to see raw controller effect).
            acc_cal_shrink = evaluate_accuracy(model, test_data, z_cal_shrink)
            acc_cal_noshrink = evaluate_accuracy(model, test_data, z_cal_noshrink)

            # Project residual onto the drift direction (z_ref - z_true).
            # drift_component = (mu - z_true) . (z_ref - z_true) / |z_ref - z_true|^2.
            # Interpretation:
            #   1.0 -> mu sits at z_ref (zero drift absorbed)
            #   0.0 -> mu sits at z_true (full drift absorbed)
            # This is the direct "fraction of drift the posterior REFUSED
            # to absorb" metric — more honest than RMS, since it ignores
            # orthogonal gauge-noise contributions.
            drift_vec = z_ref - z_true
            dn2 = float(drift_vec.pow(2).sum().clamp_min(1e-12))
            drift_component = float(
                (mu - z_true).dot(drift_vec) / dn2
            )

            per_cfg[cfg_name] = {
                "iters": iters,
                "dt_ms": dt_ms,
                "prior_mean_rms_to_ref": float((prior_mean - z_ref).pow(2).mean().sqrt().item()),
                "prior_std_rms": float(prior_std.pow(2).mean().sqrt().item()),
                "mu_rms_to_true": rms_mu_true,
                "mu_rms_to_ref": rms_mu_ref,
                "std_rms": float(sd.pow(2).mean().sqrt().item()),
                "std_theta_rms": float(sd[: mesh.n_mzi].pow(2).mean().sqrt().item()),
                "std_phi_rms": float(sd[mesh.n_mzi :].pow(2).mean().sqrt().item()),
                "drift_component": drift_component,
                "nll_frozen_prior": nll_frozen,
                "jac_rank": res.jac_rank,
                "residual_norm_history": res.residual_norm_history,
                "shrinkage_w_mean": float(shrink_w.mean().item()),
                "shrinkage_w_theta_mean": float(shrink_w[: mesh.n_mzi].mean().item()),
                "shrinkage_w_phi_mean": float(shrink_w[mesh.n_mzi :].mean().item()),
                "acc_cal_shrink": acc_cal_shrink,
                "acc_cal_noshrink": acc_cal_noshrink,
                "mu_post": mu.tolist(),
                "std_post": sd.tolist(),
            }

            # Update relay state for the next window.
            relay_state[cfg_name]["mean"] = mu.detach().clone()
            relay_state[cfg_name]["std"] = sd.detach().clone()

        # VI drift-component: (z_hat_VI - z_true) . (z_ref - z_true)/|z_ref - z_true|^2.
        drift_vec_base = z_ref - z_true
        dn2_base = float(drift_vec_base.pow(2).sum().clamp_min(1e-12))
        vi_drift_component = float((z_hat_vi - z_true).dot(drift_vec_base) / dn2_base)

        # Baseline VI bookkeeping for the report.
        baseline = {
            "vi_rms_to_true": rms_vi,
            "vi_rms_to_ref": float((z_hat_vi - z_ref).pow(2).mean().sqrt().item()),
            "vi_std_rms": float(std_vi.pow(2).mean().sqrt().item()),
            "vi_drift_component": vi_drift_component,
            "vi_nll_frozen_prior": vi_nll_frozen,
            "acc_oracle": rec["acc_oracle"],
            "acc_uncal": rec["acc_uncal"],
            "acc_cal_baseline": rec["acc_cal"],
            "safety_floor_used": rec["safety_floor_used"],
            "vi_w_mean": rec.get("w_mean"),
            "z_true_rms_to_ref": float((z_true - z_ref).pow(2).mean().sqrt().item()),
        }

        line = (
            f"w={w:2d} | z_true-z_ref={baseline['z_true_rms_to_ref']:.3f}  "
            f"VI rms={baseline['vi_rms_to_true']:.3f} acc={baseline['acc_cal_baseline']:.3f}  "
            f"|  "
            + "  ".join(
                f"{k} rms={per_cfg[k]['mu_rms_to_true']:.3f} "
                f"acc_s={per_cfg[k]['acc_cal_shrink']:.3f} "
                f"acc_ns={per_cfg[k]['acc_cal_noshrink']:.3f} "
                f"dt={per_cfg[k]['dt_ms']:.0f}ms"
                for k in ("kalman_frozen", "kalman_relay", "iekf_relay")
            )
        )
        print(line, flush=True)

        records.append(
            {
                "seed": args.seed,
                "window": w,
                "baseline": baseline,
                "configs": per_cfg,
            }
        )

    out_path = args.out_dir / "kalman_records.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

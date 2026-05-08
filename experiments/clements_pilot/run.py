"""Pilot experiment runner for the clean-methodology Clements pipeline.

Usage:
    python -m experiments.clements_pilot.run \
        --config experiments/clements_pilot/config.yaml

Produces one JSON per seed in `output_dir/`, each containing a list of
records (one per (mode, snr, window) triple) with posterior geometry
diagnostics. Aggregation + paired statistics happen in `analyze.py`,
not here — keeps this script deterministic and restartable.

A sibling `run_provenance.json` is written once at startup with git
sha, config sha256, torch/numpy versions, and the full resolved config.
Together with seeds:start/end this is sufficient to reproduce every
seed_*.json bit-identically.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.calibrator import (
    ClementsCalibrator,
    ELBOTolerance,
    JointObservation,
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)
from src.calibrator.clements import ClementsMesh
from src.likelihood.joint import NoiseModel
from src.priors.fabrication import fabrication_monte_carlo, load_coupler_lut
from src.priors.modes import PriorMode, TransitionMode, kalman_ar1_predict


def load_config(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _git_sha(cwd: Path) -> str | None:
    """Short HEAD sha, or None if not in a git repo. Silent on failure —
    provenance is best-effort, not a hard requirement."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            check=True,
            timeout=5,
            text=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _config_sha256(config_path: Path) -> str:
    """SHA-256 of the raw YAML bytes — sensitive to whitespace/comments,
    which is intended: a comment edit IS a spec change for pre-registration."""
    return hashlib.sha256(config_path.read_bytes()).hexdigest()


def write_run_provenance(
    out_dir: Path,
    config_path: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Write one run-level provenance record to `out_dir/run_provenance.json`.

    Captures the minimum set that plus (config.yaml, git_sha) is sufficient
    to reproduce the run: environment versions, config hash, rng primes
    actually consumed, start timestamp. Seed-specific RNG seeds are not
    listed here (they're deterministic from seed + cfg.rng and would bloat
    the file linearly in n_seeds).
    """
    prov = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(config_path.parent),
        "config_path": str(config_path),
        "config_sha256": _config_sha256(config_path),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
        "resolved_rng": {
            "obs_prime": int(cfg.get("rng", {}).get("obs_prime", 1000)),
            "control_prime": int(cfg.get("rng", {}).get("control_prime", 7919)),
            "vi_prime_offset": int(cfg.get("rng", {}).get("vi_prime_offset", 10_000_000)),
            "vi_prime_seed": int(cfg.get("rng", {}).get("vi_prime_seed", 10_000)),
            "vi_prime_snr": int(cfg.get("rng", {}).get("vi_prime_snr", 100)),
        },
        "resolved_config": cfg,
    }
    path = out_dir / "run_provenance.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)
    return prov


def build_fab_std(
    mesh: ClementsMesh,
    prior_cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Per-parameter fabrication std, broken down by θ / φ.

    θ positions (first n_mzi) get their std from the coupler LUT's Monte-Carlo
    pushforward of (gap, Lc) → θ_cpl. φ positions (second n_mzi) get a fixed
    std from `phi_std_rad` because phase shifters on an untrimmed chip have an
    effectively non-informative fabrication prior (Δφ wraps many times).

    If `prior_cfg["fabrication"]["coupler_lut_path"]` is null, falls back to
    the synthetic log-normal draw used for smoke tests.

    Paths in the config are CWD-relative — consistent with `output_dir`.

    Returns (fab_std, provenance) — provenance records exactly which source
    produced each block, so analysis can verify what ran.
    """
    fab_cfg = prior_cfg.get("fabrication") or {}
    lut_rel = fab_cfg.get("coupler_lut_path")
    if lut_rel is None:
        fab_gen = torch.Generator().manual_seed(12345)
        log_fab = torch.randn(mesh.n_params, generator=fab_gen) * prior_cfg["synthetic_fab_std_logspread"]
        fab_std = prior_cfg["synthetic_fab_std_median"] * log_fab.exp()
        provenance = {"source": "synthetic_lognormal"}
        return fab_std, provenance

    lut_path = Path(lut_rel).resolve()
    matrix_key = fab_cfg["coupler_matrix_key"]
    luts = load_coupler_lut(lut_path, matrix_keys=(matrix_key,))

    value_clamp = fab_cfg.get("theta_value_clamp")
    rng = np.random.default_rng(fab_cfg.get("mc_seed", 42))
    result = fabrication_monte_carlo(
        luts=luts,
        nominal_geometry=fab_cfg["nominal_geometry"],
        sigma_geometry=fab_cfg["std_geometry"],
        n_samples=fab_cfg.get("n_mc_samples", 30_000),
        rng=rng,
        clip_to_lut_domain=fab_cfg.get("clip_to_lut_domain", True),
        value_clamps={matrix_key: tuple(value_clamp)} if value_clamp else None,
    )
    theta_std = float(result.sample_std[matrix_key])
    theta_mean = float(result.sample_mean[matrix_key])
    phi_std = float(fab_cfg["phi_std_rad"])

    fab_std = torch.empty(mesh.n_params, dtype=torch.float32)
    fab_std[: mesh.n_mzi] = theta_std
    fab_std[mesh.n_mzi :] = phi_std

    provenance = {
        "source": "lumerical_mc",
        "lut_path": str(lut_path),
        "coupler_matrix_key": matrix_key,
        "nominal_geometry": dict(fab_cfg["nominal_geometry"]),
        "std_geometry": dict(fab_cfg["std_geometry"]),
        "n_mc_samples": int(fab_cfg.get("n_mc_samples", 30_000)),
        "mc_seed": int(fab_cfg.get("mc_seed", 42)),
        "theta_block": {
            "n_params": mesh.n_mzi,
            "sample_mean": theta_mean,
            "sample_std": theta_std,
        },
        "phi_block": {
            "n_params": mesh.n_mzi,
            "std_rad": phi_std,
            "note": "moment-matched to uniform on [-π, π] (non-informative)",
        },
    }
    return fab_std, provenance


def sample_drift_trajectory(
    drift_std: torch.Tensor,
    n_windows: int,
    corr_length: float,
    rng: torch.Generator,
) -> torch.Tensor:
    """Stationary AR(1) drift trajectory with per-parameter std.

    trajectory[w, i] has steady-state std drift_std[i]; correlation time is
    `corr_length` windows (ρ = exp(-1/corr_length)). Decoupled from
    fabrication uncertainty — drift models deployment dynamics (thermal,
    aging, source-wavelength) that operate on different scales than fab σ,
    especially for phase shifters (see config.yaml).
    """
    n_params = drift_std.shape[0]
    rho = math.exp(-1.0 / max(corr_length, 1e-9))
    innov_scale = math.sqrt(max(1.0 - rho * rho, 1e-12))
    traj = torch.empty(n_windows, n_params)
    prev = torch.zeros(n_params)
    for w in range(n_windows):
        eps = torch.randn(n_params, generator=rng)
        prev = rho * prev + innov_scale * eps
        traj[w] = drift_std * prev
    return traj


def sample_control_trajectory(
    control_std: torch.Tensor,
    n_windows: int,
    rng: torch.Generator,
) -> torch.Tensor:
    """Per-window iid control jitter — no autocorrelation, independent of drift.

    Models DAC / heater-driver / current-source noise latched at each
    setpoint update. Each window's jitter is independent of its neighbors,
    in contrast to the slow AR(1) drift above.
    """
    n_params = control_std.shape[0]
    traj = torch.empty(n_windows, n_params)
    for w in range(n_windows):
        eps = torch.randn(n_params, generator=rng)
        traj[w] = control_std * eps
    return traj


def build_block_std(mesh: ClementsMesh, block_cfg: dict[str, float]) -> torch.Tensor:
    """Per-parameter std vector from per-block (θ, φ) config entries."""
    std = torch.empty(mesh.n_params, dtype=torch.float32)
    std[: mesh.n_mzi] = float(block_cfg["theta_std_rad"])
    std[mesh.n_mzi :] = float(block_cfg["phi_std_rad"])
    return std


def run_single_cell(
    *,
    mesh,
    input_field: torch.Tensor,
    z_ref: torch.Tensor,
    drift: torch.Tensor,
    control: torch.Tensor,
    sigma_read: float,
    shot_coeff: float,
    prior_mode: PriorMode,
    prior_mean: torch.Tensor,
    fab_std: torch.Tensor,
    vi_cfg: dict,
    obs_rng: torch.Generator,
    vi_generator: torch.Generator,
) -> tuple[dict[str, float], torch.Tensor, torch.Tensor]:
    """One cell = (seed, prior_mode, transition_mode, snr, window).

    The forward model is:
        z_true[w]  = z_ref + drift[w] + control[w]           # truth path
        I_clean    = |U(z_true) · E_in|²                      # deterministic
        σ_eff²(I)  = sigma_read² + shot_coeff · max(I, 0)     # heteroscedastic
        I_obs      = I_clean + σ_eff(I_clean) · N(0,1)
    drift is slow (AR(1)), control is iid per window — see run().

    `prior_mean` is supplied by the transition-mode logic in the outer
    loop: z_ref for FROZEN, or the previous window's posterior mean for
    POSTERIOR_RELAY / PHYSICS_RELAY. Similarly `fab_std` is z-ref-scale
    under FROZEN / POSTERIOR_RELAY but a Kalman-predictive std under
    PHYSICS_RELAY; the calibrator itself is agnostic to this choice.

    `vi_generator` seeds the MC eps stream inside the ELBO, so paired
    cells (same seed, snr, window — different prior × transition) draw
    an identical eps sequence step-by-step.

    Returns (diagnostics dict, posterior mean, posterior std) so the
    caller can feed BOTH moments back under PHYSICS_RELAY (strict Kalman
    predict needs σ_post as well as μ_post).
    """
    z_true = z_ref + drift + control
    U = clements_unitary(mesh, z_true)
    I_clean = intensity_from_unitary(U, input_field)
    shot_var = shot_coeff * I_clean.clamp_min(0.0)
    sigma_obs = torch.sqrt(sigma_read * sigma_read + shot_var)
    I_obs = I_clean + sigma_obs * torch.randn(I_clean.shape, generator=obs_rng)

    cal = ClementsCalibrator(
        mesh=mesh,
        input_field=input_field,
        noise=NoiseModel(
            intensity_sigma=torch.tensor(sigma_read, dtype=torch.float32),
            shot_coeff=torch.tensor(shot_coeff, dtype=torch.float32),
        ),
        prior_mean_fab=prior_mean.clone(),
        prior_std_fab=fab_std,
    )
    prior = cal.physics_prior(prior_mode)
    tol = ELBOTolerance(
        rel_tol=vi_cfg["rel_tol"],
        patience_steps=vi_cfg["patience_steps"],
        min_steps=vi_cfg["min_steps"],
        max_steps=vi_cfg["max_steps"],
        smoothing=vi_cfg["smoothing"],
    )
    post = cal.fit_window(
        JointObservation(intensity_mean=I_obs),
        prior,
        tol,
        lr=vi_cfg["lr"],
        n_mc=vi_cfg["n_mc"],
        vi_generator=vi_generator,
    )
    diags = cal.posterior_diagnostics(post)

    residual = (post.mean - z_true).detach()
    rms_residual = float(torch.sqrt(torch.mean(residual.pow(2))).item())

    theta_resid, phi_resid = mesh.split_params(residual)
    rms_residual_theta = float(torch.sqrt(torch.mean(theta_resid.pow(2))).item())
    rms_residual_phi = float(torch.sqrt(torch.mean(phi_resid.pow(2))).item())

    rec = {
        # θ_dyn block — PREREG §1 primary metric.
        "entropy_theta": diags["entropy_theta"],
        "entropy_theta_per_dim": diags["entropy_theta_per_dim"],
        # φ block — reported alongside for completeness.
        "entropy_phi": diags["entropy_phi"],
        "entropy_phi_per_dim": diags["entropy_phi_per_dim"],
        # Full 56-dim — for backward compatibility with earlier dashboards.
        "entropy_nats": diags["entropy_nats"],
        "entropy_per_dim": diags["entropy_per_dim"],
        "kl_q_p": diags["kl_q_p"],
        "effective_dim": diags["effective_dim"],
        "rms_residual": rms_residual,
        "rms_residual_theta": rms_residual_theta,
        "rms_residual_phi": rms_residual_phi,
        "converged": bool(post.convergence.converged),
        "steps": int(post.convergence.steps_taken),
        "final_elbo": float(post.convergence.final_elbo),
        # PREREG §10.5 / §10.6 F1 instrumentation — full 56-dim state per window.
        # Enables offline prior-coverage test (§10.5: is z_true in 95% CI of the
        # prior?) and posterior-coverage test (§10.6 II-c: is z_true in 95% CI
        # of the posterior?). Also keeps `z_ref` per record so chained-run
        # artefacts are self-describing — no need to cross-reference provenance.
        "z_ref": z_ref.detach().tolist(),
        "z_true": z_true.detach().tolist(),
        "posterior_mean": post.mean.detach().tolist(),
        "posterior_std": post.std.detach().tolist(),
    }
    return rec, post.mean.detach(), post.std.detach()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--seed-start",
        type=int,
        default=None,
        help=(
            "Override cfg.seeds.start for this process. Use with --seed-end to "
            "split a pilot across parallel processes (each seed is self-contained "
            "on its own RNG stream, so this is reproducible and collision-free "
            "on seed_*.json output files)."
        ),
    )
    parser.add_argument(
        "--seed-end",
        type=int,
        default=None,
        help="Override cfg.seeds.end for this process (inclusive).",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.seed_start is not None:
        cfg["seeds"]["start"] = int(args.seed_start)
    if args.seed_end is not None:
        cfg["seeds"]["end"] = int(args.seed_end)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    n_modes = cfg["mesh"]["n_modes"]
    mesh = build_clements_mesh(n_modes)
    E_bank = torch.eye(n_modes, dtype=torch.complex64)

    # Input probing basis — the config knob `mesh.input_field_mode` decides.
    #
    #   "eye"          (default) — batched N-column identity. Observations
    #                               become the full |U|² (N×N) transfer
    #                               matrix. Pins the mesh up to the global
    #                               output diagonal; nullspace collapses from
    #                               ~2N phases (port-0-only) to ~N phases.
    #                               This is what makes H1 / Claim A actually
    #                               testable — with a single input vector,
    #                               ~15-20 of the 56 phases are unconstrained
    #                               and the posterior on them IS the prior,
    #                               which deterministically orders entropy
    #                               by prior width (FAB φ std = 1.81 loses
    #                               to WEAK RMS ≈ 0.91 on nullspace dims).
    #
    #   "single_port"  — single port-0 input vector. Kept only for
    #                    bit-identical reproduction of pre-review smokes.
    #                    Do NOT use for pilot runs.
    input_mode = cfg["mesh"].get("input_field_mode", "eye")
    if input_mode == "eye":
        input_field = E_bank  # (N, N); intensity = |U @ E_bank|² = |U|²
    elif input_mode == "single_port":
        input_field = E_bank[:, 0]  # (N,); intensity = |U[:, 0]|² (degenerate)
    else:
        raise ValueError(
            f"Unknown mesh.input_field_mode: {input_mode!r} (expected 'eye' or 'single_port')"
        )

    run_prov = write_run_provenance(out_dir, args.config, cfg)
    print(
        f"run_provenance git={run_prov['git_sha']} "
        f"cfg_sha={run_prov['config_sha256'][:12]} "
        f"torch={run_prov['torch_version']}"
    )

    fab_std, fab_provenance = build_fab_std(mesh, cfg["prior"])
    prov_path = out_dir / "fab_std_provenance.json"
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(fab_provenance, f, indent=2)
    drift_std_vec = build_block_std(mesh, cfg["drift"])
    control_std_vec = build_block_std(mesh, cfg["control"])
    print(
        f"fab_std source={fab_provenance['source']} "
        f"θ_std={float(fab_std[0]):.4f} φ_std={float(fab_std[-1]):.4f} "
        f"n_mzi={mesh.n_mzi} wrote={prov_path}"
    )
    print(
        f"drift θ={float(drift_std_vec[0]):.4f} φ={float(drift_std_vec[-1]):.4f}  "
        f"control θ={float(control_std_vec[0]):.4f} φ={float(control_std_vec[-1]):.4f}  "
        f"shot_coeff={cfg['noise']['shot_coeff']}"
    )

    transition_names = cfg["transition_modes"]
    for seed in range(cfg["seeds"]["start"], cfg["seeds"]["end"] + 1):
        gen = torch.Generator().manual_seed(seed)
        z_ref = 0.3 * torch.randn(mesh.n_params, generator=gen)
        drift_traj = sample_drift_trajectory(
            drift_std=drift_std_vec,
            n_windows=cfg["drift"]["n_windows"],
            corr_length=cfg["drift"]["correlation_length"],
            rng=gen,
        )
        control_prime = int(cfg.get("rng", {}).get("control_prime", 7919))
        control_gen = torch.Generator().manual_seed(seed * control_prime)
        control_traj = sample_control_trajectory(
            control_std=control_std_vec,
            n_windows=cfg["drift"]["n_windows"],
            rng=control_gen,
        )

        records: list[dict[str, Any]] = []
        # AR(1) correlation coefficient — both the ground-truth drift process
        # (sample_drift_trajectory) AND the PHYSICS_RELAY predictive step use
        # this ρ. Coupling them intentionally: PHYSICS_RELAY is "know the truth
        # generative process up to the fabrication uncertainty", not "guess ρ".
        rho = math.exp(-1.0 / max(cfg["drift"]["correlation_length"], 1e-9))
        for snr_idx, snr_cfg in enumerate(cfg["noise"]["snr_conditions"]):
            m = float(snr_cfg["sigma_multiplier"])
            sigma_read = cfg["noise"]["intensity_sigma"] * m
            shot_coeff = cfg["noise"]["shot_coeff"] * m * m
            for transition_name in transition_names:
                transition = TransitionMode(transition_name)
                for mode_name in cfg["prior_modes"]:
                    mode = PriorMode(mode_name)
                    # Reset the relay chain at the start of each
                    # (snr × transition × prior_mode) stream: window 0 sees
                    # z_ref with fab_std. Chains do NOT cross prior_mode
                    # boundaries — each mode gets its own trajectory, which
                    # is what the 3×3 comparison requires.
                    relay_mean = z_ref.clone()
                    relay_std = fab_std.clone()  # only consumed by PHYSICS_RELAY
                    for w in range(cfg["drift"]["n_windows"]):
                        rng_cfg = cfg.get("rng", {})
                        obs_prime = int(rng_cfg.get("obs_prime", 1000))
                        vi_prime_offset = int(rng_cfg.get("vi_prime_offset", 10_000_000))
                        vi_prime_seed = int(rng_cfg.get("vi_prime_seed", 10_000))
                        vi_prime_snr = int(rng_cfg.get("vi_prime_snr", 100))
                        # obs_gen: deterministic on (seed, window). Identical
                        # observation across all (snr × transition × prior)
                        # cells for the same window, scaled by sigma_obs.
                        obs_gen = torch.Generator().manual_seed(seed * obs_prime + w)
                        # vi_gen: deterministic on (seed, snr_idx, w). MC eps
                        # stream identical across (prior × transition) cells
                        # — paired comparison honesty invariant.
                        vi_seed = (
                            vi_prime_offset
                            + seed * vi_prime_seed
                            + snr_idx * vi_prime_snr
                            + w
                        )
                        vi_gen = torch.Generator().manual_seed(vi_seed)

                        is_first_window = (w == 0)
                        if transition is TransitionMode.FROZEN or is_first_window:
                            effective_prior_mean = z_ref
                            effective_prior_std = fab_std
                        elif transition is TransitionMode.POSTERIOR_RELAY:
                            effective_prior_mean = relay_mean
                            effective_prior_std = fab_std
                        elif transition is TransitionMode.PHYSICS_RELAY:
                            effective_prior_mean, effective_prior_std = kalman_ar1_predict(
                                relay_mean=relay_mean,
                                relay_std=relay_std,
                                z_ref=z_ref,
                                drift_std=drift_std_vec,
                                control_std=control_std_vec,
                                rho=rho,
                            )
                        else:
                            raise ValueError(f"Unknown TransitionMode: {transition}")

                        rec, post_mean, post_std = run_single_cell(
                            mesh=mesh,
                            input_field=input_field,
                            z_ref=z_ref,
                            drift=drift_traj[w],
                            control=control_traj[w],
                            sigma_read=sigma_read,
                            shot_coeff=shot_coeff,
                            prior_mode=mode,
                            prior_mean=effective_prior_mean,
                            fab_std=effective_prior_std,
                            vi_cfg=cfg["vi"],
                            obs_rng=obs_gen,
                            vi_generator=vi_gen,
                        )
                        if transition in (
                            TransitionMode.POSTERIOR_RELAY,
                            TransitionMode.PHYSICS_RELAY,
                        ):
                            relay_mean = post_mean
                        if transition is TransitionMode.PHYSICS_RELAY:
                            relay_std = post_std
                        rec.update({
                            "seed": seed,
                            "mode": mode_name,
                            "transition": transition_name,
                            "snr_condition": snr_cfg["name"],
                            "window": w,
                        })
                        records.append(rec)
                        print(
                            f"seed={seed} trans={transition_name:>16} "
                            f"mode={mode_name:>18} snr={snr_cfg['name']:>8} "
                            f"w={w:2d} Hθ={rec['entropy_theta']:+6.2f} "
                            f"Hφ={rec['entropy_phi']:+6.2f} "
                            f"rmsθ={rec['rms_residual_theta']:.4f} "
                            f"rmsφ={rec['rms_residual_phi']:.4f} "
                            f"conv={rec['converged']} steps={rec['steps']:4d}"
                        )

        out_path = out_dir / f"seed_{seed:03d}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

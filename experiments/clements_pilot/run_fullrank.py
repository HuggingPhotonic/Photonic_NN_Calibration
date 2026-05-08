"""Full-rank-VI pilot runner for the clean-methodology Clements pipeline.

Companion to `run.py` with an IDENTICAL outer driver (seed loop,
transitions, priors, RNG primes) but substituting the diagonal VI fit
for a full-rank Cholesky-parametrized one (`fit_vi_full_rank`). Written
for PREREG §10.8 confirmatory C.4 after F3 rejected the diagonal-VI
gate: |ΔH_theta| = 1.2 nats (FAB) / 1.6 nats (NO_PRIOR) > 0.5 nats.

Output schema mirrors `run.py`'s seed_*.json so downstream analyze_c4.py
and the Holm-6 pipeline consume it unchanged; a `vi_family: "fullrank"`
marker is added on each record.

For PHYSICS_RELAY: we extract the marginal std sqrt(diag(L L^T)) from
the full-rank posterior and feed it to `kalman_ar1_predict` as the
per-parameter relay σ. The AR(1) predict step already treats the
posterior covariance as diagonal, so this change is consistent with
PHYSICS_RELAY's semantics — ONLY the VI family (θ-estimate step)
changes; the transition dynamics are identical to `run.py`.

Usage:
    python -m experiments.clements_pilot.run_fullrank \\
        --config experiments/clements_pilot/config_c4_n60_fullrank.yaml \\
        [--seed-start S --seed-end E]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from src.calibrator import (
    ClementsCalibrator,
    ELBOTolerance,
    JointObservation,
    build_clements_mesh,
    clements_unitary,
    intensity_from_unitary,
)
from src.calibrator.clements import ClementsMesh
from src.calibrator.full_rank import (
    entropy_mvn,
    fit_vi_full_rank,
    kl_full_to_diag_prior,
)
from src.likelihood.joint import NoiseModel
from src.priors.modes import PriorMode, TransitionMode, kalman_ar1_predict

from experiments.clements_pilot.f3_fullrank import (
    build_fullrank_elbo_fn,
    entropy_theta_full_rank,
)
from experiments.clements_pilot.run import (
    build_block_std,
    build_fab_std,
    load_config,
    sample_control_trajectory,
    sample_drift_trajectory,
    write_run_provenance,
)


def _effective_dim_from_L(L: torch.Tensor) -> float:
    """Participation ratio of eig(LL^T), matching `summarize_posterior`'s
    definition for the diagonal case (sum(λ))² / sum(λ²). For L diagonal
    this reduces to (Σ σ_i²)² / Σ σ_i⁴, the value the diagonal code path
    reports."""
    Sigma = L @ L.T
    eig = torch.linalg.eigvalsh(Sigma)
    eig = eig.clamp_min(0.0)
    s1 = float(eig.sum().item())
    s2 = float(eig.pow(2).sum().item())
    if s2 <= 0.0:
        return 0.0
    return s1 * s1 / s2


def run_single_cell_fullrank(
    *,
    mesh: ClementsMesh,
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
    vi_seed: int,
) -> tuple[dict[str, float], torch.Tensor, torch.Tensor]:
    """Full-rank analogue of `run.run_single_cell`.

    Same forward model, same prior construction (via ClementsCalibrator
    which owns the PriorMode resolution). We reuse the calibrator only
    to build the prior and then hand the prior / obs / noise to the
    full-rank ELBO closure — `fit_window` (diagonal) is never called.

    Returns (record, posterior_mean, posterior_marginal_std). The third
    value is sqrt(diag(L L^T)), consumed by PHYSICS_RELAY in the caller.
    """
    z_true = z_ref + drift + control
    U = clements_unitary(mesh, z_true)
    I_clean = intensity_from_unitary(U, input_field)
    shot_var = shot_coeff * I_clean.clamp_min(0.0)
    sigma_obs = torch.sqrt(sigma_read * sigma_read + shot_var)
    I_obs = I_clean + sigma_obs * torch.randn(I_clean.shape, generator=obs_rng)

    noise = NoiseModel(
        intensity_sigma=torch.tensor(sigma_read, dtype=torch.float32),
        shot_coeff=torch.tensor(shot_coeff, dtype=torch.float32),
    )
    obs = JointObservation(intensity_mean=I_obs)
    cal = ClementsCalibrator(
        mesh=mesh,
        input_field=input_field,
        noise=noise,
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

    # ---- Diagonal warm-start fit (same recipe as run.py's fit_window) ----
    vi_gen_diag = torch.Generator().manual_seed(vi_seed)
    post_diag = cal.fit_window(
        obs, prior, tol, lr=vi_cfg["lr"], n_mc=vi_cfg["n_mc"], vi_generator=vi_gen_diag
    )

    # ---- Full-rank refinement warm-started from diag optimum ----
    # Init L = diag(σ_diag*) + zero off-tril so ELBO_full(step=0) = ELBO_diag*.
    # Matches the F3 fix (experiments.clements_pilot.f3_fullrank.run_one_cell)
    # — cold-start from the prior gave ELBO_full < ELBO_diag in 6/12 (FAB)
    # and 12/12 (NO_PRIOR) F3 cells, violating the monotone-improvement
    # invariant. Warm-start guarantees monotonicity modulo MC noise.
    d = mesh.n_params
    n_off = d * (d - 1) // 2
    init_mean = post_diag.mean.detach().clone()
    init_log_diag = post_diag.std.detach().clamp_min(1e-6).log().clone()
    init_off_tril = torch.zeros(n_off)

    n_mc_full = int(vi_cfg.get("n_mc_full", vi_cfg["n_mc"]))
    max_steps_full = int(vi_cfg.get("max_steps_full", vi_cfg["max_steps"]))
    tol_full = ELBOTolerance(
        rel_tol=vi_cfg["rel_tol"],
        patience_steps=vi_cfg["patience_steps"],
        min_steps=vi_cfg["min_steps"],
        max_steps=max_steps_full,
        smoothing=vi_cfg["smoothing"],
    )

    vi_gen = torch.Generator().manual_seed(vi_seed)
    elbo_fn = build_fullrank_elbo_fn(
        mesh=mesh,
        input_field=input_field,
        noise=noise,
        obs=obs,
        prior_mean=prior.mean,
        prior_std=prior.std,
        n_mc=n_mc_full,
        vi_generator=vi_gen,
    )
    mean, L, report = fit_vi_full_rank(
        init_mean, init_log_diag, init_off_tril, elbo_fn, tol_full, lr=vi_cfg["lr"]
    )

    n_mzi = mesh.n_mzi
    H_theta, H_theta_pd = entropy_theta_full_rank(L, n_mzi)
    # φ block — same machinery on L[n_mzi:, :] rows.
    H_phi, H_phi_pd = entropy_theta_full_rank(
        torch.cat([torch.zeros(d - n_mzi, n_mzi), L[n_mzi:, n_mzi:]], dim=-1)
        if False  # kept symmetric with theta version — we just need rows [n_mzi:]
        else L[n_mzi:, :],
        d - n_mzi,
    )
    H_all = float(entropy_mvn(L).item())
    H_all_pd = H_all / d

    kl_qp = float(kl_full_to_diag_prior(mean, L, prior.mean, prior.std).item())
    eff_dim = _effective_dim_from_L(L)

    # Marginal std — σ_i² = Σ_ii = Σ_j L_ij². sqrt gives the per-param
    # posterior std that run.py's schema expects in `posterior_std`.
    marginal_std = L.pow(2).sum(dim=-1).clamp_min(0.0).sqrt()

    residual = (mean - z_true).detach()
    rms_residual = float(torch.sqrt(torch.mean(residual.pow(2))).item())
    theta_resid, phi_resid = mesh.split_params(residual)
    rms_residual_theta = float(torch.sqrt(torch.mean(theta_resid.pow(2))).item())
    rms_residual_phi = float(torch.sqrt(torch.mean(phi_resid.pow(2))).item())

    rec = {
        "entropy_theta": H_theta,
        "entropy_theta_per_dim": H_theta_pd,
        "entropy_phi": H_phi,
        "entropy_phi_per_dim": H_phi_pd,
        "entropy_nats": H_all,
        "entropy_per_dim": H_all_pd,
        "kl_q_p": kl_qp,
        "effective_dim": eff_dim,
        "bimodality": None,  # not defined under full-rank (diagnostic only)
        "rms_residual": rms_residual,
        "rms_residual_theta": rms_residual_theta,
        "rms_residual_phi": rms_residual_phi,
        "converged": bool(report.converged),
        "steps": int(report.steps_taken),
        "final_elbo": float(report.final_elbo),
        "vi_family": "fullrank",
        "z_ref": z_ref.detach().tolist(),
        "z_true": z_true.detach().tolist(),
        "posterior_mean": mean.detach().tolist(),
        "posterior_std": marginal_std.detach().tolist(),
    }
    return rec, mean.detach(), marginal_std.detach()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=None)
    parser.add_argument("--seed-end", type=int, default=None)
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
    input_mode = cfg["mesh"].get("input_field_mode", "eye")
    if input_mode == "eye":
        input_field = E_bank
    elif input_mode == "single_port":
        input_field = E_bank[:, 0]
    else:
        raise ValueError(f"Unknown mesh.input_field_mode: {input_mode!r}")

    run_prov = write_run_provenance(out_dir, args.config, cfg)
    print(
        f"run_provenance git={run_prov['git_sha']} "
        f"cfg_sha={run_prov['config_sha256'][:12]} "
        f"torch={run_prov['torch_version']} family=fullrank"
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
        rho = math.exp(-1.0 / max(cfg["drift"]["correlation_length"], 1e-9))
        for snr_idx, snr_cfg in enumerate(cfg["noise"]["snr_conditions"]):
            m = float(snr_cfg["sigma_multiplier"])
            sigma_read = cfg["noise"]["intensity_sigma"] * m
            shot_coeff = cfg["noise"]["shot_coeff"] * m * m
            for transition_name in transition_names:
                transition = TransitionMode(transition_name)
                for mode_name in cfg["prior_modes"]:
                    mode = PriorMode(mode_name)
                    relay_mean = z_ref.clone()
                    relay_std = fab_std.clone()
                    for w in range(cfg["drift"]["n_windows"]):
                        rng_cfg = cfg.get("rng", {})
                        obs_prime = int(rng_cfg.get("obs_prime", 1000))
                        vi_prime_offset = int(rng_cfg.get("vi_prime_offset", 10_000_000))
                        vi_prime_seed = int(rng_cfg.get("vi_prime_seed", 10_000))
                        vi_prime_snr = int(rng_cfg.get("vi_prime_snr", 100))
                        obs_gen = torch.Generator().manual_seed(seed * obs_prime + w)
                        vi_seed = (
                            vi_prime_offset
                            + seed * vi_prime_seed
                            + snr_idx * vi_prime_snr
                            + w
                        )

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

                        rec, post_mean, post_marginal_std = run_single_cell_fullrank(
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
                            vi_seed=vi_seed,
                        )
                        if transition in (
                            TransitionMode.POSTERIOR_RELAY,
                            TransitionMode.PHYSICS_RELAY,
                        ):
                            relay_mean = post_mean
                        if transition is TransitionMode.PHYSICS_RELAY:
                            relay_std = post_marginal_std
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

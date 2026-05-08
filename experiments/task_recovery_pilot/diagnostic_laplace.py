"""Diagnostic C: Laplace/MAP posterior at window 0, same prior + same
observation as VI saw. Answers: does the neg-log-posterior HAVE a
mode near z_true, and does a non-stochastic optimizer find it?

If MAP is significantly closer to z_true than VI's z_hat:
    → VI's ELBO optimization is the bottleneck. Fix: more n_mc,
      lower lr, better initialization, or just drop VI for a Laplace
      posterior (point estimate + Hessian inverse).

If MAP is ≈ same distance as VI (~0.83 of drift):
    → The neg-log-posterior literally does not have its mode at z_true
      given this prior + this observation. Either the prior is too
      tight (pulling toward z_ref), the likelihood is too weak
      (σ_read=0.02 + 256 obs insufficient), or both. Fix:
      more probes, lower σ_read, or widen the prior.

We start from several initializations to rule out local minima.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import yaml

from src.calibrator import build_clements_mesh, clements_unitary, intensity_from_unitary
from src.calibrator.clements import ClementsMesh
from src.priors.fabrication import fabrication_monte_carlo, load_coupler_lut


def build_fab_std_tensor(mesh: ClementsMesh, prior_cfg: dict) -> torch.Tensor:
    """Same pushforward as run.build_fab_std, minimal copy for this script."""
    fab_cfg = prior_cfg["fabrication"]
    lut_path = Path(fab_cfg["coupler_lut_path"]).resolve()
    matrix_key = fab_cfg["coupler_matrix_key"]
    luts = load_coupler_lut(lut_path, matrix_keys=(matrix_key,))
    import numpy as np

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


def neg_log_posterior(
    params: torch.Tensor,
    *,
    mesh: ClementsMesh,
    input_field: torch.Tensor,
    I_obs: torch.Tensor,
    sigma_read: float,
    shot_coeff: float,
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
) -> torch.Tensor:
    """Exact same Gaussian prior + observed-intensity likelihood as VI."""
    U = clements_unitary(mesh, params)
    pred = intensity_from_unitary(U, input_field)
    read_var = torch.full_like(pred, sigma_read * sigma_read)
    shot_var = shot_coeff * I_obs.clamp_min(0.0)
    sigma = (read_var + shot_var).sqrt().clamp_min(1e-12)
    # Gaussian log-likelihood (per-element, then summed)
    log_lik = (-0.5 * ((I_obs - pred) / sigma).pow(2) - sigma.log()).sum()
    # Diag-Gaussian prior
    log_prior = (-0.5 * ((params - prior_mean) / prior_std).pow(2) - prior_std.log()).sum()
    return -(log_lik + log_prior)


def map_optimize(
    init: torch.Tensor,
    nll_fn,
    *,
    max_iter: int = 2000,
    tol: float = 1e-8,
) -> tuple[torch.Tensor, float, int]:
    p = init.clone().detach().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [p],
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=tol,
        tolerance_change=tol,
        history_size=50,
        line_search_fn="strong_wolfe",
    )
    state = {"final_loss": 0.0, "iters": 0}

    def closure():
        opt.zero_grad()
        loss = nll_fn(p)
        loss.backward()
        state["final_loss"] = float(loss.item())
        state["iters"] += 1
        return loss

    opt.step(closure)
    return p.detach(), state["final_loss"], state["iters"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=Path("outputs/task_recovery_pilot_smoke/seed_000.json"))
    ap.add_argument("--config", type=Path, default=Path("experiments/task_recovery_pilot/config_clements_mnist_smoke.yaml"))
    ap.add_argument("--windows", type=int, nargs="+", default=[0])
    args = ap.parse_args()

    with open(args.json, "r", encoding="utf-8") as f:
        records = json.load(f)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    n_modes = int(cfg["mesh"]["n_modes"])
    mesh = build_clements_mesh(n_modes)
    input_field = torch.eye(n_modes, dtype=torch.complex64)
    sigma_read = float(cfg["noise"]["intensity_sigma"])
    shot_coeff = float(cfg["noise"]["shot_coeff"])
    obs_prime = int(cfg["rng"]["obs_prime"])

    fab_std = build_fab_std_tensor(mesh, cfg["prior"])
    print(
        f"loaded: N={n_modes}  fab_std θ={fab_std[0].item():.4f} φ={fab_std[-1].item():.4f}  "
        f"σ_read={sigma_read}  shot_coeff={shot_coeff}"
    )

    for w in args.windows:
        # seed_000.json is zero-indexed by window order
        rec = next(r for r in records if r["window"] == w and r["seed"] == 0)
        z_ref = torch.tensor(rec["z_ref"], dtype=torch.float32)
        z_true = torch.tensor(rec["z_true"], dtype=torch.float32)
        z_hat_vi = torch.tensor(rec["posterior_mean"], dtype=torch.float32)

        # Prior at this window. w=0 is identically (z_ref, fab_std) no matter
        # the transition; for the diagnostic we stick to w=0 so the prior is
        # definitive. Later windows would need to replay the Kalman chain.
        if w != 0:
            print(f"  (w={w}): using a simplified (z_ref, fab_std) prior — cross-check only)")
        prior_mean = z_ref
        prior_std = fab_std

        # Recreate I_obs with the SAME RNG seed as run.py used.
        with torch.no_grad():
            U_true = clements_unitary(mesh, z_true)
            I_clean = intensity_from_unitary(U_true, input_field)
            shot_var_clean = shot_coeff * I_clean.clamp_min(0.0)
            sigma_obs = torch.sqrt(
                torch.full_like(I_clean, sigma_read * sigma_read) + shot_var_clean
            )
            obs_gen = torch.Generator().manual_seed(0 * obs_prime + w)
            I_obs = I_clean + sigma_obs * torch.randn(I_clean.shape, generator=obs_gen)

        def nll(p):
            return neg_log_posterior(
                p,
                mesh=mesh,
                input_field=input_field,
                I_obs=I_obs,
                sigma_read=sigma_read,
                shot_coeff=shot_coeff,
                prior_mean=prior_mean,
                prior_std=prior_std,
            )

        d_vi = float((z_hat_vi - z_true).pow(2).mean().sqrt().item())
        d_prior_vs_true = float((z_ref - z_true).pow(2).mean().sqrt().item())

        print(f"\n=== window {w} ===")
        print(f"  VI z_hat:     |z_hat_VI - z_true| = {d_vi:.4f}")
        print(f"  prior mean:   |z_ref    - z_true| = {d_prior_vs_true:.4f}")
        print(f"  NLL at z_true: {float(nll(z_true).item()):.4f}")
        print(f"  NLL at z_ref : {float(nll(z_ref).item()):.4f}")
        print(f"  NLL at z_hat_VI: {float(nll(z_hat_vi).item()):.4f}")

        # Three restarts: from prior mean (honest warm start, what VI does),
        # from VI's z_hat (local refinement from VI's answer), and from
        # z_true (oracle — confirms the NLL objective has its min there).
        for label, init in (("from z_ref (prior)", z_ref), ("from z_hat_VI", z_hat_vi), ("from z_true (oracle)", z_true)):
            z_map, loss, iters = map_optimize(init, nll)
            d_map = float((z_map - z_true).pow(2).mean().sqrt().item())
            d_map_prior = float((z_map - z_ref).pow(2).mean().sqrt().item())
            print(
                f"  MAP {label:28s}  |z_MAP - z_true| = {d_map:.4f}  "
                f"|z_MAP - z_ref| = {d_map_prior:.4f}  NLL={loss:.3f}  iters={iters}"
            )


if __name__ == "__main__":
    main()

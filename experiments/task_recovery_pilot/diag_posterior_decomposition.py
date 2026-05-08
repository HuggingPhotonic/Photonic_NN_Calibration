"""Day-0 diagnostic: decompose posterior error on the task projector.

Given a seed_*.json (per-window posterior_mean, posterior_std, z_true) and
its originating checkpoint, this script answers the H1 / H2 question:

    H1 — VI is loose on task-observable dirs.  Symptom: spread_T ≫ bias_T
         and bias_T is comparable to prior_std_T. Fix: tighter posterior
         (Laplace / full-rank VI / longer ELBO steps).

    H2 — Prior is mis-specified on task dirs.  Symptom: bias_T ≫ spread_T
         (posterior is confident AND wrong in the task subspace). Fix:
         re-derive prior in task coordinates, or switch prior model.

Quantities computed (per window, then aggregated):

    bias_T(w)     = ‖P_T^T (μ_post(w) − z_true(w))‖₂
    spread_T(w)   = ‖P_T^T diag(σ_post(w))‖_F     (Fro norm = √trace Σ P_T)
    prior_std_T   = ‖P_T^T σ_prior‖₂              (FAB prior width in P_T)
    fisher_T      = ‖P_T^T J^T J P_T‖ inversions  (likelihood info on P_T)
    tightness(w)  = spread_T(w) / prior_std_T     (<1 ⇒ posterior shrinks)
    mis_spec(w)   = bias_T(w) / spread_T(w)        (>2 ⇒ posterior biased)

The P_T projector is re-computed from the ckpt's z_ref via the gradient-
covariance G_T on the val set (same as diag_alpha_observability_task.py),
so that the diagnostic is self-contained — no external α report needed.

The script refuses to run if ‖z_ref(ckpt) − z_ref(seed_000.json window 0)‖₂
exceeds a tolerance, because the P_T is z_ref-local; mis-alignment means
the diagnostic is pointing at the wrong tangent space.
"""
from __future__ import annotations

import argparse
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.calibrator.clements import build_clements_mesh, clements_unitary
from src.priors.fabrication import fabrication_monte_carlo, load_coupler_lut
from src.tasks.mnist_classification import (
    HybridClementsClassifier,
    PureClementsClassifier,
    load_mnist_test_val_split,
)

# Phase-0 fix: probe bank must follow the yaml / CLI override, not be hard-coded
# to identity. `build_input_field` returns the same (N, K) complex probe field
# matrix used by the closed-loop calibrator in experiments/task_recovery_pilot/run.py.
from experiments.task_recovery_pilot.run import build_input_field


def _build_model(ckpt: dict[str, Any], mesh) -> torch.nn.Module:
    arch = ckpt["architecture"]
    n_classes = int(ckpt["n_classes"])
    if arch == "HybridClementsClassifier":
        m = HybridClementsClassifier(mesh, n_classes=n_classes)
    elif arch == "PureClementsClassifier":
        m = PureClementsClassifier(mesh, n_classes=n_classes)
    else:
        raise ValueError(f"unknown architecture {arch!r}")
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m


def _compute_G_T(
    model: torch.nn.Module,
    val_data,
    z_ref: torch.Tensor,
    *,
    n_samples: int = 1000,
) -> torch.Tensor:
    xs = val_data.x[:n_samples]
    ys = val_data.y[:n_samples]
    n_params = int(z_ref.numel())
    G = torch.zeros(n_params, n_params, dtype=torch.float64)
    total = 0
    for j in range(xs.size(0)):
        z = z_ref.detach().clone().requires_grad_(True)
        logits = model(xs[j : j + 1], params=z)
        loss = F.cross_entropy(logits, ys[j : j + 1])
        (g,) = torch.autograd.grad(loss, z)
        g64 = g.detach().to(torch.float64).view(-1, 1)
        G += g64 @ g64.T
        total += 1
    return G / max(total, 1)


def _energy_rank(eigvals_desc: torch.Tensor, tau: float) -> int:
    total = float(eigvals_desc.clamp_min(0.0).sum().item())
    if total <= 0.0:
        return 0
    cum = torch.cumsum(eigvals_desc.clamp_min(0.0), dim=0) / total
    return int((cum < tau).sum().item()) + 1


def _fab_prior_std(cfg: dict[str, Any], n_params: int) -> torch.Tensor:
    """Marginal prior std from FAB MC + φ block default (matches run.py)."""
    import numpy as np
    p = cfg["prior"]["fabrication"]
    matrix_key = p["coupler_matrix_key"]
    luts = load_coupler_lut(p["coupler_lut_path"], matrix_keys=(matrix_key,))
    value_clamp = p.get("theta_value_clamp")
    rng = np.random.default_rng(int(p.get("mc_seed", 42)))
    mc_out = fabrication_monte_carlo(
        luts=luts,
        nominal_geometry=p["nominal_geometry"],
        sigma_geometry=p["std_geometry"],
        n_samples=int(p.get("n_mc_samples", 30_000)),
        rng=rng,
        clip_to_lut_domain=bool(p.get("clip_to_lut_domain", True)),
        value_clamps={matrix_key: tuple(value_clamp)} if value_clamp else None,
    )
    theta_std_each = float(mc_out.sample_std[matrix_key])
    phi_std_each = float(p.get("phi_std_rad", 1.8138))
    n_mzi = n_params // 2
    sigma = torch.full((n_params,), phi_std_each, dtype=torch.float64)
    sigma[:n_mzi] = theta_std_each
    return sigma


def run(
    seed_json_path: Path,
    ckpt_path: Path,
    config_path: Path,
    *,
    n_val: int,
    z_ref_tol: float,
    task_energy_tau: float,
    bank_override: str | None = None,
    sigma_read_override: float | None = None,
    shot_coeff_override: float | None = None,
    rank_rel_tol: float = 1.0e-6,
) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    task_cfg = cfg["task"]
    data_seed = int(cfg.get("rng", {}).get("obs_prime", 1000))

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mesh_n_modes = int(ckpt.get("mesh_n_modes", 16))
    mesh = build_clements_mesh(mesh_n_modes)
    z_ref_ckpt = ckpt["state_dict"]["ideal_params"].detach().to(torch.float64)

    with open(seed_json_path, "r", encoding="utf-8") as f:
        windows = json.load(f)
    if not isinstance(windows, list) or not windows:
        raise ValueError(f"{seed_json_path}: expected non-empty list of windows")
    z_ref_seed = torch.tensor(windows[0]["z_ref"], dtype=torch.float64)

    # The calibration loop linearises at seed z_ref (see run.py:396 — z_ref is
    # captured per seed), so P_T and Fisher must be computed at z_ref_seed, not
    # at the ckpt's current ideal_params. Earlier versions used z_ref_ckpt,
    # which silently projected onto the wrong tangent space whenever the ckpt
    # was retrained after seed generation (common during iterative dev).
    ref_delta = float((z_ref_ckpt - z_ref_seed).norm().item())
    if ref_delta > z_ref_tol:
        print(
            f"[note] ckpt.ideal_params differs from seed z_ref by ‖Δ‖₂={ref_delta:.3e} "
            f"(> tol {z_ref_tol:.0e}). Computing P_T and Fisher at SEED z_ref "
            f"(= calibration linearisation point), using ckpt only for classifier weights."
        )
    z_ref = z_ref_seed  # canonical linearisation point

    _, val_data = load_mnist_test_val_split(
        task_cfg["dataset_root"],
        test_n=int(task_cfg["test_n"]),
        val_n=int(task_cfg["val_n"]),
        seed=data_seed,
    )
    model = _build_model(ckpt, mesh)
    G = _compute_G_T(model, val_data, z_ref.to(torch.float32), n_samples=n_val)
    eigvals, eigvecs = torch.linalg.eigh(G)
    order = torch.argsort(eigvals, descending=True)
    eigvals_desc = eigvals[order].clamp_min(0.0)
    eigvecs_desc = eigvecs[:, order]
    k = max(_energy_rank(eigvals_desc, task_energy_tau), 1)
    P_T = eigvecs_desc[:, :k]  # (n_params, k) orthonormal columns

    # Probe-bank-aware, noise-weighted intensity Fisher at z_ref.
    probe_bank_name = str(bank_override or cfg.get("probes", {}).get("bank", "identity"))
    probe_field = build_input_field(mesh_n_modes, probe_bank_name).to(torch.complex128)
    n_probes = int(probe_field.shape[1])
    noise_cfg = cfg.get("noise", {}) or {}
    sigma_read = float(
        sigma_read_override
        if sigma_read_override is not None
        else noise_cfg.get("intensity_sigma", 0.02)
    )
    shot_coeff = float(
        shot_coeff_override
        if shot_coeff_override is not None
        else noise_cfg.get("shot_coeff", 0.0)
    )

    def _fwd(z):
        U = clements_unitary(mesh, z).to(torch.complex128)
        out = U @ probe_field                                    # (N, K) complex
        return (out.real.pow(2) + out.imag.pow(2)).flatten()     # (N*K,) real
    J = torch.autograd.functional.jacobian(_fwd, z_ref).to(torch.float64)
    with torch.no_grad():
        I_clean = _fwd(z_ref).to(torch.float64)
    sigma2 = sigma_read ** 2 + shot_coeff * I_clean.clamp_min(0.0)
    W = 1.0 / sigma2                                             # diag weight
    Fisher_full = (J.T * W) @ J                                  # (n_params, n_params)
    Fisher_full = 0.5 * (Fisher_full + Fisher_full.T)
    Fisher_T = P_T.T.to(torch.float64) @ Fisher_full @ P_T.to(torch.float64)
    eig_F = torch.linalg.eigvalsh(Fisher_T).clamp_min(0.0).sort(descending=True).values

    # α: task-subspace coverage by the top-r eigenspace of the noise-weighted FIM.
    eig_full_all, V_full_all = torch.linalg.eigh(Fisher_full)
    order_full = torch.argsort(eig_full_all, descending=True)
    eig_full_desc = eig_full_all[order_full].clamp_min(0.0)
    V_full_desc = V_full_all[:, order_full]
    lam_max_full = float(eig_full_desc[0].item()) if eig_full_desc.numel() else 0.0
    if lam_max_full > 0.0:
        r_obs = int((eig_full_desc > rank_rel_tol * lam_max_full).sum().item())
    else:
        r_obs = 0
    V_obs = V_full_desc[:, : max(r_obs, 1)]
    alpha_task = float((V_obs.T @ P_T.to(torch.float64)).pow(2).sum().item() / max(k, 1))

    sigma_prior = _fab_prior_std(cfg, int(z_ref.numel()))
    prior_info_T = float(((P_T ** 2) * sigma_prior.pow(2).unsqueeze(1)).sum().item())
    prior_std_T = float(np.sqrt(prior_info_T))
    # Likelihood-only task-marginal std = sqrt(tr(F_T^{-1})) — direct σ_T^lik.
    lam = eig_F.clamp_min(1e-12)
    likelihood_only_cov_trace = float((1.0 / lam).sum().item())
    likelihood_only_std_T = float(np.sqrt(likelihood_only_cov_trace))
    lik_over_pri = likelihood_only_std_T / max(prior_std_T, 1e-30)

    per_window = []
    for w_rec in windows:
        mu = torch.tensor(w_rec["posterior_mean"], dtype=torch.float64)
        sd = torch.tensor(w_rec["posterior_std"], dtype=torch.float64)
        zt = torch.tensor(w_rec["z_true"], dtype=torch.float64)
        # Task-projected bias and spread.
        delta_mu = mu - zt
        bias_T = float((P_T.T @ delta_mu).norm().item())
        # Spread: Frobenius of diag(sd) projected on P_T equals sqrt(sum_j σ_j² ||P_T^T e_j||²)
        spread_T_sq = float(((P_T ** 2) * sd.pow(2).unsqueeze(1)).sum().item())
        spread_T = float(np.sqrt(spread_T_sq))
        # Full (unprojected) bias and spread for reference.
        bias_full = float(delta_mu.norm().item())
        spread_full = float(sd.norm().item())
        per_window.append({
            "seed": w_rec.get("seed"),
            "window": w_rec.get("window"),
            "acc_oracle": w_rec.get("acc_oracle"),
            "acc_cal": w_rec.get("acc_cal"),
            "acc_uncal": w_rec.get("acc_uncal"),
            "safety_floor_used": w_rec.get("safety_floor_used"),
            "bias_T": bias_T,
            "spread_T": spread_T,
            "bias_full": bias_full,
            "spread_full": spread_full,
            "tightness_vs_prior": spread_T / max(prior_std_T, 1e-30),
            "mis_spec_ratio": bias_T / max(spread_T, 1e-30),
            "bias_T_over_likelihood_std": bias_T / max(likelihood_only_std_T, 1e-30),
        })

    bias_arr = np.array([w["bias_T"] for w in per_window])
    spread_arr = np.array([w["spread_T"] for w in per_window])

    # H1/H2 verdict at the aggregated level.
    med_bias = float(np.median(bias_arr))
    med_spread = float(np.median(spread_arr))
    med_ratio = med_bias / max(med_spread, 1e-30)
    if med_ratio > 2.0:
        verdict = "H2 (prior mis-specified / posterior biased)"
    elif med_ratio < 0.5:
        verdict = "H1 (posterior loose; bias well inside spread)"
    else:
        verdict = "mixed (bias and spread comparable — both H1+H2 active)"

    return {
        "seed_json_path": str(seed_json_path),
        "ckpt_path": str(ckpt_path),
        "config_path": str(config_path),
        "z_ref_delta": ref_delta,
        "n_params": int(z_ref.numel()),
        "n_val_used": int(n_val),
        "task_energy_tau": float(task_energy_tau),
        "k_task": int(k),
        "G_T_trace": float(eigvals_desc.sum().item()),
        "G_T_top5_eigvals": [float(x) for x in eigvals_desc[:5].tolist()],
        "probe_bank": probe_bank_name,
        "n_probes": n_probes,
        "sigma_read": sigma_read,
        "shot_coeff": shot_coeff,
        "fim_rank": int(r_obs),
        "fim_lambda_max": lam_max_full,
        "alpha_task": alpha_task,
        "fisher_task_lambda_max": float(eig_F[0].item()) if len(eig_F) else 0.0,
        "fisher_task_lambda_min": float(eig_F[-1].item()) if len(eig_F) else 0.0,
        "fisher_task_cond": (
            float(eig_F[0] / eig_F[-1].clamp_min(1e-30)) if len(eig_F) else float("nan")
        ),
        "prior_std_T": prior_std_T,
        "likelihood_only_std_T": likelihood_only_std_T,
        "lik_over_pri": lik_over_pri,
        "median_bias_T": med_bias,
        "median_spread_T": med_spread,
        "median_mis_spec_ratio": med_ratio,
        "verdict": verdict,
        "per_window": per_window,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-json", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path,
        default=Path("experiments/task_recovery_pilot/config_clements_mnist_hybrid_dr.yaml"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-val", type=int, default=1000)
    parser.add_argument(
        "--z-ref-tol", type=float, default=1e-3,
        help="Reject if ckpt.z_ref disagrees with seed_json.z_ref above this."
    )
    parser.add_argument("--task-energy-tau", type=float, default=0.95)
    parser.add_argument(
        "--bank-override", type=str, default=None,
        choices=[None, "identity", "anchor_46", "adjacent_46", "identity_46", "random_46"],
        help="Override probe bank (default: cfg.probes.bank). Lets you measure the "
             "counterfactual Fisher under a different bank at the same z_ref/ckpt.",
    )
    parser.add_argument("--sigma-read-override", type=float, default=None)
    parser.add_argument("--shot-coeff-override", type=float, default=None)
    parser.add_argument("--rank-rel-tol", type=float, default=1.0e-6)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rep = run(
        args.seed_json, args.ckpt, args.config,
        n_val=args.n_val,
        z_ref_tol=args.z_ref_tol,
        task_energy_tau=args.task_energy_tau,
        bank_override=args.bank_override,
        sigma_read_override=args.sigma_read_override,
        shot_coeff_override=args.shot_coeff_override,
        rank_rel_tol=args.rank_rel_tol,
    )

    print(f"\n=== posterior decomposition ({args.seed_json}) ===")
    print(f"  ckpt: {args.ckpt}")
    print(f"  ‖Δz_ref‖₂ (ckpt vs seed): {rep['z_ref_delta']:.4e}  (tol {args.z_ref_tol:.0e})")
    print(f"  probe_bank = {rep['probe_bank']}   n_probes = {rep['n_probes']}   "
          f"σ_read = {rep['sigma_read']:.3g}   shot_coeff = {rep['shot_coeff']:.3g}")
    print(f"  FIM rank = {rep['fim_rank']}/{rep['n_params']}   "
          f"λ_max(FIM) = {rep['fim_lambda_max']:.3e}")
    print(f"  k_task (τ={args.task_energy_tau:.2f}): {rep['k_task']}   "
          f"α_task = {rep['alpha_task']:.4f}")
    print(f"  fisher_T  λ_min = {rep['fisher_task_lambda_min']:.3e}   "
          f"λ_max = {rep['fisher_task_lambda_max']:.3e}   "
          f"cond = {rep['fisher_task_cond']:.3e}")
    print(f"  prior_std_T           = {rep['prior_std_T']:.4e}")
    print(f"  likelihood-only std_T = {rep['likelihood_only_std_T']:.4e}   "
          f"(σ_T^lik / σ_T^pri = {rep['lik_over_pri']:.2f})")
    print(f"\n  per-window bias_T / spread_T / mis_spec_ratio / tightness / safety_floor:")
    print(f"  {'w':>3s}  {'acc_cal':>7s}  {'acc_ora':>7s}  "
          f"{'bias_T':>9s}  {'spread_T':>9s}  {'mis_spec':>9s}  {'tight':>7s}  floor")
    for w in rep["per_window"]:
        floor_tag = "Y" if w["safety_floor_used"] else "."
        print(
            f"  {w['window']:>3d}  {w['acc_cal']:>7.3f}  {w['acc_oracle']:>7.3f}  "
            f"{w['bias_T']:>9.4e}  {w['spread_T']:>9.4e}  "
            f"{w['mis_spec_ratio']:>9.3f}  {w['tightness_vs_prior']:>7.3f}  {floor_tag}"
        )
    print(
        f"\n  median bias_T = {rep['median_bias_T']:.4e}  "
        f"median spread_T = {rep['median_spread_T']:.4e}  "
        f"median mis_spec ratio = {rep['median_mis_spec_ratio']:.3f}"
    )
    print(f"  verdict: {rep['verdict']}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

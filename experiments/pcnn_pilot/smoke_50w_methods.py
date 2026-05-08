"""50-window PCNN calibration — three methods under one entrypoint.

Extends `smoke_10w_cal_v2.py` (composite + basis-aware adapt) with a
`--method` flag that switches between four runs:

  baseline         — v2 behaviour (composite + adapt), eye-basis F probes.
  kalman-pool      — per-window prior carries previous posterior variance:
                       prior_mean_w  = prev_post_mean
                       prior_var_w   = prev_post_var + σ_step²
                     (floored at σ_step²). Closes VI mass across windows.
  adaptive-probes  — replace the eye-basis F observation with a bank of
                     kernel-patch probes (P = `--probe-count`, selected
                     greedily from `--probe-candidates` MNIST crops at
                     z_ref for maximal response diversity). Observation
                     shape becomes (P, Cout) rather than n_params scalars.
  sign-breaking    — shift the probe-channel wavelength grid by
                     `--lambda-offset-nm` nm. Breaks the residual
                     cos-symmetry of F(θ₀+z)=F(θ₀-z) near θ₀ = nπ so the
                     posterior can distinguish +δ from -δ drifts.

All methods keep composite labels + basis-aware shrinkage ON (v2 defaults).

Usage:
    PYTHONPATH=. python -m experiments.pcnn_pilot.smoke_50w_methods \
        --checkpoint outputs/pcnn_pilot_hybrid/classifier.pt \
        --output-dir outputs/pcnn_pilot_hybrid/smoke_50w_methods/<method> \
        --method adaptive-probes --n-windows 50 --n-seeds 1 \
        --vi-max-steps 2000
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
from src.calibrator.pcnn_probes import (
    build_candidate_patches,
    greedy_select_probes,
    pcnn_conv_probe_response,
)
from src.inference.vi import fit_vi
from src.likelihood.joint import NoiseModel, joint_log_likelihood
from src.priors.modes import PriorMode, PriorSpec
from src.priors.pcnn_fabrication import build_pcnn_fabrication_prior
from src.tasks.classification.pcnn_mnist import HybridPCNNClassifier
from src.tasks.mnist_classification import (
    MNISTSubset,
    basis_aware_shrinkage_correction,
    evaluate_accuracy,
    load_mnist_subset,
    shrinkage_correction,
)


METHODS = ("baseline", "kalman-pool", "adaptive-probes", "sign-breaking", "iekf-sign")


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

    Task-aware loss: if ``model(x)`` returns a 4-D tensor matching ``x``'s
    spatial shape, treat it as a reconstructor and use MSE against ``x``;
    otherwise treat as classifier and use cross-entropy against ``ys``.
    """
    n = min(int(n_samples), int(val_x.shape[0]))
    xs = val_x[:n]
    ys = val_y[:n]
    n_params = int(z_lin.numel())
    device = z_lin.device
    # One-shot probe to decide task kind.
    with torch.no_grad():
        probe_out = model(xs[:1], params=z_lin.detach())
    is_recon = (probe_out.dim() == 4)
    G = torch.zeros(n_params, n_params, dtype=torch.float64, device=device)
    for j in range(n):
        z = z_lin.detach().clone().to(torch.float32).requires_grad_(True)
        out = model(xs[j : j + 1], params=z)
        if is_recon:
            tgt = xs[j : j + 1]
            if tgt.dim() != 4:
                tgt = tgt.view(1, 1, out.shape[-2], out.shape[-1])
            loss = F.mse_loss(out, tgt)
        else:
            loss = F.cross_entropy(out, ys[j : j + 1])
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
    P_T = eigvecs_desc[:, :k].contiguous().to(torch.float32).to(device)
    info = {
        "k_task": int(k),
        "eig_top": eigvals_desc[: min(k, 8)].to(torch.float32).tolist(),
        "total_energy": total,
    }
    return P_T, info


class _IEKFReport:
    """Lightweight report mimicking the VI ELBO report API."""
    __slots__ = ("converged", "steps_taken", "info")

    def __init__(self, converged: bool, steps_taken: int, info: dict):
        self.converged = converged
        self.steps_taken = steps_taken
        self.info = info


def _iekf_map_cost(
    topo: PCNNBankTopology,
    z: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_var: torch.Tensor,
    F_obs: torch.Tensor,
    sigma2: float,
) -> float:
    """Negative log joint (up to const): 0.5·(||F_obs-F(z)||²/σ² + ||z-μ||²/prior_var)."""
    with torch.no_grad():
        F_pred = pcnn_bank_weight_vector(topo, z)
        data_term = ((F_obs - F_pred).pow(2) / sigma2).sum().item()
        prior_term = ((z - prior_mean).pow(2) / prior_var).sum().item()
    return 0.5 * (data_term + prior_term)


def _iekf_single_run(
    *,
    z_init: torch.Tensor,
    probe_bank_topo: PCNNBankTopology,
    prior_mean: torch.Tensor,
    prior_var: torch.Tensor,
    F_obs: torch.Tensor,
    sigma2: float,
    n_iekf_iter: int,
    tol: float,
    step_limit_rad: float,
    cost_accept: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int, bool, int]:
    """Single-start IEKF inner loop. Returns (z, post_var, J_diag, cost, steps, converged, rej)."""
    z_lin = z_init.detach().clone()
    converged = False
    J_diag = None
    post_var = None
    best_z = z_lin.detach().clone()
    best_cost = _iekf_map_cost(probe_bank_topo, best_z, prior_mean, prior_var, F_obs, sigma2)
    reject_count = 0
    steps_taken = 0
    for it in range(n_iekf_iter):
        steps_taken = it + 1
        z_req = z_lin.detach().clone().requires_grad_(True)
        Fv = pcnn_bank_weight_vector(probe_bank_topo, z_req)
        (J_diag,) = torch.autograd.grad(Fv.sum(), z_req)
        F_pred = Fv.detach()
        J_diag = J_diag.detach()

        innov = F_obs - F_pred - J_diag * (prior_mean - z_lin)
        post_prec = (1.0 / prior_var) + J_diag.pow(2) / sigma2
        post_var = 1.0 / post_prec
        z_candidate = prior_mean + post_var * J_diag * innov / sigma2

        if step_limit_rad > 0.0:
            step_vec = z_candidate - z_lin
            max_abs = step_vec.abs().max().item()
            if max_abs > step_limit_rad:
                z_candidate = z_lin + (step_limit_rad / max_abs) * step_vec

        if cost_accept:
            cost_c = _iekf_map_cost(
                probe_bank_topo, z_candidate, prior_mean, prior_var, F_obs, sigma2
            )
            if cost_c > best_cost:
                z_candidate = z_lin + 0.5 * (z_candidate - z_lin)
                cost_c = _iekf_map_cost(
                    probe_bank_topo, z_candidate, prior_mean, prior_var, F_obs, sigma2
                )
                if cost_c > best_cost:
                    reject_count += 1
                    if reject_count > 2:
                        break
                    continue
            best_cost = cost_c
            best_z = z_candidate.detach().clone()

        delta = (z_candidate - z_lin).abs().max().item()
        z_lin = z_candidate.detach().clone()
        if not cost_accept:
            best_z = z_candidate.detach().clone()
        if delta < tol:
            converged = True
            break

    final_cost = _iekf_map_cost(probe_bank_topo, best_z, prior_mean, prior_var, F_obs, sigma2)
    return best_z, post_var, J_diag, final_cost, steps_taken, converged, reject_count


def _per_ring_map_cost(
    probe_bank_topo: PCNNBankTopology,
    z: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_var: torch.Tensor,
    F_obs: torch.Tensor,
    sigma2: float,
) -> torch.Tensor:
    """Per-ring negative log joint (vector of length n_params).

    The PCNN bank is per-ring diagonal, so the joint MAP objective decomposes:
      cost_i = 0.5·[(F_obs_i − h_i(z_i))² / σ² + (z_i − μ_i)² / prior_var_i]
    """
    with torch.no_grad():
        F_pred = pcnn_bank_weight_vector(probe_bank_topo, z)
        data_term = (F_obs - F_pred).pow(2) / sigma2
        prior_term = (z - prior_mean).pow(2) / prior_var
    return 0.5 * (data_term + prior_term)


def run_iekf_step(
    *,
    probe_bank_topo: PCNNBankTopology,
    z_true: torch.Tensor,
    z_ref: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_var: torch.Tensor,
    obs_sigma: float,
    obs_gen: torch.Generator,
    device: torch.device,
    n_iekf_iter: int = 3,
    tol: float = 1e-6,
    step_limit_rad: float = 0.0,
    inflation: float = 1.0,
    cost_accept: bool = False,
    mode_search_k: int = 1,
    mode_rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, _IEKFReport, torch.Tensor]:
    """Closed-form diagonal IEKF for sign-breaking intensity observation.

    **Per-ring mode-search** (``mode_search_k ≥ 2``): PCNN's observation
    Jacobian is diagonal (one ring → one F scalar), so the MAP objective
    decomposes per-ring. Each ring has its own cos-symmetric pair of local
    modes (z_true_i and its reflection across z_ref_i). A global reflection
    start flips all rings at once and is nearly always rejected in aggregate
    even when some rings are individually in the wrong mode. Instead we run
    IEKF from each of K starts and, at the end, pick the winner **per ring**
    by comparing per-ring MAP costs.

    Start set (all share the same F_obs):
      * k=0: ``prior_mean`` (standard).
      * k=1: ``2·z_ref − prior_mean`` (anchor reflection — per-ring alt mode).
      * k≥2: ``prior_mean + √prior_var · η``, η ~ N(0, I) via ``mode_rng``.

    Other stabilization knobs (step_limit_rad / inflation / cost_accept)
    apply inside each start run.
    """
    with torch.no_grad():
        F_true = pcnn_bank_weight_vector(probe_bank_topo, z_true)
        F_obs = F_true + obs_sigma * torch.randn(
            F_true.shape, generator=obs_gen, dtype=F_true.dtype, device=device,
        )
    sigma2 = obs_sigma ** 2

    starts = [prior_mean.detach().clone()]
    if mode_search_k >= 2:
        starts.append((2.0 * z_ref - prior_mean).detach().clone())
    for _k in range(2, mode_search_k):
        eps = torch.randn(
            prior_mean.shape, generator=mode_rng, dtype=prior_mean.dtype, device=device,
        )
        starts.append((prior_mean + prior_var.sqrt() * eps).detach().clone())

    # Run each start; collect per-ring z, post_var, and per-ring MAP cost.
    results = []  # list of (z_k, post_var_k, J_diag_k, ring_cost_k, steps_k, converged_k, rej_k)
    for z_init in starts:
        r = _iekf_single_run(
            z_init=z_init,
            probe_bank_topo=probe_bank_topo,
            prior_mean=prior_mean,
            prior_var=prior_var,
            F_obs=F_obs,
            sigma2=sigma2,
            n_iekf_iter=n_iekf_iter,
            tol=tol,
            step_limit_rad=step_limit_rad,
            cost_accept=cost_accept,
        )
        z_k, pv_k, jd_k, _scalar_cost_k, steps_k, conv_k, rej_k = r
        ring_cost_k = _per_ring_map_cost(
            probe_bank_topo, z_k, prior_mean, prior_var, F_obs, sigma2
        )
        results.append((z_k, pv_k, jd_k, ring_cost_k, steps_k, conv_k, rej_k))

    # Stack per-ring costs across starts and argmin per ring.
    ring_costs = torch.stack([r[3] for r in results], dim=0)  # (K, n_params)
    winner_idx_per_ring = ring_costs.argmin(dim=0)              # (n_params,)

    z_stack = torch.stack([r[0] for r in results], dim=0)     # (K, n_params)
    pv_stack = torch.stack([r[1] for r in results], dim=0)    # (K, n_params)
    jd_stack = torch.stack([r[2] for r in results], dim=0)    # (K, n_params)
    idx_expanded = winner_idx_per_ring.unsqueeze(0)
    best_z = torch.gather(z_stack, 0, idx_expanded).squeeze(0)
    best_pv = torch.gather(pv_stack, 0, idx_expanded).squeeze(0)
    best_jd = torch.gather(jd_stack, 0, idx_expanded).squeeze(0)

    # Aggregate report fields from start 0 (reference) + winner distribution.
    _, _, _, _, best_steps, best_conv, best_rej = results[0]
    final_post_var = (best_pv * inflation).clamp_min(1e-12)
    # Count winners per start (for diagnosis).
    winner_hist = [
        int((winner_idx_per_ring == k).sum().item()) for k in range(len(starts))
    ]
    # Aggregate (scalar) global cost for logging only.
    global_cost = float(ring_costs.gather(0, winner_idx_per_ring.unsqueeze(0)).sum().item())
    per_start_global_costs = [float(c.sum().item()) for c in ring_costs]
    info = {
        "J_diag_abs_mean": float(best_jd.abs().mean().item()),
        "J_diag_abs_median": float(best_jd.abs().median().item()),
        "post_var_mean": float(final_post_var.mean().item()),
        "post_std_mean": float(final_post_var.sqrt().mean().item()),
        "reject_count": int(best_rej),
        "inflation": float(inflation),
        "step_limit_rad": float(step_limit_rad),
        "cost_accept": bool(cost_accept),
        "mode_search_k": int(mode_search_k),
        "mode_winner_hist": winner_hist,
        "mode_per_start_global_cost": per_start_global_costs,
        "mode_winner_global_cost": global_cost,
    }
    rep = _IEKFReport(converged=best_conv, steps_taken=best_steps, info=info)
    return best_z.detach(), final_post_var.sqrt().detach(), rep, F_obs


def run_vi(
    *,
    method: str,
    bank_topo: PCNNBankTopology,
    probe_bank_topo: PCNNBankTopology | None,
    conv_topology,
    probes: torch.Tensor | None,
    model: HybridPCNNClassifier,
    z_ref: torch.Tensor,
    z_true: torch.Tensor,
    val_x: torch.Tensor | None,
    val_y: torch.Tensor | None,
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
    obs_sigma: float,
    obs_gen: torch.Generator,
    vi_gen: torch.Generator,
    vi_lr: float,
    vi_nmc: int,
    vi_max_steps: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor]:
    """Dispatch VI based on method. Returns (q_mean, q_std, report, F_obs)."""
    n_params = int(z_ref.numel())

    # Pick the topology used for the intensity observation.
    if method == "sign-breaking":
        assert probe_bank_topo is not None, "sign-breaking needs probe_bank_topo"
        intensity_topo = probe_bank_topo
    else:
        intensity_topo = bank_topo

    use_probe_bank = (method == "adaptive-probes")
    if use_probe_bank:
        assert probes is not None, "adaptive-probes needs probes"

    # Ground-truth observation at z_true.
    with torch.no_grad():
        if use_probe_bank:
            y_true = pcnn_conv_probe_response(conv_topology, z_true, probes)  # (P, Cout)
            F_obs = y_true + obs_sigma * torch.randn(
                y_true.shape, generator=obs_gen, dtype=y_true.dtype, device=device,
            )
        else:
            F_true = pcnn_bank_weight_vector(intensity_topo, z_true)  # (n_params,)
            F_obs = F_true + obs_sigma * torch.randn(
                n_params, generator=obs_gen, dtype=F_true.dtype, device=device,
            )

    use_labels = val_x is not None and val_y is not None
    obs = JointObservation(
        intensity_mean=F_obs,
        intensity_var=torch.full_like(F_obs, obs_sigma ** 2),
        labels=(val_y if use_labels else None),
    )
    noise = NoiseModel(intensity_sigma=torch.tensor(obs_sigma))
    prior = PriorSpec(
        mode=PriorMode.WEAK_GAUSSIAN,
        mean=prior_mean.clone(),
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
            if use_probe_bank:
                pred_intensity = pcnn_conv_probe_response(conv_topology, z, probes)
            else:
                pred_intensity = pcnn_bank_weight_vector(intensity_topo, z)
            pred_logits = model(val_x, params=z) if use_labels else None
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
    parser.add_argument("--dataset-kind", type=str, default=None,
                        help="mnist | fashion_mnist (default: read from checkpoint, fall back to 'mnist')")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--device", default="auto",
                        help="auto|cpu|cuda — auto picks cuda if available")
    parser.add_argument("--n-windows", type=int, default=50)
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--test-n", type=int, default=2000)
    parser.add_argument("--val-n", type=int, default=512)
    parser.add_argument("--step-std-rad", type=float, default=0.03)
    parser.add_argument("--obs-sigma", type=float, default=0.01)
    parser.add_argument("--drift-seed-base", type=int, default=4242)
    parser.add_argument("--obs-seed-base", type=int, default=9999)
    parser.add_argument("--vi-seed-base", type=int, default=7777)
    parser.add_argument("--probe-seed-base", type=int, default=1234)
    parser.add_argument("--vi-lr", type=float, default=5e-3)
    parser.add_argument("--vi-nmc", type=int, default=4)
    parser.add_argument("--vi-max-steps", type=int, default=2000)
    parser.add_argument("--composite-batch", type=int, default=256)
    parser.add_argument("--task-basis-batch", type=int, default=128)
    parser.add_argument("--task-basis-tau", type=float, default=0.95)
    parser.add_argument("--enable-composite", action="store_true", default=True)
    parser.add_argument("--enable-adapt", action="store_true", default=True)
    parser.add_argument("--no-composite", dest="enable_composite",
                        action="store_false")
    parser.add_argument("--no-adapt", dest="enable_adapt",
                        action="store_false")
    # Method B
    parser.add_argument("--probe-count", type=int, default=500)
    parser.add_argument("--probe-candidates", type=int, default=2000)
    parser.add_argument("--probe-random-frac", type=float, default=0.25)
    # Method C
    parser.add_argument("--lambda-offset-nm", type=float, default=0.5)
    # Method A
    parser.add_argument("--kalman-floor-mult", type=float, default=1.0,
                        help="Prior variance floor = floor_mult · step_std²")
    # IEKF-sign
    parser.add_argument("--prior-mode", choices=("fab", "weak", "no_prior"),
                        default="fab",
                        help="Within-window prior std on detune z (PREREG PriorMode axis — "
                             "matches src/priors/modes.py and Clements/MRR convention): "
                             "'fab' = FABRICATION_SCALE (σ_θ from FDTD MC pushforward); "
                             "'weak' = WEAK_GAUSSIAN (RMS-matched isotropic, identical to "
                             "fab when fab is already isotropic — which is PCNN's case); "
                             "'no_prior' = NO_PRIOR (4×RMS, floor 0.25 rad). "
                             "Transition across windows = POSTERIOR_RELAY for non-IEKF methods "
                             "and Brownian-PHYSICS_RELAY (σ²_post + σ²_step) for "
                             "kalman-pool/iekf-sign.")
    parser.add_argument("--prior-samples-npz", type=Path,
                        default=Path("fabricated_prior/n_eff/mrr_prior_samples.npz"),
                        help="FDTD MC samples file consumed by build_pcnn_fabrication_prior "
                             "(ignored when --prior-mode=drift).")
    parser.add_argument("--iekf-iter", type=int, default=3,
                        help="Max IEKF relinearization iterations per window")
    parser.add_argument("--iekf-step-limit", type=float, default=0.0,
                        help="Per-iter trust-region cap on max|Δz| from z_lin "
                             "(rad; 0 = off). Bounds Newton steps under cos "
                             "nonlinearity to keep the relinearisation in a "
                             "locally linear regime.")
    parser.add_argument("--iekf-inflation", type=float, default=1.0,
                        help="Multiplicative posterior-variance inflation on "
                             "accepted iterate (≥1.0). Counters filter "
                             "over-confidence under un-modelled bias.")
    parser.add_argument("--iekf-cost-accept", action="store_true", default=False,
                        help="Only accept an IEKF iterate when the MAP cost "
                             "decreases; otherwise halve the step and retry.")
    parser.add_argument("--posterior-relay-alpha", type=float, default=1.0,
                        help="Shrinkage on POSTERIOR_RELAY mean: prior_mean = α·prev_post_mean + (1-α)·z_ref. "
                             "α=1.0 = full relay (default, original behaviour). α=0.0 = always reset to z_ref. "
                             "Lower α limits cumulative bias carry-forward at cost of slower drift tracking.")
    parser.add_argument("--iekf-mode-search", type=int, default=1,
                        help="Mode-search IEKF: number of IEKF starts per "
                             "window. 1 = single-start (default). ≥2 adds "
                             "the anchor-reflection start 2·z_ref − prior_mean "
                             "to disambiguate cos-symmetry; >2 adds "
                             "√prior_var-scaled Gaussian perturbation starts.")
    parser.add_argument("--mode-seed-base", type=int, default=33331,
                        help="RNG seed base for mode-search perturbation "
                             "starts (only used when --iekf-mode-search ≥ 3).")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"method={args.method} device={device} "
          f"composite={args.enable_composite} adapt={args.enable_adapt}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    arch = ckpt["architecture"]
    if arch not in ("HybridPCNNClassifier", "HybridPCNNReconstructor"):
        raise ValueError(
            f"expected HybridPCNNClassifier|HybridPCNNReconstructor, got {arch}"
        )
    K = int(ckpt["kernel_size"])
    Cout = int(ckpt["out_channels"])
    n_classes = int(ckpt["n_classes"])
    acc_ckpt = float(ckpt["accuracy_ideal"])

    topology = build_pcnn_conv_topology(
        in_channels=1, out_channels=Cout, kernel_size=K, padding=K // 2,
        device=device,
    )
    if arch == "HybridPCNNReconstructor":
        # Lazy import — keeps reconstruction dependency optional.
        from src.tasks.mnist_reconstruction import HybridPCNNReconstructor
        image_size = int(ckpt.get("image_size", 28))
        model = HybridPCNNReconstructor(
            topology, image_size=image_size, n_classes=n_classes
        ).to(device)
    else:
        model = HybridPCNNClassifier(topology, n_classes=n_classes).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    z_ref = model.ideal_params.detach().clone().to(device)
    n_params = z_ref.numel()
    N_per_bank = topology.n_weights_per_kernel
    print(
        f"loaded {args.checkpoint}: K={K} Cout={Cout} "
        f"n_params={n_params} acc_ideal={acc_ckpt:.3f}"
    )

    bank_topo = PCNNBankTopology(
        n_weights=n_params,
        physics=topology.physics,
        lambda_grid_m=topology.lambda_grid_m.repeat(Cout).to(device),
    )

    # Fabrication prior on z_i: FDTD MC pushforward σ_θ_fab (scalar, broadcast
    # across all n_params rings since chip-level geometry is globally shared).
    # σ_fab_used is the within-window std applied at w=0 and (for non-IEKF
    # methods) at w≥1. Matches Clements/MRR FABRICATION_SCALE convention.
    _, fab_std = build_pcnn_fabrication_prior(
        n_params, args.prior_samples_npz, device=device,
    )
    sigma_fab = float(fab_std[0].item())
    if args.prior_mode == "no_prior":
        sigma_fab_used = max(4.0 * sigma_fab, 0.25)
    else:
        # fab | weak — identical numerically when fab is isotropic (PCNN's case)
        sigma_fab_used = sigma_fab
    print(
        f"prior_mode={args.prior_mode}: σ_θ_fab={sigma_fab:.4f} rad → "
        f"σ_prior_used={sigma_fab_used:.4f} rad  (src={args.prior_samples_npz.name})"
    )

    # Method C (sign-breaking) and iekf-sign both use λ+Δλ observation.
    probe_bank_topo = None
    if args.method in ("sign-breaking", "iekf-sign"):
        shift = args.lambda_offset_nm * 1e-9
        probe_bank_topo = PCNNBankTopology(
            n_weights=bank_topo.n_weights,
            physics=bank_topo.physics,
            lambda_grid_m=(bank_topo.lambda_grid_m + shift).contiguous(),
        )
        print(f"{args.method}: Δλ = {args.lambda_offset_nm:.3f} nm")

    pretrain_seed = int(ckpt["pretrain_seed"])
    dataset_kind = (
        args.dataset_kind
        if args.dataset_kind is not None
        else str(ckpt.get("dataset_kind", "mnist"))
    )
    print(f"dataset_kind = {dataset_kind}")
    test_data = load_mnist_subset(
        args.dataset_root, train=False,
        n_samples=args.test_n, seed=pretrain_seed,
        dataset_kind=dataset_kind,
    )
    val_data = load_mnist_subset(
        args.dataset_root, train=True,
        n_samples=args.val_n, seed=pretrain_seed + 1,
        dataset_kind=dataset_kind,
    )
    test_data = MNISTSubset(x=test_data.x.to(device), y=test_data.y.to(device))
    val_x = val_data.x.to(device)
    val_y = val_data.y.to(device)

    acc_oracle = evaluate_accuracy(model, test_data, z_ref)
    print(f"oracle acc = {acc_oracle:.4f}  (ckpt {acc_ckpt:.4f})  val_n={args.val_n}")

    # Method B: build the probe bank once at z_ref (not per-window).
    probes = None
    probe_info: dict[str, Any] = {}
    if args.method == "adaptive-probes":
        probe_rng = torch.Generator().manual_seed(args.probe_seed_base)
        candidates = build_candidate_patches(
            val_x.cpu(),
            kernel_size=K,
            n_candidates=args.probe_candidates,
            rng=probe_rng,
            include_random_frac=args.probe_random_frac,
        ).to(device)
        probes, probe_info = greedy_select_probes(
            candidates, topology, z_ref,
            n_select=args.probe_count,
        )
        print(
            f"adaptive-probes: selected {probe_info['n_selected']}/{args.probe_candidates} "
            f"candidates, response_rank_proxy={probe_info['response_rank_proxy']}, "
            f"shape={tuple(probes.shape)}"
        )

    results = {
        "method": args.method,
        "checkpoint": str(args.checkpoint),
        "dataset_kind": dataset_kind,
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
        "device": str(device),
        "probe_count": int(args.probe_count) if args.method == "adaptive-probes" else None,
        "probe_candidates": int(args.probe_candidates) if args.method == "adaptive-probes" else None,
        "probe_info": probe_info,
        "lambda_offset_nm": args.lambda_offset_nm if args.method in ("sign-breaking", "iekf-sign") else None,
        "kalman_floor_mult": args.kalman_floor_mult if args.method in ("kalman-pool", "iekf-sign") else None,
        "iekf_iter": args.iekf_iter if args.method == "iekf-sign" else None,
        "iekf_step_limit_rad": args.iekf_step_limit if args.method == "iekf-sign" else None,
        "iekf_inflation": args.iekf_inflation if args.method == "iekf-sign" else None,
        "iekf_cost_accept": args.iekf_cost_accept if args.method == "iekf-sign" else None,
        "iekf_mode_search": args.iekf_mode_search if args.method == "iekf-sign" else None,
        "posterior_relay_alpha": float(args.posterior_relay_alpha),
        "prior_mode": args.prior_mode,
        "prior_samples_npz": str(args.prior_samples_npz),
        "sigma_fab_rad": sigma_fab,
        "sigma_prior_used_rad": sigma_fab_used,
        "transition_note": "POSTERIOR_RELAY (non-IEKF) | Brownian-PHYSICS_RELAY (kalman/iekf-sign)",
        "seeds": [],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    comp_n = min(int(args.composite_batch), int(val_x.shape[0]))
    tb_n = min(int(args.task_basis_batch), int(val_x.shape[0]))

    for sid in range(args.n_seeds):
        drift_rng = torch.Generator().manual_seed(args.drift_seed_base + sid)
        obs_rng = torch.Generator(device=device).manual_seed(args.obs_seed_base + sid)
        vi_gen = torch.Generator(device=device).manual_seed(args.vi_seed_base + sid)
        mode_rng = torch.Generator(device=device).manual_seed(args.mode_seed_base + sid)

        traj = sample_brownian_drift(
            args.step_std_rad, n_params, args.n_windows, drift_rng
        ).to(device)

        # Method A state carriers (used when method == "kalman-pool").
        prev_post_mean = None
        prev_post_var = None

        per_window = []
        for w in range(args.n_windows):
            z_true = z_ref + traj[w]

            # PREREG-aligned prior: within-window std = σ_fab (FABRICATION_SCALE /
            # WEAK_GAUSSIAN / NO_PRIOR via args.prior_mode); across-window
            # transition:
            #   * w=0 (no history): prior = (z_ref, σ_fab)  — FROZEN collapse.
            #   * w≥1 non-IEKF    : prior = (prev_post_mean, σ_fab)
            #                       — POSTERIOR_RELAY, matches Clements/MRR.
            #   * w≥1 IEKF/kalman : prior = (prev_post_mean,
            #                                √(prev_post_var + σ_step²))
            #                       — Brownian PHYSICS_RELAY analogue
            #                       (random-walk drift, floored at σ_step²).
            is_kalman = args.method in ("kalman-pool", "iekf-sign")
            alpha = float(args.posterior_relay_alpha)
            if prev_post_mean is None:
                prior_mean = z_ref.clone()
                prior_std = torch.full((n_params,), sigma_fab_used, device=device)
            elif is_kalman:
                floor_var = args.kalman_floor_mult * (args.step_std_rad ** 2)
                prior_var = (prev_post_var + args.step_std_rad ** 2).clamp_min(floor_var)
                prior_mean = (alpha * prev_post_mean + (1.0 - alpha) * z_ref).clone()
                prior_std = prior_var.sqrt()
            else:
                prior_mean = (alpha * prev_post_mean + (1.0 - alpha) * z_ref).clone()
                prior_std = torch.full((n_params,), sigma_fab_used, device=device)

            if args.method == "iekf-sign":
                z_hat, post_std, vi_report, F_obs = run_iekf_step(
                    probe_bank_topo=probe_bank_topo,
                    z_true=z_true,
                    z_ref=z_ref,
                    prior_mean=prior_mean,
                    prior_var=prior_std.pow(2),
                    obs_sigma=args.obs_sigma,
                    obs_gen=obs_rng,
                    device=device,
                    n_iekf_iter=args.iekf_iter,
                    step_limit_rad=args.iekf_step_limit,
                    inflation=args.iekf_inflation,
                    cost_accept=args.iekf_cost_accept,
                    mode_search_k=args.iekf_mode_search,
                    mode_rng=mode_rng,
                )
            else:
                vi_val_x = val_x[:comp_n] if args.enable_composite else None
                vi_val_y = val_y[:comp_n] if args.enable_composite else None
                z_hat, post_std, vi_report, F_obs = run_vi(
                    method=args.method,
                    bank_topo=bank_topo,
                    probe_bank_topo=probe_bank_topo,
                    conv_topology=topology,
                    probes=probes,
                    model=model,
                    z_ref=z_ref, z_true=z_true,
                    val_x=vi_val_x, val_y=vi_val_y,
                    prior_mean=prior_mean, prior_std=prior_std,
                    obs_sigma=args.obs_sigma,
                    obs_gen=obs_rng, vi_gen=vi_gen,
                    vi_lr=args.vi_lr, vi_nmc=args.vi_nmc,
                    vi_max_steps=args.vi_max_steps,
                    device=device,
                )
            z_hat = z_hat.detach()
            post_std = post_std.detach()

            # Carry state forward. prev_post_mean is used by every method
            # (POSTERIOR_RELAY mean transition); prev_post_var only matters
            # for kalman-pool / iekf-sign (Brownian PHYSICS_RELAY std).
            prev_post_mean = z_hat.clone()
            if is_kalman:
                prev_post_var = post_std.pow(2).clone()

            # Shrinkage (adapt if enabled). For kalman-pool, prior is the
            # previous-posterior-based prior_std (Kalman-compatible gain).
            if args.enable_adapt:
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
                shrink_w_mean = None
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
                "drift_l2": float(traj[w].norm().item()),
                "posterior_mean_shift_l2": float((z_hat - z_ref).norm().item()),
                "residual_true_minus_hat_l2": float((z_true - z_hat).norm().item()),
                "post_std_mean": float(post_std.mean().item()),
                "prior_std_mean": float(prior_std.mean().item()),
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
                "mode_winner_hist": (
                    list(getattr(vi_report, "info", {}).get("mode_winner_hist", []))
                    if args.method == "iekf-sign" else None
                ),
                "mode_per_start_global_cost": (
                    list(getattr(vi_report, "info", {}).get("mode_per_start_global_cost", []))
                    if args.method == "iekf-sign" else None
                ),
            }
            per_window.append(rec)
            adapt_str = (
                f"k={k_task} frac_T={frac_in_T:.2f}" if args.enable_adapt
                else f"w̄={shrink_w_mean:.2f}"
            )
            print(
                f"  [{args.method}] seed={sid} w={w:2d} "
                f"uncal={acc_u:.4f} cal={acc_c:.4f} "
                f"Δc-u={acc_c - acc_u:+.4f}  {adapt_str}  vi={rec['vi_steps']}",
                flush=True,
            )

            # Incremental snapshot so requeue can resume safely.
            snap = {**results, "seeds": results["seeds"] + [
                {"seed": int(args.drift_seed_base + sid), "windows": per_window}
            ]}
            snap_path = args.output_dir / f"smoke_50w_{args.method}.partial.json"
            with open(snap_path, "w") as f:
                json.dump(snap, f, indent=2)

        results["seeds"].append(
            {"seed": int(args.drift_seed_base + sid), "windows": per_window}
        )

    # Summary across seeds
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
                "cal_mean": float(c_mean),
                "delta_cal_vs_uncal_mean": float(c_mean - u_mean),
                "recovered_frac_of_uncal_oracle_gap": float(rec_frac),
            }
        )
    results["summary"] = summary

    out_json = args.output_dir / f"smoke_50w_{args.method}.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_json}")

    print(f"\n[{args.method}] window  uncal    cal      Δ(c-u)   rec%")
    for r in summary:
        print(
            f"  w{r['window']:2d}   {r['uncal_mean']:.4f}  {r['cal_mean']:.4f}  "
            f"{r['delta_cal_vs_uncal_mean']:+.4f}  "
            f"{r['recovered_frac_of_uncal_oracle_gap']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()

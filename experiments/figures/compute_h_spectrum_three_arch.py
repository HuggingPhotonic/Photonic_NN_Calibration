"""Tier-1: prior-preconditioned Fisher (H) spectrum across three photonic
architectures.

Motivation
----------
raw Jacobian rank @ 90%-energy is a popular diagnostic (we report 43/240 for
Clements, 106/1024 for MRR, 62/960 for PIN motion) but it is *scale-free*:
it does not know how strong the prior or the measurement noise is. A
reviewer will ask "how many directions does the POSTERIOR actually contract
below the prior?" — which is the prior-preconditioned Fisher's question.

Define:
    H := Γ₀^{1/2} Jᵀ R^{-1} J Γ₀^{1/2}        (dimensionless)
    λ_i := eigenvalues of H
    d_eff := tr(H(I+H)^{-1}) = Σ λ_i / (1+λ_i)     [effective # contracted dims]
    r_{λ>1} := |{i : λ_i > 1}|                     [# strongly-contracted dims]
    EIG := ½ Σ log(1 + λ_i)                        [nats of information gain]

Under scalar-block prior/noise:  λ_i ≈ (σ_prior / σ_obs)² σ_i²(J)  per block.

Inputs
------
Clements:  Jacobian recomputed on-the-fly (identity probes, realistic z).
           (no pre-stored svals in repo)
MRR    :  outputs/mrr_pilot_signed_hybrid/jacobian_spectrum.pt
PIN    :  logs/pin_motion_pilot/stage1a_jacobian_action1_svals.npz

Outputs
-------
logs/jacobian_h_spectrum/h_spectrum_three_arch.json   — summary metrics
logs/jacobian_h_spectrum/clements_svals.npz           — Clements raw svals for reuse

Runtime: ~2 min (Clements Jacobian is the slow step).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/Users/fans/code/.claude/worktrees/clean-methodology")
sys.path.insert(0, str(ROOT))


def h_metrics_from_lambda(lam: np.ndarray) -> dict:
    """All metrics are derived from the eigenvalues λ of H."""
    lam = np.asarray(lam, dtype=np.float64)
    return {
        "d_eff": float((lam / (1.0 + lam)).sum()),
        "r_lambda_gt_1": int((lam > 1.0).sum()),
        "r_lambda_gt_10": int((lam > 10.0).sum()),
        "r_lambda_gt_100": int((lam > 100.0).sum()),
        "EIG_nats": float(0.5 * np.log1p(lam).sum()),
        "lam_max": float(lam.max()),
        "lam_p90": float(np.quantile(lam, 0.90)),
        "lam_median": float(np.median(lam)),
        "lam_p10": float(np.quantile(lam, 0.10)),
        "lam_min": float(lam.min()),
        "n_dim": int(lam.size),
    }


# ---------------------------------------------------------------------------
# 1) PIN motion — load pre-computed svals, apply scalar prior (uniform σ=0.05)
# ---------------------------------------------------------------------------
def pin_metrics() -> dict:
    svals = np.load(ROOT / "logs/pin_motion_pilot/stage1a_jacobian_action1_svals.npz")
    s_full = svals["s_full"]  # (960,)
    # Uniform fab std 0.05 across both blocks (θ_MZI and NL), σ_obs 0.01.
    # With scalar uniform prior and scalar isotropic noise the H eigvals are
    #   λ_i = (σ_prior / σ_obs)² σ_i²(J)
    sigma_prior, sigma_obs = 0.05, 0.01
    lam = (sigma_prior / sigma_obs) ** 2 * s_full ** 2
    m = h_metrics_from_lambda(lam)
    m.update({
        "architecture": "PIN_motion_action1",
        "n_params": 11088, "n_meas": 960,
        "sigma_prior": sigma_prior, "sigma_obs": sigma_obs,
        "rank_90pct_raw": 62, "rank_99pct_raw": 238,
        "note": "Jacobian at z_ref (pre-drift); fab prior σ=0.05 uniform (both blocks)",
    })
    return m


# ---------------------------------------------------------------------------
# 2) MRR signed hybrid — load pre-computed svals + scalar prior σ=0.579
# ---------------------------------------------------------------------------
def mrr_metrics() -> dict:
    pt = torch.load(
        ROOT / "outputs/mrr_pilot_signed_hybrid/jacobian_spectrum.pt",
        weights_only=False, map_location="cpu",
    )
    s = pt["singular_values_sorted"].numpy()  # (1024,)
    sigma_obs = float(pt["obs_sigma"])
    # Pulled from outputs/mrr_pilot_signed_hybrid/run_provenance.json →
    # sigma_fab_broadcast = 0.5786... (broadcast across all 1024 params).
    sigma_prior = 0.5786536931991577
    lam = (sigma_prior / sigma_obs) ** 2 * s ** 2
    m = h_metrics_from_lambda(lam)
    m.update({
        "architecture": "MRR_signed_hybrid",
        "n_params": 1024, "n_meas": 1024,
        "sigma_prior": sigma_prior, "sigma_obs": sigma_obs,
        "rank_90pct_raw": 106, "rank_99pct_raw": 223,
        "note": "probe Jacobian at pretrained z_ref; fc1 only; scalar broadcast prior",
    })
    return m


# ---------------------------------------------------------------------------
# 3) Clements identity-probes — recompute J at realistic z then apply block
#    prior scaling (σ_θ=0.095 rad FDTD MC; σ_φ=1.814 rad=π/√3 non-informative).
# ---------------------------------------------------------------------------
def clements_metrics(save_svals: bool = True) -> dict:
    from src.calibrator.clements import build_clements_mesh, clements_unitary

    torch.manual_seed(1)
    n_modes = 16
    mesh = build_clements_mesh(n_modes)
    n_mzi = mesh.n_mzi
    assert n_mzi == n_modes * (n_modes - 1) // 2

    theta_ = torch.randn(n_mzi, dtype=torch.float64) * 0.2 + (torch.pi / 2.0)
    phi_ = torch.rand(n_mzi, dtype=torch.float64) * 2 * torch.pi
    z_real = torch.cat([theta_, phi_])

    def intensity_forward(z: torch.Tensor) -> torch.Tensor:
        U = clements_unitary(mesh, z)
        return (U.real.pow(2) + U.imag.pow(2)).flatten()

    t0 = time.time()
    zr = z_real.clone().requires_grad_(True)
    J = torch.autograd.functional.jacobian(intensity_forward, zr)  # (256, 240)
    t_jac = time.time() - t0

    # Per-block prior stds (θ from FDTD MC, φ non-informative uniform).
    sigma_theta = 0.095
    sigma_phi = math.pi / math.sqrt(3.0)  # ≈ 1.8138
    sigma_obs = 0.02  # intensity_sigma from anchor_46 config

    sigma_scale = torch.cat([
        torch.full((n_mzi,), sigma_theta, dtype=torch.float64),
        torch.full((n_mzi,), sigma_phi, dtype=torch.float64),
    ])
    # H = Γ₀^{1/2} Jᵀ R^{-1} J Γ₀^{1/2}; eigvals(H) = σ²(J̃) where
    # J̃ = R^{-1/2} J Γ₀^{1/2} = (1/σ_obs) * J * sigma_scale
    J_scaled = (J / sigma_obs) * sigma_scale.unsqueeze(0)
    t0 = time.time()
    sv_scaled = torch.linalg.svdvals(J_scaled).numpy()
    t_svd = time.time() - t0
    lam = sv_scaled ** 2

    if save_svals:
        out_dir = ROOT / "logs/jacobian_h_spectrum"
        out_dir.mkdir(parents=True, exist_ok=True)
        sv_raw = torch.linalg.svdvals(J).numpy()
        np.savez(
            out_dir / "clements_identity_z_realistic_svals.npz",
            s_full_raw=sv_raw,
            s_full_scaled=sv_scaled,
            sigma_theta=sigma_theta,
            sigma_phi=sigma_phi,
            sigma_obs=sigma_obs,
        )

    m = h_metrics_from_lambda(lam)
    # raw rank@90
    sv_raw = torch.linalg.svdvals(J).numpy()
    energy = (sv_raw ** 2).cumsum() / (sv_raw ** 2).sum()
    rank_90 = int((energy < 0.9).sum()) + 1
    rank_99 = int((energy < 0.99).sum()) + 1
    m.update({
        "architecture": "Clements_N16_identity_probes",
        "n_params": 240, "n_meas": n_modes * n_modes,
        "sigma_theta": sigma_theta, "sigma_phi": sigma_phi, "sigma_obs": sigma_obs,
        "rank_90pct_raw": rank_90, "rank_99pct_raw": rank_99,
        "t_jacobian_sec": t_jac, "t_svd_sec": t_svd,
        "note": "identity probes at realistic z (θ≈π/2, φ~U[0,2π]); per-block σ scaling",
    })
    return m


def main() -> None:
    print("[1/3] PIN motion ...")
    pin = pin_metrics()
    print(f"     d_eff={pin['d_eff']:.1f}/{pin['n_dim']}  r>1={pin['r_lambda_gt_1']}  EIG={pin['EIG_nats']:.2f} nats")

    print("[2/3] MRR signed hybrid ...")
    mrr = mrr_metrics()
    print(f"     d_eff={mrr['d_eff']:.1f}/{mrr['n_dim']}  r>1={mrr['r_lambda_gt_1']}  EIG={mrr['EIG_nats']:.2f} nats")

    print("[3/3] Clements N=16 (recomputing J) ...")
    clem = clements_metrics()
    print(f"     d_eff={clem['d_eff']:.1f}/{clem['n_dim']}  r>1={clem['r_lambda_gt_1']}  EIG={clem['EIG_nats']:.2f} nats")

    out_dir = ROOT / "logs/jacobian_h_spectrum"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "Clements_N16_identity_probes": clem,
        "MRR_signed_hybrid": mrr,
        "PIN_motion_action1": pin,
    }
    out = out_dir / "h_spectrum_three_arch.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote: {out}")

    print("\n===== summary =====")
    print(f"{'arch':<26}  {'n_dim':>6}  {'rank90_raw':>11}  {'d_eff':>9}  {'r>1':>5}  {'r>10':>5}  {'EIG (nats)':>11}")
    for label, m in summary.items():
        print(
            f"{label:<26}  {m['n_dim']:>6d}  {m['rank_90pct_raw']:>11d}  "
            f"{m['d_eff']:>9.2f}  {m['r_lambda_gt_1']:>5d}  {m['r_lambda_gt_10']:>5d}  "
            f"{m['EIG_nats']:>11.2f}"
        )


if __name__ == "__main__":
    main()

"""Validation gate for the MRR fabrication-prior pushforward.

Runs three checks against the current (smoothed-LUT) mrr_prior_samples.npz:

  1. Numerical match to paper Methods §prior-construction claims
     σ_Δλ ≈ 17 nm and σ_φrt ≈ 1.77 rad.
  2. Unimodality via BIC sweep K=1..4 on the folded Δλ distribution.
  3. §10.5 coverage admissibility gate at 95% on the folded residual.

Writes a JSON report to fabricated_prior/n_eff/validation_report.json
and prints a one-page summary.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture

from src.priors.mrr_resonance import (
    fsr_nm_from_nominal,
    lambda_residual_std_nm,
    load_mrr_prior_samples,
    theta_prior_std,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NPZ_PATH = REPO_ROOT / "fabricated_prior" / "n_eff" / "mrr_prior_samples.npz"
OUT_PATH = REPO_ROOT / "fabricated_prior" / "n_eff" / "validation_report.json"

# Paper parameters
LAMBDA_C_NM = 1550.0
N_G = 2.1
R0_M = 3.1e-6
DETUNING_SCALE_NM = 0.22  # placeholder — overwritten during sweep check


def fold_to_fsr(delta_lambda_nm: np.ndarray, fsr_nm: float) -> np.ndarray:
    half = 0.5 * fsr_nm
    return (delta_lambda_nm + half) % fsr_nm - half


def bic_sweep(x: np.ndarray, k_max: int = 4, seed: int = 0) -> dict:
    """Fit K=1..k_max Gaussian mixtures, return BIC per K and winning K."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    bics: dict[int, float] = {}
    for k in range(1, k_max + 1):
        gm = GaussianMixture(
            n_components=k, covariance_type="full",
            random_state=seed, n_init=5, max_iter=400,
        )
        gm.fit(x)
        bics[k] = float(gm.bic(x))
    winner = int(min(bics, key=bics.get))
    delta_vs_1 = {k: bics[k] - bics[1] for k in bics}
    return {"bic": bics, "winner_K": winner, "delta_bic_vs_K1": delta_vs_1}


def coverage_95(x: np.ndarray, mean: float, std: float) -> dict:
    z = (x - mean) / std
    frac = float(np.mean(np.abs(z) <= 1.96))
    return {
        "coverage_95": frac,
        "in_admissible_band": bool(0.90 <= frac <= 0.98),
        "band": [0.90, 0.98],
    }


def main() -> None:
    samples = load_mrr_prior_samples(NPZ_PATH)
    fsr_nm = fsr_nm_from_nominal(
        lambda_c_nm=LAMBDA_C_NM, n_g=N_G, radius_m=R0_M,
    )

    # raw (unfolded) stats
    delta_nm = samples["delta_lambda_m"] * 1e9
    phi_rad = samples["phi_rad"]
    raw_sigma_delta = float(np.std(delta_nm, ddof=1))
    raw_mean_delta = float(np.mean(delta_nm))
    raw_sigma_phi = float(np.std(phi_rad, ddof=1))
    raw_mean_phi = float(np.mean(phi_rad))

    # folded residual stats (what the prior actually uses)
    folded = fold_to_fsr(delta_nm, fsr_nm)
    folded_sigma = float(np.std(folded, ddof=1))
    folded_mean = float(np.mean(folded))
    sigma_lambda_helper = lambda_residual_std_nm(samples, fsr_nm=fsr_nm)

    # check 1 — paper numerical match
    paper_sigma_delta = 17.0  # nm (from §prior-construction)
    paper_sigma_phi = 1.77    # rad
    rel_err_sigma_delta = (raw_sigma_delta - paper_sigma_delta) / paper_sigma_delta
    rel_err_sigma_phi = (raw_sigma_phi - paper_sigma_phi) / paper_sigma_phi

    # check 2 — BIC unimodality on folded Δλ
    sub = np.random.default_rng(0).choice(len(folded), size=min(5000, len(folded)), replace=False)
    bic_result = bic_sweep(folded[sub], k_max=4)

    # check 3 — coverage gate. Gaussian with (mean=0, std=folded_sigma) vs
    # the empirical folded data: does 95% of data lie in ±1.96·σ?
    cov_result = coverage_95(folded, mean=0.0, std=folded_sigma)

    # downstream σ_θ linearisation at θ=0 using paper's detuning_scale_nm=0.22
    sigma_theta = theta_prior_std(folded_sigma, DETUNING_SCALE_NM)

    report = {
        "fsr_nm": fsr_nm,
        "raw_delta_lambda_nm": {
            "mean": raw_mean_delta, "std": raw_sigma_delta,
            "paper_std_claim": paper_sigma_delta,
            "rel_err_vs_paper": rel_err_sigma_delta,
        },
        "raw_phi_rad": {
            "mean": raw_mean_phi, "std": raw_sigma_phi,
            "paper_std_claim": paper_sigma_phi,
            "rel_err_vs_paper": rel_err_sigma_phi,
        },
        "folded_residual_nm": {
            "mean": folded_mean, "std": folded_sigma,
            "helper_std": sigma_lambda_helper,
        },
        "bic_unimodality": bic_result,
        "coverage_gate_95": cov_result,
        "downstream_sigma_theta_at_detuning_0p22nm": sigma_theta,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    # pretty print
    def ok(cond: bool) -> str:
        return "PASS" if cond else "FAIL"

    print("=" * 72)
    print("MRR prior validation report (smoothed LUT)")
    print("=" * 72)
    print(f"FSR at R=3.1 µm, n_g=2.1, λ=1550 nm : {fsr_nm:.2f} nm")
    print()
    print("[1] Numerical match to paper Methods §prior-construction")
    print(f"    σ_Δλ (raw) : {raw_sigma_delta:7.3f} nm   paper={paper_sigma_delta:.2f} nm   "
          f"Δ={rel_err_sigma_delta*100:+.1f}%   "
          f"{ok(abs(rel_err_sigma_delta) < 0.10)}")
    print(f"    σ_φ (raw)  : {raw_sigma_phi:7.3f} rad   paper={paper_sigma_phi:.2f} rad   "
          f"Δ={rel_err_sigma_phi*100:+.1f}%   "
          f"{ok(abs(rel_err_sigma_phi) < 0.10)}")
    print(f"    σ_Δλ (folded, in-comb): {folded_sigma:7.3f} nm   "
          f"(helper says {sigma_lambda_helper:.3f})")
    print()
    print("[2] BIC unimodality test on folded Δλ (K=1..4)")
    for k, bic in bic_result["bic"].items():
        d = bic_result["delta_bic_vs_K1"][k]
        mark = "  <-- winner" if k == bic_result["winner_K"] else ""
        print(f"    K={k} : BIC={bic:12.1f}   ΔBIC vs K=1 = {d:+10.1f}{mark}")
    print(f"    Paper claim: unimodal ⇒ K=1 wins.   "
          f"{ok(bic_result['winner_K'] == 1)}")
    print()
    print("[3] §10.5 coverage admissibility gate at 95%")
    print(f"    Empirical coverage vs N(0, σ={folded_sigma:.2f}): "
          f"{cov_result['coverage_95']*100:.2f}%   band [90, 98]%   "
          f"{ok(cov_result['in_admissible_band'])}")
    print()
    print(f"[downstream] σ_θ at detuning_scale=0.22 nm : {sigma_theta:.3f}")
    if sigma_theta >= 1.0:
        print("    ⚠ σ_θ ≥ 1 ⇒ tanh saturates — detuning_scale must be raised "
              "to match actual heater tuning range.")
    print()
    print(f"Report saved to {OUT_PATH}")


if __name__ == "__main__":
    main()

"""MRR resonance fabrication-prior pushforward.

Mirrors the role of `dc_theta_cpl_prior_fit.json` for the Clements DC
coupler: turn the FDTD MC artifact `mrr_prior_samples.npz` into a
broadcast σ_θ for the MRR add-drop forward at θ=0. Test both the
arithmetic helpers in isolation and the integrated builder against the
checked-in artifact, so regressions in either layer surface here.
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from src.priors import (
    build_mrr_fabrication_prior,
    fsr_nm_from_nominal,
    lambda_residual_mean_nm,
    lambda_residual_std_nm,
    load_mrr_prior_samples,
    theta_prior_mean,
    theta_prior_std,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_PATH = REPO_ROOT / "fabricated_prior" / "n_eff" / "mrr_prior_samples.npz"


def test_load_mrr_prior_samples_required_keys():
    samples = load_mrr_prior_samples(SAMPLES_PATH)
    for key in ("radius_m", "neff", "lambda_res_m", "delta_lambda_m"):
        assert key in samples
        assert samples[key].ndim == 1
    n = samples["radius_m"].size
    for v in samples.values():
        assert v.size == n


def test_load_mrr_prior_samples_missing_file():
    with pytest.raises(FileNotFoundError):
        load_mrr_prior_samples(REPO_ROOT / "does_not_exist.npz")


def test_load_mrr_prior_samples_missing_keys(tmp_path: Path):
    bad = tmp_path / "bad.npz"
    np.savez(bad, radius_m=np.zeros(3), neff=np.zeros(3))
    with pytest.raises(KeyError):
        load_mrr_prior_samples(bad)


def test_fsr_nm_closed_form():
    # FSR = λ² / (2π R n_g); cross-check against a hand value.
    fsr = fsr_nm_from_nominal(lambda_c_nm=1550.0, n_g=2.1, radius_m=3.1e-6)
    expected = (1550e-9) ** 2 / (2.0 * math.pi * 3.1e-6 * 2.1) * 1e9
    assert math.isclose(fsr, expected, rel_tol=1e-12)
    assert fsr > 0


def test_fsr_nm_rejects_nonpositive():
    with pytest.raises(ValueError):
        fsr_nm_from_nominal(lambda_c_nm=1550.0, n_g=2.1, radius_m=0.0)
    with pytest.raises(ValueError):
        fsr_nm_from_nominal(lambda_c_nm=1550.0, n_g=0.0, radius_m=3.1e-6)


def test_lambda_residual_fold_into_window():
    # Synthetic: uniform on (-2 FSR, 2 FSR) folds to uniform on (-FSR/2, FSR/2),
    # whose std is FSR / sqrt(12) and mean ≈ 0.
    rng = np.random.default_rng(0)
    fsr_nm = 50.0
    raw_nm = rng.uniform(-2 * fsr_nm, 2 * fsr_nm, size=200_000)
    samples = {"delta_lambda_m": raw_nm * 1e-9}
    sigma = lambda_residual_std_nm(samples, fsr_nm=fsr_nm)
    expected = fsr_nm / math.sqrt(12.0)
    assert math.isclose(sigma, expected, rel_tol=5e-3)
    # mean of folded uniform on ±FSR/2 is 0 to within MC noise (~ FSR/sqrt(12·N))
    mu = lambda_residual_mean_nm(samples, fsr_nm=fsr_nm)
    assert abs(mu) < fsr_nm / math.sqrt(12.0 * 200_000) * 5  # 5σ MC band


def test_lambda_residual_mean_carries_systematic_bias():
    # Synthetic: tight Gaussian centered at +3 nm, well inside ±FSR/2 ⇒
    # folding is a no-op and the empirical mean ≈ +3 nm survives.
    rng = np.random.default_rng(1)
    fsr_nm = 60.0
    raw_nm = rng.normal(3.0, 0.5, 50_000)
    samples = {"delta_lambda_m": raw_nm * 1e-9}
    mu = lambda_residual_mean_nm(samples, fsr_nm=fsr_nm)
    assert math.isclose(mu, 3.0, abs_tol=0.05)


def test_theta_prior_std_linearisation():
    assert theta_prior_std(0.5, 0.22) == pytest.approx(0.5 / 0.22)
    assert theta_prior_std(0.0, 0.22) == 0.0
    with pytest.raises(ValueError):
        theta_prior_std(0.5, 0.0)
    with pytest.raises(ValueError):
        theta_prior_std(-0.1, 0.22)


def test_theta_prior_mean_linearisation():
    # Same dλ/dθ inversion as σ; carries sign and zero through.
    assert theta_prior_mean(0.5, 0.22) == pytest.approx(0.5 / 0.22)
    assert theta_prior_mean(-0.5, 0.22) == pytest.approx(-0.5 / 0.22)
    assert theta_prior_mean(0.0, 0.22) == 0.0
    with pytest.raises(ValueError):
        theta_prior_mean(0.5, 0.0)


def test_build_prior_accepts_path_and_dict():
    n = 16
    samples = load_mrr_prior_samples(SAMPLES_PATH)
    # Post-trim artifact σ_λ ≈ 1.7 nm vs detuning_scale_nm=3.0 nm ⇒
    # σ_θ ≈ 0.58, safely inside the tanh linearisation regime.
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning would fail
        mean_a, std_a = build_mrr_fabrication_prior(
            n, samples,
            detuning_scale_nm=3.0, lambda_c_nm=1550.0,
            n_g=2.1, radius_nominal_m=3.1153e-6,
        )
        mean_b, std_b = build_mrr_fabrication_prior(
            n, SAMPLES_PATH,
            detuning_scale_nm=3.0, lambda_c_nm=1550.0,
            n_g=2.1, radius_nominal_m=3.1153e-6,
        )
    assert mean_a.shape == (n,) and std_a.shape == (n,)
    assert torch.all(std_a > 0)
    # Path/dict equivalence — same artifact, same answer.
    assert torch.allclose(mean_a, mean_b)
    assert torch.allclose(std_a, std_b)
    # Broadcast contract: every entry is the same physics-derived (μ, σ).
    assert torch.allclose(mean_a, mean_a[0].expand_as(mean_a))
    assert torch.allclose(std_a, std_a[0].expand_as(std_a))


def test_build_prior_emits_saturation_warning():
    # Synthetic wide distribution: σ_λ ≈ 5 nm vs detuning_scale=2 nm ⇒
    # σ_θ ≈ 2.5, triggering the tanh-saturation warning. Uses synthetic
    # samples so the test is independent of the checked-in artifact's
    # (post-trim) σ_λ which is intentionally in the safe regime.
    rng = np.random.default_rng(13)
    samples = {"delta_lambda_m": rng.normal(0.0, 5.0, 20_000) * 1e-9}
    with pytest.warns(UserWarning, match="tanh saturates"):
        build_mrr_fabrication_prior(
            8, samples,
            detuning_scale_nm=2.0, lambda_c_nm=1550.0,
            n_g=2.1, radius_nominal_m=3.1153e-6,
            saturation_warn_threshold=1.0,
        )


def test_build_prior_no_warning_when_scale_matches_residual():
    # Pick a detuning_scale comparable to the residual σ_λ so σ_θ ≈ 1.
    # Use a synthetic narrow distribution to keep the test independent of
    # the artifact's actual residual width.
    rng = np.random.default_rng(7)
    sigma_lambda_target = 0.05  # nm
    samples = {"delta_lambda_m": rng.normal(0.0, sigma_lambda_target, 50_000) * 1e-9}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean, std = build_mrr_fabrication_prior(
            4, samples,
            detuning_scale_nm=0.5,  # σ_θ ≈ 0.05/0.5 = 0.1, well below 1.0
            lambda_c_nm=1550.0, n_g=2.1, radius_nominal_m=3.1e-6,
        )
    assert std[0].item() == pytest.approx(0.1, rel=0.05)
    # Synthetic data is mean-zero ⇒ μ_θ ≈ 0 within MC noise.
    assert mean[0].item() == pytest.approx(0.0, abs=0.01)


def test_build_prior_propagates_systematic_bias():
    # Synthetic narrow distribution centered at +1 nm, well inside ±FSR/2 ⇒
    # μ_θ should be +1/detuning_scale_nm, not zero. This is the regression
    # for the "prior_mean = 0 hardcode" bug fixed alongside the smoothed
    # LUT regeneration.
    rng = np.random.default_rng(11)
    samples = {"delta_lambda_m": rng.normal(1.0, 0.1, 30_000) * 1e-9}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean, std = build_mrr_fabrication_prior(
            4, samples,
            detuning_scale_nm=2.0,  # μ_θ = 0.5, σ_θ = 0.05 ⇒ no saturation
            lambda_c_nm=1550.0, n_g=2.1, radius_nominal_m=3.1e-6,
        )
    assert mean[0].item() == pytest.approx(0.5, rel=0.02)
    assert std[0].item() == pytest.approx(0.05, rel=0.05)


def test_build_prior_rejects_bad_n_params():
    with pytest.raises(ValueError):
        build_mrr_fabrication_prior(
            0, SAMPLES_PATH,
            detuning_scale_nm=3.0, lambda_c_nm=1550.0,
            n_g=2.1, radius_nominal_m=3.1153e-6,
        )

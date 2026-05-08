"""Regression tests for the PHYSICS_RELAY Kalman predict step.

Claim B rests on this formula being correct, so each limiting case is
asserted analytically rather than inferred from an end-to-end run.

Process model (per dim, iid):
    x[w] - z_ref = ρ · (x[w-1] - z_ref) + √(1-ρ²)·σ_drift·ε_d + σ_control·ε_c

Given posterior q(x[w-1]) = N(μ_post, σ_post²) and marginalising innovations:
    E[x[w]]   = ρ·μ_post + (1-ρ)·z_ref
    Var[x[w]] = ρ²·σ_post² + (1-ρ²)·σ_drift² + σ_control²
"""
from __future__ import annotations

import math

import torch

from src.priors.modes import kalman_ar1_predict


def _make_inputs(n: int = 4, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "relay_mean": torch.randn(n, generator=g),
        "relay_std": torch.rand(n, generator=g) + 0.1,
        "z_ref": torch.randn(n, generator=g),
        "drift_std": torch.rand(n, generator=g) + 0.05,
        "control_std": torch.rand(n, generator=g) + 0.02,
    }


def test_rho_zero_full_mean_reversion():
    """ρ=0: all history forgotten, mean reverts fully to z_ref."""
    x = _make_inputs()
    mean, std = kalman_ar1_predict(rho=0.0, **x)
    torch.testing.assert_close(mean, x["z_ref"])
    expected_var = x["drift_std"].pow(2) + x["control_std"].pow(2)
    torch.testing.assert_close(std.pow(2), expected_var)


def test_rho_one_no_mean_reversion():
    """ρ=1: no mean reversion, posterior propagates unchanged; drift
    innovation is zero (by √(1-ρ²)) and only control jitter adds."""
    x = _make_inputs()
    mean, std = kalman_ar1_predict(rho=1.0, **x)
    torch.testing.assert_close(mean, x["relay_mean"])
    expected_var = x["relay_std"].pow(2) + x["control_std"].pow(2)
    torch.testing.assert_close(std.pow(2), expected_var)


def test_stationary_ar1_geometric_contraction():
    """drift=ctrl=0, ρ ∈ (0,1): deterministic AR(1) stationary propagation.
    Mean reverts geometrically toward z_ref, std multiplied by ρ per step.
    This is the test Reviewer A proposed (as 'drift=0 invariance') but
    stated incorrectly — it contracts, it does not preserve identity."""
    n = 4
    g = torch.Generator().manual_seed(1)
    rho = 0.6
    relay_mean = torch.randn(n, generator=g)
    relay_std = torch.rand(n, generator=g) + 0.1
    z_ref = torch.randn(n, generator=g)
    zero = torch.zeros(n)

    mean, std = kalman_ar1_predict(
        relay_mean=relay_mean,
        relay_std=relay_std,
        z_ref=z_ref,
        drift_std=zero,
        control_std=zero,
        rho=rho,
    )
    torch.testing.assert_close(mean, rho * relay_mean + (1.0 - rho) * z_ref)
    torch.testing.assert_close(std, rho * relay_std)


def test_mid_rho_numerical_reference():
    """ρ = exp(-1/τ) ≈ 0.6065 at τ=1. Analytic reference for one dim."""
    rho = math.exp(-1.0)
    mean, std = kalman_ar1_predict(
        relay_mean=torch.tensor([2.0]),
        relay_std=torch.tensor([0.4]),
        z_ref=torch.tensor([-1.0]),
        drift_std=torch.tensor([0.3]),
        control_std=torch.tensor([0.1]),
        rho=rho,
    )
    expected_mean = rho * 2.0 + (1.0 - rho) * (-1.0)
    expected_var = (
        rho * rho * 0.4 ** 2
        + (1.0 - rho * rho) * 0.3 ** 2
        + 0.1 ** 2
    )
    torch.testing.assert_close(mean, torch.tensor([expected_mean]))
    torch.testing.assert_close(std.pow(2), torch.tensor([expected_var]))


def test_std_non_negative_and_finite():
    """Random stress: std is always > 0 and finite."""
    for seed in range(20):
        x = _make_inputs(n=8, seed=seed)
        rho = 0.1 + 0.8 * ((seed % 7) / 7.0)
        _, std = kalman_ar1_predict(rho=rho, **x)
        assert torch.all(torch.isfinite(std))
        assert torch.all(std > 0)

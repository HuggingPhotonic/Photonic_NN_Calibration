from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, norm
from sklearn.mixture import GaussianMixture

# ============================================================
# Configuration
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "n_eff" / "distribution_fit_targets.csv"
OUT_DIR = BASE_DIR / "n_eff" / "distribution_fits"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_COMPONENTS = 4
RANDOM_STATE = 42

VARIABLES = [
    "neff",
    "lambda_res_nm",
    "delta_lambda_pm",
    "phi_rad",
]


# ============================================================
# Utilities
# ============================================================
def fit_gmms(x: np.ndarray, max_components: int = 4, random_state: int = 42):
    x2 = x.reshape(-1, 1)
    models, bics, aics = [], [], []
    for k in range(1, max_components + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=random_state,
        )
        gmm.fit(x2)
        models.append(gmm)
        bics.append(gmm.bic(x2))
        aics.append(gmm.aic(x2))
    best_idx = int(np.argmin(bics))
    return models, np.array(bics), np.array(aics), models[best_idx]


def gmm_pdf(model: GaussianMixture, x_grid: np.ndarray) -> np.ndarray:
    x2 = x_grid.reshape(-1, 1)
    return np.exp(model.score_samples(x2))


def gmm_cdf(model: GaussianMixture, x_grid: np.ndarray) -> np.ndarray:
    weights = model.weights_.ravel()
    means = model.means_.ravel()

    covs = model.covariances_
    if covs.ndim == 3:
        stds = np.sqrt(covs[:, 0, 0])
    elif covs.ndim == 2:
        stds = np.sqrt(covs[:, 0])
    else:
        stds = np.sqrt(covs).ravel()

    cdf = np.zeros_like(x_grid, dtype=float)
    for w, mu, sig in zip(weights, means, stds):
        cdf += w * norm.cdf(x_grid, loc=mu, scale=sig)
    return cdf


def ecdf(x: np.ndarray):
    xs = np.sort(x)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    return xs, ys


def extract_gmm_params(model: GaussianMixture) -> dict:
    covs = model.covariances_
    if covs.ndim == 3:
        stds = np.sqrt(covs[:, 0, 0]).tolist()
    elif covs.ndim == 2:
        stds = np.sqrt(covs[:, 0]).tolist()
    else:
        stds = np.sqrt(covs).ravel().tolist()

    return {
        "n_components": int(model.n_components),
        "weights": model.weights_.ravel().tolist(),
        "means": model.means_.ravel().tolist(),
        "stds": stds,
    }


# ============================================================
# Load data
# ============================================================
df = pd.read_csv(DATA_PATH)

fit_summary = {}

# ============================================================
# Fit models
# ============================================================
for var in VARIABLES:
    x = df[var].dropna().to_numpy(dtype=float)
    models, bics, aics, best_model = fit_gmms(x, MAX_COMPONENTS, RANDOM_STATE)

    fit_summary[var] = {
        "best_model": extract_gmm_params(best_model),
        "BICs": bics.tolist(),
        "AICs": aics.tolist(),
        "sample_mean": float(np.mean(x)),
        "sample_std": float(np.std(x)),
        "sample_min": float(np.min(x)),
        "sample_max": float(np.max(x)),
    }

with open(OUT_DIR / "gmm_fit_summary.json", "w", encoding="utf-8") as f:
    json.dump(fit_summary, f, indent=2)

# ============================================================
# 1) Histogram + KDE + GMM overlay
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
axes = axes.ravel()

for ax, var in zip(axes, VARIABLES):
    x = df[var].dropna().to_numpy(dtype=float)

    _, _, _, best_model = fit_gmms(x, MAX_COMPONENTS, RANDOM_STATE)

    ax.hist(
        x,
        bins=60,
        density=True,
        alpha=0.40,
        edgecolor="black",
        linewidth=0.3,
        label="Histogram",
    )

    kde = gaussian_kde(x)
    x_grid = np.linspace(np.min(x), np.max(x), 600)

    ax.plot(x_grid, kde(x_grid), lw=2, label="KDE")
    ax.plot(x_grid, gmm_pdf(best_model, x_grid), lw=2, linestyle="--", label=f"Best GMM (K={best_model.n_components})")

    ax.set_title(var)
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)

fig.savefig(OUT_DIR / "gmm_fit_overlays.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 2) Model selection curves
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
axes = axes.ravel()
ks = np.arange(1, MAX_COMPONENTS + 1)

for ax, var in zip(axes, VARIABLES):
    bics = np.array(fit_summary[var]["BICs"])
    aics = np.array(fit_summary[var]["AICs"])

    ax.plot(ks, bics, marker="o", label="BIC")
    ax.plot(ks, aics, marker="s", label="AIC")
    ax.set_title(f"Model selection for {var}")
    ax.set_xlabel("Number of GMM components")
    ax.set_ylabel("Score")
    ax.set_xticks(ks)
    ax.legend()

fig.savefig(OUT_DIR / "gmm_model_selection.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 3) ECDF vs model CDF
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
axes = axes.ravel()

for ax, var in zip(axes, VARIABLES):
    x = df[var].dropna().to_numpy(dtype=float)
    _, _, _, best_model = fit_gmms(x, MAX_COMPONENTS, RANDOM_STATE)

    xs, ys = ecdf(x)
    model_cdf = gmm_cdf(best_model, xs)

    ax.plot(xs, ys, label="Empirical CDF", lw=2)
    ax.plot(xs, model_cdf, "--", label=f"GMM CDF (K={best_model.n_components})", lw=2)

    ax.set_title(f"ECDF vs model CDF: {var}")
    ax.set_xlabel(var)
    ax.set_ylabel("CDF")
    ax.legend(fontsize=8)

fig.savefig(OUT_DIR / "gmm_ecdf_vs_modelcdf.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 4) P-P plot
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
axes = axes.ravel()

for ax, var in zip(axes, VARIABLES):
    x = df[var].dropna().to_numpy(dtype=float)
    _, _, _, best_model = fit_gmms(x, MAX_COMPONENTS, RANDOM_STATE)

    xs, emp_cdf = ecdf(x)
    model_cdf = gmm_cdf(best_model, xs)

    ax.plot(emp_cdf, model_cdf, "o", markersize=2, alpha=0.6)
    ax.plot([0, 1], [0, 1], "r--", lw=2)

    ax.set_title(f"P-P plot: {var}")
    ax.set_xlabel("Empirical CDF")
    ax.set_ylabel("Model CDF")

fig.savefig(OUT_DIR / "gmm_pp_plots.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 5) Density residual plots
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
axes = axes.ravel()

for ax, var in zip(axes, VARIABLES):
    x = df[var].dropna().to_numpy(dtype=float)
    _, _, _, best_model = fit_gmms(x, MAX_COMPONENTS, RANDOM_STATE)

    hist_density, bin_edges = np.histogram(x, bins=50, density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    model_density = gmm_pdf(best_model, bin_centers)
    residual = hist_density - model_density

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.bar(bin_centers, residual, width=(bin_edges[1] - bin_edges[0]), alpha=0.6)
    ax.set_title(f"Density residual: {var}")
    ax.set_xlabel(var)
    ax.set_ylabel("Observed - model")

fig.savefig(OUT_DIR / "gmm_density_residuals.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 6) Optional: single-Gaussian Q-Q style diagnostic
#    This is NOT for validating GMM directly;
#    it is used to show whether a single Gaussian is inadequate.
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
axes = axes.ravel()

for ax, var in zip(axes, VARIABLES):
    x = np.sort(df[var].dropna().to_numpy(dtype=float))
    n = len(x)

    # theoretical quantiles of a single Gaussian with sample mean/std
    mu = np.mean(x)
    sig = np.std(x)
    p = (np.arange(1, n + 1) - 0.5) / n
    q_theory = norm.ppf(p, loc=mu, scale=sig)

    ax.plot(q_theory, x, ".", markersize=2, alpha=0.6)
    qmin = min(q_theory.min(), x.min())
    qmax = max(q_theory.max(), x.max())
    ax.plot([qmin, qmax], [qmin, qmax], "r--", lw=2)

    ax.set_title(f"Single-Gaussian Q-Q check: {var}")
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Empirical quantiles")

fig.savefig(OUT_DIR / "single_gaussian_qq_checks.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 7) Save compact parameter table
# ============================================================
rows = []
for var in VARIABLES:
    best = fit_summary[var]["best_model"]
    K = best["n_components"]
    for i in range(K):
        rows.append(
            {
                "variable": var,
                "component": i + 1,
                "weight": best["weights"][i],
                "mean": best["means"][i],
                "std": best["stds"][i],
                "best_K": K,
            }
        )

param_df = pd.DataFrame(rows)
param_df.to_csv(OUT_DIR / "gmm_best_parameters.csv", index=False)

# ============================================================
# Print summary
# ============================================================
for var in VARIABLES:
    print("=" * 72)
    print(f"Variable: {var}")
    print(f"Sample mean/std: {fit_summary[var]['sample_mean']:.6f} / {fit_summary[var]['sample_std']:.6f}")
    print(f"BICs: {fit_summary[var]['BICs']}")
    print(f"AICs: {fit_summary[var]['AICs']}")
    best = fit_summary[var]["best_model"]
    print(f"Best K by BIC: {best['n_components']}")
    for i, (w, mu, sig) in enumerate(zip(best["weights"], best["means"], best["stds"]), start=1):
        print(f"  Component {i}: weight={w:.6f}, mean={mu:.6f}, std={sig:.6f}")

print("\nSaved outputs to:")
print(OUT_DIR)
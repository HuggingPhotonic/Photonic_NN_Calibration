from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import gaussian_kde, norm
from sklearn.mixture import GaussianMixture
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ============================================================
# Configuration
# ============================================================
MAT_PATH = Path("/Users/fans/code/physics_informed_digital_twin_PNN/physical_prior/simulation_data/neff_width_height_map.mat")

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "mzi_phi_prior"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Operating wavelength
lambda_L = 1.55e-6

# Nominal MZI arm geometry
w0 = 0.40e-6
h0 = 0.18e-6
L1_0 = 100e-6
L2_0 = 100e-6

# Fabrication perturbation std
sigma_w1 = 2e-9
sigma_h1 = 2e-9
sigma_L1 = 10e-9

sigma_w2 = 2e-9
sigma_h2 = 2e-9
sigma_L2 = 10e-9

# Monte Carlo
n_samples = 30000
seed = 42

# GMM fitting
max_components = 4
random_state = 42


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


def summarize(name: str, arr: np.ndarray, scale: float = 1.0, unit: str = ""):
    print(
        f"{name:18s} mean = {np.mean(arr)*scale:.6f} {unit}, "
        f"std = {np.std(arr)*scale:.6f} {unit}, "
        f"min = {np.min(arr)*scale:.6f} {unit}, "
        f"max = {np.max(arr)*scale:.6f} {unit}"
    )


# ============================================================
# 1. Load neff mapping
# ============================================================
with h5py.File(MAT_PATH, "r") as f:
    width_list = np.squeeze(np.array(f["width_list"]))
    height_list = np.squeeze(np.array(f["height_list"]))
    neff_map = np.array(f["neff_map"])
    lambda0 = float(np.array(f["lambda0"]).item())

if neff_map.shape != (len(width_list), len(height_list)):
    if neff_map.T.shape == (len(width_list), len(height_list)):
        neff_map = neff_map.T
    else:
        raise ValueError(
            f"Unexpected neff_map shape {neff_map.shape}, "
            f"expected {(len(width_list), len(height_list))} or transpose."
        )

neff_map = np.array(neff_map, dtype=float)
neff_map[neff_map <= 0] = np.nan

if np.isnan(neff_map).any():
    valid_mean = np.nanmean(neff_map)
    neff_map_filled = np.where(np.isnan(neff_map), valid_mean, neff_map)
else:
    neff_map_filled = neff_map.copy()

interp_neff = RegularGridInterpolator(
    (width_list, height_list),
    neff_map_filled,
    bounds_error=False,
    fill_value=None
)

print("Loaded neff map.")
print("width range (nm):", width_list.min() * 1e9, "~", width_list.max() * 1e9)
print("height range (nm):", height_list.min() * 1e9, "~", height_list.max() * 1e9)

# ============================================================
# 2. Visualize reused platform-level neff map
# ============================================================
W_nm = width_list * 1e9
H_nm = height_list * 1e9

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

im = axes[0].imshow(
    neff_map.T,
    origin="lower",
    aspect="auto",
    extent=[W_nm.min(), W_nm.max(), H_nm.min(), H_nm.max()],
)
axes[0].set_title(r"Reused platform map: $n_{\mathrm{eff}}(w,h)$")
axes[0].set_xlabel("Width (nm)")
axes[0].set_ylabel("Height (nm)")
cbar = plt.colorbar(im, ax=axes[0])
cbar.set_label(r"$n_{\mathrm{eff}}$")

cs = axes[1].contourf(W_nm, H_nm, neff_map.T, levels=25)
axes[1].set_title(r"Contour of $n_{\mathrm{eff}}(w,h)$")
axes[1].set_xlabel("Width (nm)")
axes[1].set_ylabel("Height (nm)")
cbar2 = plt.colorbar(cs, ax=axes[1])
cbar2.set_label(r"$n_{\mathrm{eff}}$")

fig.savefig(OUT_DIR / "mzi_reused_neff_2d_mapping.png", dpi=220, bbox_inches="tight")
plt.close(fig)

W_grid, H_grid = np.meshgrid(W_nm, H_nm, indexing="ij")
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(W_grid, H_grid, neff_map_filled, linewidth=0, antialiased=True)
ax.set_title(r"Surface of reused $n_{\mathrm{eff}}(w,h)$")
ax.set_xlabel("Width (nm)")
ax.set_ylabel("Height (nm)")
ax.set_zlabel(r"$n_{\mathrm{eff}}$")
fig.colorbar(surf, ax=ax, shrink=0.7, pad=0.1)
fig.savefig(OUT_DIR / "mzi_reused_neff_3d_surface.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 3. Monte Carlo on MZI arm geometry
# ============================================================
rng = np.random.default_rng(seed)

w1 = rng.normal(w0, sigma_w1, n_samples)
h1 = rng.normal(h0, sigma_h1, n_samples)
L1 = rng.normal(L1_0, sigma_L1, n_samples)

w2 = rng.normal(w0, sigma_w2, n_samples)
h2 = rng.normal(h0, sigma_h2, n_samples)
L2 = rng.normal(L2_0, sigma_L2, n_samples)

w1 = np.clip(w1, width_list.min(), width_list.max())
h1 = np.clip(h1, height_list.min(), height_list.max())
w2 = np.clip(w2, width_list.min(), width_list.max())
h2 = np.clip(h2, height_list.min(), height_list.max())

neff1 = interp_neff(np.column_stack([w1, h1]))
neff2 = interp_neff(np.column_stack([w2, h2]))

# ============================================================
# 4. Compute phase priors
# ============================================================
phi1 = 2 * np.pi * neff1 * L1 / lambda_L
phi2 = 2 * np.pi * neff2 * L2 / lambda_L
phi_delta = phi1 - phi2
phi_delta_wrapped = (phi_delta + np.pi) % (2 * np.pi) - np.pi

dw = w1 - w2
dh = h1 - h2
dL = L1 - L2
dneff = neff1 - neff2

print("\nSummary statistics:")
summarize("neff1", neff1)
summarize("neff2", neff2)
summarize("phi1", phi1, 1.0, "rad")
summarize("phi2", phi2, 1.0, "rad")
summarize("phi_delta", phi_delta, 1.0, "rad")
summarize("phi_delta_wrap", phi_delta_wrapped, 1.0, "rad")

# ============================================================
# 5. Save raw samples
# ============================================================
samples_df = pd.DataFrame({
    "w1_m": w1,
    "h1_m": h1,
    "L1_m": L1,
    "neff1": neff1,
    "phi1_rad": phi1,
    "w2_m": w2,
    "h2_m": h2,
    "L2_m": L2,
    "neff2": neff2,
    "phi2_rad": phi2,
    "dw_m": dw,
    "dh_m": dh,
    "dL_m": dL,
    "dneff": dneff,
    "phi_delta_rad": phi_delta,
    "phi_delta_wrapped_rad": phi_delta_wrapped,
})
samples_df.to_csv(OUT_DIR / "mzi_phi_samples.csv", index=False)

# ============================================================
# 6. Geometry perturbation visualization
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)

axes[0, 0].hist(w1 * 1e9, bins=60, edgecolor="black", linewidth=0.3)
axes[0, 0].set_title(r"$w_1$")
axes[0, 0].set_xlabel("nm")

axes[0, 1].hist(h1 * 1e9, bins=60, edgecolor="black", linewidth=0.3)
axes[0, 1].set_title(r"$h_1$")
axes[0, 1].set_xlabel("nm")

axes[0, 2].hist(L1 * 1e6, bins=60, edgecolor="black", linewidth=0.3)
axes[0, 2].set_title(r"$L_1$")
axes[0, 2].set_xlabel(r"$\mu$m")

axes[1, 0].hist(w2 * 1e9, bins=60, edgecolor="black", linewidth=0.3)
axes[1, 0].set_title(r"$w_2$")
axes[1, 0].set_xlabel("nm")

axes[1, 1].hist(h2 * 1e9, bins=60, edgecolor="black", linewidth=0.3)
axes[1, 1].set_title(r"$h_2$")
axes[1, 1].set_xlabel("nm")

axes[1, 2].hist(L2 * 1e6, bins=60, edgecolor="black", linewidth=0.3)
axes[1, 2].set_title(r"$L_2$")
axes[1, 2].set_xlabel(r"$\mu$m")

fig.savefig(OUT_DIR / "mzi_geometry_priors.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 7. Raw induced distributions, MRR-style completeness
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)

axes[0, 0].hist(neff1, bins=60, edgecolor="black", linewidth=0.3)
axes[0, 0].set_title(r"$n_{\mathrm{eff},1}$")

axes[0, 1].hist(neff2, bins=60, edgecolor="black", linewidth=0.3)
axes[0, 1].set_title(r"$n_{\mathrm{eff},2}$")

axes[0, 2].hist(dneff, bins=60, edgecolor="black", linewidth=0.3)
axes[0, 2].set_title(r"$\Delta n_{\mathrm{eff}} = n_{\mathrm{eff},1}-n_{\mathrm{eff},2}$")

axes[1, 0].hist(phi1, bins=60, edgecolor="black", linewidth=0.3)
axes[1, 0].set_title(r"$\phi_1$")
axes[1, 0].set_xlabel("rad")

axes[1, 1].hist(phi2, bins=60, edgecolor="black", linewidth=0.3)
axes[1, 1].set_title(r"$\phi_2$")
axes[1, 1].set_xlabel("rad")

axes[1, 2].hist(phi_delta, bins=60, edgecolor="black", linewidth=0.3)
axes[1, 2].set_title(r"$\phi_\Delta = \phi_1-\phi_2$")
axes[1, 2].set_xlabel("rad")

fig.savefig(OUT_DIR / "mzi_phi_raw_distributions_full.png", dpi=220, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.5), constrained_layout=True)

axes[0].hist(dw * 1e9, bins=60, edgecolor="black", linewidth=0.3)
axes[0].set_title(r"$\Delta w = w_1-w_2$")
axes[0].set_xlabel("nm")

axes[1].hist(dh * 1e9, bins=60, edgecolor="black", linewidth=0.3)
axes[1].set_title(r"$\Delta h = h_1-h_2$")
axes[1].set_xlabel("nm")

axes[2].hist(dL * 1e9, bins=60, edgecolor="black", linewidth=0.3)
axes[2].set_title(r"$\Delta L = L_1-L_2$")
axes[2].set_xlabel("nm")

fig.savefig(OUT_DIR / "mzi_differential_geometry_distributions.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 8. Upstream-to-downstream relation visualization
# ============================================================
idx = rng.choice(n_samples, size=min(5000, n_samples), replace=False)

fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), constrained_layout=True)

axes[0, 0].scatter(dw[idx] * 1e9, phi_delta[idx], s=5, alpha=0.35)
axes[0, 0].set_title(r"$\phi_\Delta$ vs $\Delta w$")
axes[0, 0].set_xlabel(r"$\Delta w$ (nm)")
axes[0, 0].set_ylabel(r"$\phi_\Delta$ (rad)")

axes[0, 1].scatter(dh[idx] * 1e9, phi_delta[idx], s=5, alpha=0.35)
axes[0, 1].set_title(r"$\phi_\Delta$ vs $\Delta h$")
axes[0, 1].set_xlabel(r"$\Delta h$ (nm)")
axes[0, 1].set_ylabel(r"$\phi_\Delta$ (rad)")

axes[1, 0].scatter(dL[idx] * 1e9, phi_delta[idx], s=5, alpha=0.35)
axes[1, 0].set_title(r"$\phi_\Delta$ vs $\Delta L$")
axes[1, 0].set_xlabel(r"$\Delta L$ (nm)")
axes[1, 0].set_ylabel(r"$\phi_\Delta$ (rad)")

axes[1, 1].scatter(dneff[idx], phi_delta[idx], s=5, alpha=0.35)
axes[1, 1].set_title(r"$\phi_\Delta$ vs $\Delta n_{\mathrm{eff}}$")
axes[1, 1].set_xlabel(r"$\Delta n_{\mathrm{eff}}$")
axes[1, 1].set_ylabel(r"$\phi_\Delta$ (rad)")

fig.savefig(OUT_DIR / "mzi_phi_vs_upstream_perturbations.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 9. Fit GMM to phi_delta
# ============================================================
target = phi_delta.copy()

models, bics, aics, best_model = fit_gmms(
    target,
    max_components=max_components,
    random_state=random_state,
)

best_params = extract_gmm_params(best_model)

fit_summary = {
    "target": "phi_delta_rad",
    "best_model": best_params,
    "BICs": bics.tolist(),
    "AICs": aics.tolist(),
    "sample_mean": float(np.mean(target)),
    "sample_std": float(np.std(target)),
    "sample_min": float(np.min(target)),
    "sample_max": float(np.max(target)),
}

with open(OUT_DIR / "mzi_phi_gmm_summary.json", "w", encoding="utf-8") as f:
    json.dump(fit_summary, f, indent=2)

param_df = pd.DataFrame({
    "component": np.arange(1, best_params["n_components"] + 1),
    "weight": best_params["weights"],
    "mean": best_params["means"],
    "std": best_params["stds"],
})
param_df.to_csv(OUT_DIR / "mzi_phi_gmm_parameters.csv", index=False)

# ============================================================
# 10. Histogram + KDE + GMM overlay
# ============================================================
x = target
x_grid = np.linspace(np.min(x), np.max(x), 800)
kde = gaussian_kde(x)

fig, ax = plt.subplots(figsize=(7.5, 5.2), constrained_layout=True)
ax.hist(x, bins=60, density=True, alpha=0.40, edgecolor="black", linewidth=0.3, label="Histogram")
ax.plot(x_grid, kde(x_grid), lw=2, label="KDE")
ax.plot(x_grid, gmm_pdf(best_model, x_grid), "--", lw=2, label=f"Best GMM (K={best_model.n_components})")
ax.set_title(r"Prior fit for MZI differential phase $\phi_\Delta$")
ax.set_xlabel(r"$\phi_\Delta$ (rad)")
ax.set_ylabel("Density")
ax.legend()
fig.savefig(OUT_DIR / "mzi_phi_gmm_overlay.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 11. Model selection
# ============================================================
fig, ax = plt.subplots(figsize=(6.5, 4.8), constrained_layout=True)
ks = np.arange(1, max_components + 1)
ax.plot(ks, bics, marker="o", label="BIC")
ax.plot(ks, aics, marker="s", label="AIC")
ax.set_xlabel("Number of GMM components")
ax.set_ylabel("Score")
ax.set_title(r"GMM model selection for $\phi_\Delta$")
ax.set_xticks(ks)
ax.legend()
fig.savefig(OUT_DIR / "mzi_phi_model_selection.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 12. ECDF vs model CDF
# ============================================================
xs, emp_cdf = ecdf(x)
model_cdf = gmm_cdf(best_model, xs)

fig, ax = plt.subplots(figsize=(6.5, 4.8), constrained_layout=True)
ax.plot(xs, emp_cdf, lw=2, label="Empirical CDF")
ax.plot(xs, model_cdf, "--", lw=2, label=f"GMM CDF (K={best_model.n_components})")
ax.set_xlabel(r"$\phi_\Delta$ (rad)")
ax.set_ylabel("CDF")
ax.set_title(r"ECDF vs model CDF for $\phi_\Delta$")
ax.legend()
fig.savefig(OUT_DIR / "mzi_phi_ecdf_vs_modelcdf.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 13. P-P plot
# ============================================================
fig, ax = plt.subplots(figsize=(6.5, 4.8), constrained_layout=True)
ax.plot(emp_cdf, model_cdf, "o", markersize=2, alpha=0.6)
ax.plot([0, 1], [0, 1], "r--", lw=2)
ax.set_title(r"P-P plot for $\phi_\Delta$")
ax.set_xlabel("Empirical CDF")
ax.set_ylabel("Model CDF")
fig.savefig(OUT_DIR / "mzi_phi_pp_plot.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 14. Density residual
# ============================================================
hist_density, bin_edges = np.histogram(x, bins=50, density=True)
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
model_density = gmm_pdf(best_model, bin_centers)
residual = hist_density - model_density

fig, ax = plt.subplots(figsize=(6.5, 4.8), constrained_layout=True)
ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
ax.bar(bin_centers, residual, width=(bin_edges[1] - bin_edges[0]), alpha=0.6)
ax.set_title(r"Density residual for $\phi_\Delta$")
ax.set_xlabel(r"$\phi_\Delta$ (rad)")
ax.set_ylabel("Observed - model")
fig.savefig(OUT_DIR / "mzi_phi_density_residual.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 15. Single-Gaussian Q-Q check
# ============================================================
x_sorted = np.sort(x)
nq = len(x_sorted)
mu = np.mean(x_sorted)
sig = np.std(x_sorted)
p = (np.arange(1, nq + 1) - 0.5) / nq
q_theory = norm.ppf(p, loc=mu, scale=sig)

fig, ax = plt.subplots(figsize=(6.5, 4.8), constrained_layout=True)
ax.plot(q_theory, x_sorted, ".", markersize=2, alpha=0.6)
qmin = min(q_theory.min(), x_sorted.min())
qmax = max(q_theory.max(), x_sorted.max())
ax.plot([qmin, qmax], [qmin, qmax], "r--", lw=2)
ax.set_title(r"Single-Gaussian Q-Q check for $\phi_\Delta$")
ax.set_xlabel("Theoretical quantiles")
ax.set_ylabel("Empirical quantiles")
fig.savefig(OUT_DIR / "mzi_phi_single_gaussian_qq.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 16. Save metadata
# ============================================================
config = {
    "mat_path": str(MAT_PATH),
    "lambda_L_m": lambda_L,
    "nominal_geometry": {
        "w0_m": w0,
        "h0_m": h0,
        "L1_0_m": L1_0,
        "L2_0_m": L2_0,
    },
    "std_geometry": {
        "sigma_w1_m": sigma_w1,
        "sigma_h1_m": sigma_h1,
        "sigma_L1_m": sigma_L1,
        "sigma_w2_m": sigma_w2,
        "sigma_h2_m": sigma_h2,
        "sigma_L2_m": sigma_L2,
    },
    "sampling": {
        "n_samples": int(n_samples),
        "seed": int(seed),
    },
    "best_gmm": best_params,
}
with open(OUT_DIR / "mzi_phi_config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)

print("\nBest GMM for phi_delta:")
print(best_params)
print("\nAll outputs saved under:")
print(OUT_DIR)
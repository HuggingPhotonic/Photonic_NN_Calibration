from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import gaussian_kde, norm
from sklearn.mixture import GaussianMixture
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ============================================================
# Configuration
# ============================================================
# Update this path to the .mat file exported by mesh_phi_prior_mode_fde.lsf
MAT_PATH = Path("fabricated_prior/simulation_data/mesh_phi_neff_map.mat")

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "mesh_phi_prior"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Operating wavelength
lambda_L = 1.55e-6

# Nominal mesh phase-shifter geometry
# IMPORTANT:
#   Lps0 should be the actual straight phase-shifter length used in the
#   Clements mesh implementation.
#   The defaults below assume the same silicon platform as theta.lsf and a
#   representative 100 um straight phase-shifter section.
w0 = 0.50e-6
h0 = 0.22e-6
Lps0 = 100e-6

# Fabrication perturbation std
sigma_w = 4e-9
sigma_h = 2e-9
sigma_Lps = 20e-9

# Monte Carlo
n_samples = 30000
seed = 42

# GMM fitting
max_components = 4
random_state = 42


# ============================================================
# Utilities
# ============================================================
def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2 * np.pi) - np.pi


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


def ecdf(x: np.ndarray):
    xs = np.sort(x)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    return xs, ys


def gaussian_baseline_from_samples(x: np.ndarray):
    return np.mean(x), np.std(x)


def single_gaussian_qq_quantiles(x: np.ndarray):
    xs = np.sort(x)
    n = len(xs)
    p = (np.arange(1, n + 1) - 0.5) / n
    mu = np.mean(x)
    sigma = np.std(x)
    theo = norm.ppf(p, loc=mu, scale=sigma)
    return theo, xs


def wrapped_gmm_pdf(model: GaussianMixture, x_grid: np.ndarray, wrap_shifts: int = 3) -> np.ndarray:
    weights = model.weights_.ravel()
    means = model.means_.ravel()

    covs = model.covariances_
    if covs.ndim == 3:
        stds = np.sqrt(covs[:, 0, 0])
    elif covs.ndim == 2:
        stds = np.sqrt(covs[:, 0])
    else:
        stds = np.sqrt(covs).ravel()

    pdf = np.zeros_like(x_grid, dtype=float)
    shift_ids = np.arange(-wrap_shifts, wrap_shifts + 1)
    for w, mu, sig in zip(weights, means, stds):
        for k in shift_ids:
            pdf += w * norm.pdf(x_grid, loc=mu + 2 * np.pi * k, scale=sig)
    return pdf


def wrapped_gmm_cdf(model: GaussianMixture, x_grid: np.ndarray, wrap_shifts: int = 3) -> np.ndarray:
    """
    CDF on [-pi, pi), normalized using the truncated wrapped support.
    """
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
    shift_ids = np.arange(-wrap_shifts, wrap_shifts + 1)

    for w, mu, sig in zip(weights, means, stds):
        denom = 0.0
        num = np.zeros_like(x_grid, dtype=float)
        for k in shift_ids:
            lower = norm.cdf(-np.pi, loc=mu + 2 * np.pi * k, scale=sig)
            upper = norm.cdf(np.pi, loc=mu + 2 * np.pi * k, scale=sig)
            denom += (upper - lower)
            num += norm.cdf(x_grid, loc=mu + 2 * np.pi * k, scale=sig) - lower
        cdf += w * num / max(denom, 1e-12)
    return np.clip(cdf, 0.0, 1.0)


def approx_gmm_ppf(model: GaussianMixture, p_grid: np.ndarray, x_min: float, x_max: float, wrapped: bool, wrap_shifts: int = 3):
    x_dense = np.linspace(x_min, x_max, 4000)
    if wrapped:
        cdf_dense = wrapped_gmm_cdf(model, x_dense, wrap_shifts=wrap_shifts)
    else:
        weights = model.weights_.ravel()
        means = model.means_.ravel()
        covs = model.covariances_
        if covs.ndim == 3:
            stds = np.sqrt(covs[:, 0, 0])
        elif covs.ndim == 2:
            stds = np.sqrt(covs[:, 0])
        else:
            stds = np.sqrt(covs).ravel()

        cdf_dense = np.zeros_like(x_dense)
        for w, mu, sig in zip(weights, means, stds):
            cdf_dense += w * norm.cdf(x_dense, loc=mu, scale=sig)
    cdf_dense = np.maximum.accumulate(cdf_dense)
    return np.interp(p_grid, cdf_dense, x_dense)


def summarize(name: str, arr: np.ndarray, scale: float = 1.0, unit: str = ""):
    print(
        f"{name:22s} mean = {np.mean(arr)*scale:.6f} {unit}, "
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
    if "width0" in f:
        w0_file = float(np.array(f["width0"]).item())
        w0 = w0_file
    if "height0" in f:
        h0_file = float(np.array(f["height0"]).item())
        h0 = h0_file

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
    fill_value=None,
)

print("Loaded mesh phase-shifter neff map.")
print("width range (nm):", width_list.min() * 1e9, "~", width_list.max() * 1e9)
print("height range (nm):", height_list.min() * 1e9, "~", height_list.max() * 1e9)

# ============================================================
# 2. Visualize neff map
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
axes[0].set_title(r"Mesh phase-shifter map: $n_{\mathrm{eff}}(w,h)$")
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

fig.savefig(OUT_DIR / "mesh_phi_neff_2d_mapping.png", dpi=220, bbox_inches="tight")
plt.close(fig)

W_grid, H_grid = np.meshgrid(W_nm, H_nm, indexing="ij")
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(W_grid, H_grid, neff_map_filled, linewidth=0, antialiased=True)
ax.set_title(r"Surface of $n_{\mathrm{eff}}(w,h)$")
ax.set_xlabel("Width (nm)")
ax.set_ylabel("Height (nm)")
ax.set_zlabel(r"$n_{\mathrm{eff}}$")
fig.colorbar(surf, ax=ax, shrink=0.7, pad=0.1)
fig.savefig(OUT_DIR / "mesh_phi_neff_3d_surface.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 3. Monte Carlo on phase-shifter geometry
# ============================================================
rng = np.random.default_rng(seed)

w_samples = rng.normal(w0, sigma_w, n_samples)
h_samples = rng.normal(h0, sigma_h, n_samples)
Lps_samples = rng.normal(Lps0, sigma_Lps, n_samples)

w_samples = np.clip(w_samples, width_list.min(), width_list.max())
h_samples = np.clip(h_samples, height_list.min(), height_list.max())

neff_samples = interp_neff(np.column_stack([w_samples, h_samples]))
neff0 = float(interp_neff([[w0, h0]])[0])

# ============================================================
# 4. Compute absolute phase and static mismatch prior
# ============================================================
phi_abs = 2 * np.pi * neff_samples * Lps_samples / lambda_L
phi0 = 2 * np.pi * neff0 * Lps0 / lambda_L

# Static fabrication mismatch around the nominal phase-shifter state
phi_dev = phi_abs - phi0
phi_dev_wrapped = wrap_to_pi(phi_dev)

dw = w_samples - w0
dh = h_samples - h0
dL = Lps_samples - Lps0
dneff = neff_samples - neff0

print("\nSummary statistics:")
summarize("n_eff", neff_samples)
summarize("phi_abs", phi_abs)
summarize("phi_dev", phi_dev)
summarize("phi_dev_wrapped", phi_dev_wrapped)

# ============================================================
# 5. Fit GMMs to the wrapped static mismatch prior
# ============================================================
models, bics, aics, best_gmm = fit_gmms(
    phi_dev_wrapped,
    max_components=max_components,
    random_state=random_state,
)

best_params = extract_gmm_params(best_gmm)

summary = {
    "mat_path": str(MAT_PATH),
    "fit_variable": "phi_dev_wrapped_rad",
    "lambda_L_m": float(lambda_L),
    "nominal_geometry": {
        "w0_m": float(w0),
        "h0_m": float(h0),
        "Lps0_m": float(Lps0),
    },
    "std_geometry": {
        "sigma_w_m": float(sigma_w),
        "sigma_h_m": float(sigma_h),
        "sigma_Lps_m": float(sigma_Lps),
    },
    "sampling": {
        "n_samples": int(n_samples),
        "seed": int(seed),
    },
    "nominal_neff": float(neff0),
    "best_model": best_params,
}

with open(OUT_DIR / "mesh_phi_prior_fit.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

with open(OUT_DIR / "mesh_phi_prior_summary.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            **summary,
            "AIC": aics.tolist(),
            "BIC": bics.tolist(),
        },
        f,
        indent=2,
    )

np.savez(
    OUT_DIR / "mesh_phi_prior_samples.npz",
    phi_abs=phi_abs,
    phi_dev=phi_dev,
    phi_dev_wrapped=phi_dev_wrapped,
    neff_samples=neff_samples,
    dw=dw,
    dh=dh,
    dL=dL,
    dneff=dneff,
)

print("\nSaved:")
print(" -", OUT_DIR / "mesh_phi_prior_fit.json")
print(" -", OUT_DIR / "mesh_phi_prior_summary.json")
print(" -", OUT_DIR / "mesh_phi_prior_samples.npz")

# ============================================================
# 6. Visualize raw priors
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), constrained_layout=True)

axes[0, 0].hist(neff_samples, bins=60, edgecolor="black", linewidth=0.3)
axes[0, 0].set_title(r"Induced prior of $n_{\mathrm{eff}}$")
axes[0, 0].set_xlabel(r"$n_{\mathrm{eff}}$")
axes[0, 0].set_ylabel("Count")

axes[0, 1].hist(phi_abs, bins=60, edgecolor="black", linewidth=0.3)
axes[0, 1].set_title(r"Absolute phase prior of $\phi_{\mathrm{mesh}}$")
axes[0, 1].set_xlabel(r"$\phi_{\mathrm{mesh}}$ (rad)")
axes[0, 1].set_ylabel("Count")

axes[1, 0].hist(phi_dev, bins=60, edgecolor="black", linewidth=0.3)
axes[1, 0].set_title(r"Static mismatch prior of $\Delta\phi$")
axes[1, 0].set_xlabel(r"$\Delta\phi = \phi - \phi_0$ (rad)")
axes[1, 0].set_ylabel("Count")

axes[1, 1].hist(phi_dev_wrapped, bins=60, edgecolor="black", linewidth=0.3)
axes[1, 1].set_title(r"Wrapped static mismatch prior")
axes[1, 1].set_xlabel(r"$\mathrm{wrap}(\Delta\phi)$ (rad)")
axes[1, 1].set_ylabel("Count")

fig.savefig(OUT_DIR / "mesh_phi_prior_raw_distributions.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 7. Correlation scatter plots
# ============================================================
sel = slice(None, None, max(1, n_samples // 5000))
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), constrained_layout=True)

axes[0, 0].scatter(dw[sel] * 1e9, phi_dev_wrapped[sel], s=8, alpha=0.35)
axes[0, 0].set_title(r"$\mathrm{wrap}(\Delta\phi)$ vs $\Delta w$")
axes[0, 0].set_xlabel(r"$\Delta w$ (nm)")
axes[0, 0].set_ylabel(r"$\mathrm{wrap}(\Delta\phi)$ (rad)")

axes[0, 1].scatter(dh[sel] * 1e9, phi_dev_wrapped[sel], s=8, alpha=0.35)
axes[0, 1].set_title(r"$\mathrm{wrap}(\Delta\phi)$ vs $\Delta h$")
axes[0, 1].set_xlabel(r"$\Delta h$ (nm)")
axes[0, 1].set_ylabel(r"$\mathrm{wrap}(\Delta\phi)$ (rad)")

axes[1, 0].scatter(dL[sel] * 1e9, phi_dev_wrapped[sel], s=8, alpha=0.35)
axes[1, 0].set_title(r"$\mathrm{wrap}(\Delta\phi)$ vs $\Delta L_{\mathrm{ps}}$")
axes[1, 0].set_xlabel(r"$\Delta L_{\mathrm{ps}}$ (nm)")
axes[1, 0].set_ylabel(r"$\mathrm{wrap}(\Delta\phi)$ (rad)")

axes[1, 1].scatter(dneff[sel], phi_dev_wrapped[sel], s=8, alpha=0.35)
axes[1, 1].set_title(r"$\mathrm{wrap}(\Delta\phi)$ vs $\Delta n_{\mathrm{eff}}$")
axes[1, 1].set_xlabel(r"$\Delta n_{\mathrm{eff}}$")
axes[1, 1].set_ylabel(r"$\mathrm{wrap}(\Delta\phi)$ (rad)")

fig.savefig(OUT_DIR / "mesh_phi_prior_correlation_scatter.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 8. Model selection (AIC / BIC)
# ============================================================
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ks = np.arange(1, max_components + 1)
ax.plot(ks, bics, marker="o", label="BIC")
ax.plot(ks, aics, marker="s", label="AIC")
ax.set_xlabel("Number of GMM components")
ax.set_ylabel("Score")
ax.set_title(r"GMM model selection for wrapped $\Delta\phi$")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig(OUT_DIR / "mesh_phi_gmm_model_selection.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 9. Density fit: histogram + KDE + best GMM
# ============================================================
x_grid = np.linspace(-np.pi, np.pi, 1200)
kde = gaussian_kde(phi_dev_wrapped)
pdf_kde = kde(x_grid)
pdf_gmm = wrapped_gmm_pdf(best_gmm, x_grid, wrap_shifts=3)

fig, ax = plt.subplots(figsize=(7.2, 4.8))
ax.hist(phi_dev_wrapped, bins=60, density=True, alpha=0.35, label="Histogram")
ax.plot(x_grid, pdf_kde, linewidth=2.0, label="KDE")
ax.plot(x_grid, pdf_gmm, linewidth=2.0, linestyle="--", label=f"Best GMM (K={best_gmm.n_components})")
ax.set_title(r"Prior fit for wrapped mesh phase mismatch")
ax.set_xlabel(r"$\mathrm{wrap}(\Delta\phi)$ (rad)")
ax.set_ylabel("Density")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig(OUT_DIR / "mesh_phi_prior_fit.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 10. ECDF vs model CDF
# ============================================================
xs_ecdf, ys_ecdf = ecdf(phi_dev_wrapped)
cdf_gmm = wrapped_gmm_cdf(best_gmm, xs_ecdf, wrap_shifts=3)

fig, ax = plt.subplots(figsize=(7.0, 4.8))
ax.plot(xs_ecdf, ys_ecdf, linewidth=2.0, label="Empirical CDF")
ax.plot(xs_ecdf, cdf_gmm, linewidth=2.0, linestyle="--", label=f"GMM CDF (K={best_gmm.n_components})")
ax.set_title(r"ECDF vs model CDF for wrapped $\Delta\phi$")
ax.set_xlabel(r"$\mathrm{wrap}(\Delta\phi)$ (rad)")
ax.set_ylabel("CDF")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig(OUT_DIR / "mesh_phi_ecdf_vs_model_cdf.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 11. P-P plot
# ============================================================
fig, ax = plt.subplots(figsize=(5.4, 5.0))
ax.plot(ys_ecdf, cdf_gmm, linewidth=2.0)
ax.plot([0, 1], [0, 1], "r--", linewidth=1.8)
ax.set_title(r"P-P plot for wrapped $\Delta\phi$")
ax.set_xlabel("Empirical CDF")
ax.set_ylabel("Model CDF")
ax.grid(alpha=0.3)
fig.savefig(OUT_DIR / "mesh_phi_pp_plot.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 12. Q-Q plot against single Gaussian baseline
# ============================================================
theo_gauss, emp = single_gaussian_qq_quantiles(phi_dev_wrapped)
fig, ax = plt.subplots(figsize=(5.6, 5.0))
ax.plot(theo_gauss, emp, ".", alpha=0.6)
xmin = min(theo_gauss.min(), emp.min())
xmax = max(theo_gauss.max(), emp.max())
ax.plot([xmin, xmax], [xmin, xmax], "r--", linewidth=1.8)
ax.set_title(r"Single-Gaussian Q-Q check for wrapped $\Delta\phi$")
ax.set_xlabel("Theoretical quantiles")
ax.set_ylabel("Empirical quantiles")
ax.grid(alpha=0.3)
fig.savefig(OUT_DIR / "mesh_phi_single_gaussian_qq.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 13. Approximate Q-Q plot for best wrapped GMM
# ============================================================
n = len(phi_dev_wrapped)
p_grid = (np.arange(1, n + 1) - 0.5) / n
theo_gmm = approx_gmm_ppf(best_gmm, p_grid, -np.pi, np.pi, wrapped=True, wrap_shifts=3)
emp_sorted = np.sort(phi_dev_wrapped)

fig, ax = plt.subplots(figsize=(5.6, 5.0))
ax.plot(theo_gmm, emp_sorted, ".", alpha=0.6)
xmin = min(theo_gmm.min(), emp_sorted.min())
xmax = max(theo_gmm.max(), emp_sorted.max())
ax.plot([xmin, xmax], [xmin, xmax], "r--", linewidth=1.8)
ax.set_title(r"GMM Q-Q check for wrapped $\Delta\phi$")
ax.set_xlabel("Model quantiles")
ax.set_ylabel("Empirical quantiles")
ax.grid(alpha=0.3)
fig.savefig(OUT_DIR / "mesh_phi_gmm_qq.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 14. Density residual
# ============================================================
hist_counts, hist_edges = np.histogram(phi_dev_wrapped, bins=60, density=True)
hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
pdf_gmm_centers = wrapped_gmm_pdf(best_gmm, hist_centers, wrap_shifts=3)
residual = hist_counts - pdf_gmm_centers

fig, ax = plt.subplots(figsize=(7.0, 4.6))
ax.bar(hist_centers, residual, width=(hist_edges[1] - hist_edges[0]) * 0.95, alpha=0.55)
ax.axhline(0.0, linestyle="--", color="k")
ax.set_title(r"Density residual for wrapped mesh phase prior")
ax.set_xlabel(r"$\mathrm{wrap}(\Delta\phi)$ (rad)")
ax.set_ylabel("Observed - model")
ax.grid(alpha=0.3)
fig.savefig(OUT_DIR / "mesh_phi_density_residual.png", dpi=220, bbox_inches="tight")
plt.close(fig)

print("\nDone. Outputs are under:")
print(OUT_DIR)

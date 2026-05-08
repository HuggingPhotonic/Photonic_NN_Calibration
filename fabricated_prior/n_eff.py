from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ============================================================
# Configuration
# ============================================================
MAT_PATH = Path("/Users/fans/code/physics_informed_digital_twin_PNN/physical_prior/simulation_data/neff_width_height_map.mat")

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "n_eff"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# nominal geometry
w0 = 0.40e-6      # 400 nm
h0 = 0.18e-6      # 180 nm
# R0 chosen so m=26 puts nominal resonance exactly on λ0=1550 nm
# (2πR0·n_eff0/m = λ0 with n_eff0 ≈ 2.0591 from the smoothed MODE LUT).
# Using R0 = 3.10 µm exactly would land the ring at 1542.5 nm and leak
# a fictitious +7.5 nm systematic bias into the prior that is really a
# foundry design miss, not a fabrication spread.
R0 = 3.1153e-6    # ≈ 3.115 µm, see note above

# geometric prior std — post-trim residual (UV-trim literature:
# Atabaki et al. 2013, Carolan et al. 2014). Foundry-level pre-trim
# tolerances (σ_w=σ_h≈2 nm, σ_R≈5 nm) produce σ_λ ≈ 11 nm which
# exceeds any realistic in-operation heater tuning range; the values
# below model the residual AFTER post-fab trim (UV / long thermal
# anneal) that brings rings inside the per-ring fine-tune heater range.
sigma_w = 0.3e-9   # 0.3 nm
sigma_h = 0.3e-9   # 0.3 nm
sigma_R = 0.6e-9   # 0.6 nm

# Monte Carlo samples
n_samples = 20000

# random seed
seed = 42

# LUT smoothing — σ in lattice cells. Paper Methods §prior-construction:
# "σ_LUT = 4.5 lattice cells, i.e. ≈ 9 nm in w and 4.5 nm in h"
# (w grid spacing ≈ 2 nm, h grid spacing ≈ 1 nm). Smoothing suppresses
# FDTD grid noise so the pushforward is unimodal per the paper claim.
sigma_lut_cells = 4.5


# ============================================================
# Utilities
# ============================================================
def summarize(name: str, arr: np.ndarray, scale: float = 1.0, unit: str = "") -> None:
    print(
        f"{name:15s} mean = {np.mean(arr) * scale:.6f} {unit}, "
        f"std = {np.std(arr) * scale:.6f} {unit}, "
        f"min = {np.min(arr) * scale:.6f} {unit}, "
        f"max = {np.max(arr) * scale:.6f} {unit}"
    )


# ============================================================
# 1. Load .mat data
# ============================================================
with h5py.File(MAT_PATH, "r") as f:
    width_list = np.squeeze(np.array(f["width_list"]))
    height_list = np.squeeze(np.array(f["height_list"]))
    neff_map = np.array(f["neff_map"])
    lambda0 = float(np.array(f["lambda0"]).item())

print("Loaded data:")
print(" width_list shape:", width_list.shape)
print(" height_list shape:", height_list.shape)
print(" neff_map shape:", neff_map.shape)
print(" lambda0 =", lambda0)

# ------------------------------------------------------------
# Ensure shape matches (len(width_list), len(height_list))
# ------------------------------------------------------------
if neff_map.shape != (len(width_list), len(height_list)):
    if neff_map.T.shape == (len(width_list), len(height_list)):
        neff_map = neff_map.T
        print("Transposed neff_map to match (width, height).")
    else:
        raise ValueError(
            f"Unexpected neff_map shape {neff_map.shape}, "
            f"expected {(len(width_list), len(height_list))} or its transpose."
        )

# ============================================================
# 2. Clean invalid values
# ============================================================
neff_map = np.array(neff_map, dtype=float)

# If Lumerical invalid points were stored as -1 or 0, mask them
neff_map[neff_map <= 0] = np.nan

n_invalid = int(np.isnan(neff_map).sum())
print(f"Invalid points in neff_map: {n_invalid}")

# Fill NaNs for interpolation only
if np.isnan(neff_map).any():
    valid_mean = np.nanmean(neff_map)
    neff_map_filled = np.where(np.isnan(neff_map), valid_mean, neff_map)
else:
    neff_map_filled = neff_map.copy()

# Gaussian smoothing of the n_eff LUT suppresses FDTD grid noise before
# interpolation. σ in lattice cells; applied isotropically on the (w,h) grid.
neff_map_smoothed = gaussian_filter(neff_map_filled, sigma=sigma_lut_cells)

# ============================================================
# 3. Build interpolator: neff = f(w, h)
# ============================================================
interp_neff = RegularGridInterpolator(
    (width_list, height_list),
    neff_map_smoothed,
    bounds_error=False,
    fill_value=None
)

# ============================================================
# 4. Visualize 2D mapping n_eff = f(w,h)
# ============================================================
W_nm = width_list * 1e9
H_nm = height_list * 1e9

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

# 2D heatmap
im = axes[0].imshow(
    neff_map.T,
    origin="lower",
    aspect="auto",
    extent=[W_nm.min(), W_nm.max(), H_nm.min(), H_nm.max()],
)
axes[0].set_title(r"2D map of $n_{\mathrm{eff}}(w,h)$")
axes[0].set_xlabel("Width (nm)")
axes[0].set_ylabel("Height (nm)")
cbar = plt.colorbar(im, ax=axes[0])
cbar.set_label(r"$n_{\mathrm{eff}}$")

# contour map
cs = axes[1].contourf(W_nm, H_nm, neff_map.T, levels=25)
axes[1].set_title(r"Contour of $n_{\mathrm{eff}}(w,h)$")
axes[1].set_xlabel("Width (nm)")
axes[1].set_ylabel("Height (nm)")
cbar2 = plt.colorbar(cs, ax=axes[1])
cbar2.set_label(r"$n_{\mathrm{eff}}$")

fig.savefig(OUT_DIR / "neff_2d_mapping.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 5. 3D surface visualization
# ============================================================
W_grid, H_grid = np.meshgrid(W_nm, H_nm, indexing="ij")

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")
surf = ax.plot_surface(W_grid, H_grid, neff_map_filled, linewidth=0, antialiased=True)
ax.set_title(r"Surface of $n_{\mathrm{eff}}(w,h)$")
ax.set_xlabel("Width (nm)")
ax.set_ylabel("Height (nm)")
ax.set_zlabel(r"$n_{\mathrm{eff}}$")
fig.colorbar(surf, ax=ax, shrink=0.7, pad=0.1)

fig.savefig(OUT_DIR / "neff_3d_surface.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 6. Monte Carlo sampling of geometry priors
# ============================================================
rng = np.random.default_rng(seed)

w_samples = rng.normal(w0, sigma_w, n_samples)
h_samples = rng.normal(h0, sigma_h, n_samples)
R_samples = rng.normal(R0, sigma_R, n_samples)

# keep samples inside interpolation domain
w_samples = np.clip(w_samples, width_list.min(), width_list.max())
h_samples = np.clip(h_samples, height_list.min(), height_list.max())

points = np.column_stack([w_samples, h_samples])
neff_samples = interp_neff(points)

# ============================================================
# 7. Compute lambda_res, delta_lambda, phi
# ============================================================
# nominal neff at (w0, h0)
neff0 = float(interp_neff([[w0, h0]])[0])

# estimate resonance order m using nominal values
m = int(np.round((2 * np.pi * R0 * neff0) / lambda0))

# resonance wavelength
lambda_res_samples = 2 * np.pi * R_samples * neff_samples / m

# operating laser wavelength
lambda_L = lambda0

# detuning
delta_lambda_samples = lambda_L - lambda_res_samples

# round-trip phase at lambda_L
phi_samples = 4 * (np.pi ** 2) * R_samples * neff_samples / lambda_L

# ============================================================
# 8. Print summary
# ============================================================
print("\nSummary statistics:")
summarize("n_eff", neff_samples)
summarize("lambda_res", lambda_res_samples, 1e9, "nm")
summarize("delta_lambda", delta_lambda_samples, 1e12, "pm")
summarize("phi", phi_samples)

print(f"\nNominal neff0 = {neff0:.6f}")
print(f"Estimated resonance order m = {m}")

# ============================================================
# 9. Visualize induced distributions
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)

axes[0, 0].hist(neff_samples, bins=60, edgecolor="black", linewidth=0.3)
axes[0, 0].set_title(r"Induced prior of $n_{\mathrm{eff}}$")
axes[0, 0].set_xlabel(r"$n_{\mathrm{eff}}$")
axes[0, 0].set_ylabel("Count")

axes[0, 1].hist(lambda_res_samples * 1e9, bins=60, edgecolor="black", linewidth=0.3)
axes[0, 1].set_title(r"Induced prior of $\lambda_{\mathrm{res}}$")
axes[0, 1].set_xlabel(r"$\lambda_{\mathrm{res}}$ (nm)")
axes[0, 1].set_ylabel("Count")

axes[1, 0].hist(delta_lambda_samples * 1e12, bins=60, edgecolor="black", linewidth=0.3)
axes[1, 0].set_title(r"Induced prior of $\Delta\lambda$")
axes[1, 0].set_xlabel(r"$\Delta\lambda$ (pm)")
axes[1, 0].set_ylabel("Count")

axes[1, 1].hist(phi_samples, bins=60, edgecolor="black", linewidth=0.3)
axes[1, 1].set_title(r"Induced prior of $\phi$")
axes[1, 1].set_xlabel(r"$\phi$ (rad)")
axes[1, 1].set_ylabel("Count")

fig.savefig(OUT_DIR / "mrr_prior_distributions.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ============================================================
# 10. Save raw samples for later distribution fitting
# ============================================================
samples_dict = {
    "width_m": w_samples,
    "height_m": h_samples,
    "radius_m": R_samples,
    "neff": neff_samples,
    "lambda_res_m": lambda_res_samples,
    "delta_lambda_m": delta_lambda_samples,
    "phi_rad": phi_samples,
}

samples_df = pd.DataFrame(samples_dict)

samples_csv_path = OUT_DIR / "mrr_prior_samples.csv"
samples_df.to_csv(samples_csv_path, index=False)

samples_npz_path = OUT_DIR / "mrr_prior_samples.npz"
np.savez(
    samples_npz_path,
    width_m=w_samples,
    height_m=h_samples,
    radius_m=R_samples,
    neff=neff_samples,
    lambda_res_m=lambda_res_samples,
    delta_lambda_m=delta_lambda_samples,
    phi_rad=phi_samples,
)

print(f"Saved raw samples CSV to: {samples_csv_path}")
print(f"Saved raw samples NPZ to: {samples_npz_path}")

# ============================================================
# 11. Save fit-target-only table
# ============================================================
fit_df = pd.DataFrame({
    "neff": neff_samples,
    "lambda_res_nm": lambda_res_samples * 1e9,
    "delta_lambda_pm": delta_lambda_samples * 1e12,
    "phi_rad": phi_samples,
})

fit_csv_path = OUT_DIR / "distribution_fit_targets.csv"
fit_df.to_csv(fit_csv_path, index=False)

print(f"Saved fit targets CSV to: {fit_csv_path}")

# ============================================================
# 12. Save mapping table itself
# ============================================================
mapping_npz_path = OUT_DIR / "neff_mapping_table.npz"
np.savez(
    mapping_npz_path,
    width_list=width_list,
    height_list=height_list,
    neff_map=neff_map,
    neff_map_filled=neff_map_filled,
    neff_map_smoothed=neff_map_smoothed,
    lambda0=lambda0,
    sigma_lut_cells=sigma_lut_cells,
)

print(f"Saved mapping table NPZ to: {mapping_npz_path}")

# Also save a flat csv version of the mapping table
W_flat, H_flat = np.meshgrid(width_list, height_list, indexing="ij")
mapping_df = pd.DataFrame({
    "width_m": W_flat.ravel(),
    "height_m": H_flat.ravel(),
    "neff": neff_map.ravel(),
})

mapping_csv_path = OUT_DIR / "neff_mapping_table.csv"
mapping_df.to_csv(mapping_csv_path, index=False)

print(f"Saved mapping table CSV to: {mapping_csv_path}")

# ============================================================
# 13. Save metadata / config
# ============================================================
config = {
    "mat_path": str(MAT_PATH),
    "output_dir": str(OUT_DIR),
    "nominal_geometry": {
        "w0_m": w0,
        "h0_m": h0,
        "R0_m": R0,
    },
    "geometric_prior_std": {
        "sigma_w_m": sigma_w,
        "sigma_h_m": sigma_h,
        "sigma_R_m": sigma_R,
    },
    "sampling": {
        "n_samples": int(n_samples),
        "seed": int(seed),
    },
    "lut_smoothing": {
        "sigma_cells": float(sigma_lut_cells),
        "method": "scipy.ndimage.gaussian_filter (isotropic, cells)",
    },
    "wavelengths": {
        "lambda0_m": float(lambda0),
        "lambdaL_m": float(lambda_L),
    },
    "derived_nominal": {
        "neff0": float(neff0),
        "resonance_order_m": int(m),
    },
    "scan_range": {
        "width_min_m": float(width_list.min()),
        "width_max_m": float(width_list.max()),
        "height_min_m": float(height_list.min()),
        "height_max_m": float(height_list.max()),
    },
    "invalid_points_count": int(n_invalid),
}

config_path = OUT_DIR / "mrr_prior_config.json"
with open(config_path, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)

print(f"Saved config JSON to: {config_path}")

# ============================================================
# 14. Save summary statistics
# ============================================================
summary = {
    "n_eff": {
        "mean": float(np.mean(neff_samples)),
        "std": float(np.std(neff_samples)),
        "min": float(np.min(neff_samples)),
        "max": float(np.max(neff_samples)),
    },
    "lambda_res_nm": {
        "mean": float(np.mean(lambda_res_samples) * 1e9),
        "std": float(np.std(lambda_res_samples) * 1e9),
        "min": float(np.min(lambda_res_samples) * 1e9),
        "max": float(np.max(lambda_res_samples) * 1e9),
    },
    "delta_lambda_pm": {
        "mean": float(np.mean(delta_lambda_samples) * 1e12),
        "std": float(np.std(delta_lambda_samples) * 1e12),
        "min": float(np.min(delta_lambda_samples) * 1e12),
        "max": float(np.max(delta_lambda_samples) * 1e12),
    },
    "phi_rad": {
        "mean": float(np.mean(phi_samples)),
        "std": float(np.std(phi_samples)),
        "min": float(np.min(phi_samples)),
        "max": float(np.max(phi_samples)),
    },
}

summary_path = OUT_DIR / "mrr_prior_summary.json"
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(f"Saved summary JSON to: {summary_path}")

print("\nAll outputs saved under:")
print(OUT_DIR)
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import matplotlib.pyplot as plt

from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm, probplot
from sklearn.mixture import GaussianMixture

try:
    import h5py
except ImportError:
    h5py = None

try:
    from scipy.io import loadmat
except ImportError:
    loadmat = None


# ============================================================
# Configuration
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "dc_theta_cpl_prior_golden"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAT_PATH = BASE_DIR / "simulation_data" / "dc_theta_calibration_golden_varfdtd.mat"

g0 = 0.35e-6
Lc0 = 35.0e-6

sigma_g = 10e-9
sigma_Lc = 0.5e-6

n_samples = 30000
seed = 42

gmm_components = [1, 2, 3, 4]
n_bins = 60


# ============================================================
# MAT loading
# ============================================================
def load_mat_file(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"MAT file not found: {path}")

    if loadmat is not None:
        try:
            data = loadmat(path)
            return {k: v for k, v in data.items() if not k.startswith("__")}
        except Exception:
            pass

    if h5py is not None:
        with h5py.File(path, "r") as f:
            return {k: np.array(f[k]) for k in f.keys()}

    raise RuntimeError("Could not load MAT file. Install scipy and/or h5py.")


def squeeze_1d(x: np.ndarray) -> np.ndarray:
    return np.squeeze(np.array(x))


# ============================================================
# GMM helpers
# ============================================================
def fit_best_gmm_1d(x: np.ndarray, component_list: list[int]) -> Dict:
    x2 = x.reshape(-1, 1)

    aic_list = []
    bic_list = []
    models = []

    for k in component_list:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=0,
            reg_covar=1e-8,
        )
        gmm.fit(x2)
        aic_list.append(gmm.aic(x2))
        bic_list.append(gmm.bic(x2))
        models.append(gmm)

    best_idx = int(np.argmin(bic_list))
    best_model = models[best_idx]

    return {
        "component_list": component_list,
        "aic": aic_list,
        "bic": bic_list,
        "best_k": component_list[best_idx],
        "best_model": best_model,
    }


def gmm_pdf_1d(model: GaussianMixture, x: np.ndarray) -> np.ndarray:
    return np.exp(model.score_samples(x.reshape(-1, 1)))


def gmm_cdf_1d(model: GaussianMixture, x: np.ndarray) -> np.ndarray:
    weights = model.weights_
    means = model.means_.ravel()
    stds = np.sqrt(model.covariances_.reshape(-1))
    cdf = np.zeros_like(x, dtype=float)
    for w, m, s in zip(weights, means, stds):
        cdf += w * norm.cdf(x, loc=m, scale=s)
    return cdf


# ============================================================
# Main
# ============================================================
def main() -> None:
    rng = np.random.default_rng(seed)

    raw = load_mat_file(MAT_PATH)

    required_keys = ["gap_list", "lc_list", "theta_cpl_matrix", "T_drop_matrix", "T_thru_matrix"]
    for k in required_keys:
        if k not in raw:
            raise KeyError(f"Missing key '{k}' in MAT file. Found keys: {list(raw.keys())}")

    gap_list = squeeze_1d(raw["gap_list"]).astype(float)
    Lc_list = squeeze_1d(raw["lc_list"]).astype(float)

    theta_map = np.array(raw["theta_cpl_matrix"], dtype=float)
    T_drop_map = np.array(raw["T_drop_matrix"], dtype=float)
    T_thru_map = np.array(raw["T_thru_matrix"], dtype=float)

    expected_shape = (len(gap_list), len(Lc_list))
    if theta_map.shape != expected_shape:
        if theta_map.T.shape == expected_shape:
            theta_map = theta_map.T
            T_drop_map = T_drop_map.T
            T_thru_map = T_thru_map.T
        else:
            raise ValueError(
                f"Unexpected theta_cpl_matrix shape {theta_map.shape}, expected {expected_shape} or transpose."
            )

    theta_map = np.array(theta_map, dtype=float)
    T_drop_map = np.array(T_drop_map, dtype=float)
    T_thru_map = np.array(T_thru_map, dtype=float)

    invalid_mask = theta_map < 0
    if np.any(invalid_mask):
        theta_map[invalid_mask] = np.nan

    T_sum_map = T_drop_map + T_thru_map

    print("Loaded golden coupler calibration:")
    print(" gap_list shape       :", gap_list.shape)
    print(" lc_list shape        :", Lc_list.shape)
    print(" theta range          :", float(np.nanmin(theta_map)), float(np.nanmax(theta_map)))
    print(" T_drop range         :", float(np.nanmin(T_drop_map)), float(np.nanmax(T_drop_map)))
    print(" T_thru range         :", float(np.nanmin(T_thru_map)), float(np.nanmax(T_thru_map)))
    print(" T_sum range          :", float(np.nanmin(T_sum_map)), float(np.nanmax(T_sum_map)))

    if np.isnan(theta_map).any():
        fill = np.nanmean(theta_map)
        theta_map_filled = np.where(np.isnan(theta_map), fill, theta_map)
    else:
        theta_map_filled = theta_map.copy()

    interp_theta = RegularGridInterpolator(
        (gap_list, Lc_list),
        theta_map_filled,
        bounds_error=False,
        fill_value=None,
    )
    interp_drop = RegularGridInterpolator(
        (gap_list, Lc_list),
        T_drop_map,
        bounds_error=False,
        fill_value=None,
    )
    interp_thru = RegularGridInterpolator(
        (gap_list, Lc_list),
        T_thru_map,
        bounds_error=False,
        fill_value=None,
    )

    # --------------------------------------------------------
    # Monte Carlo sampling
    # --------------------------------------------------------
    g_samples = rng.normal(g0, sigma_g, n_samples)
    Lc_samples = rng.normal(Lc0, sigma_Lc, n_samples)

    g_samples = np.clip(g_samples, gap_list.min(), gap_list.max())
    Lc_samples = np.clip(Lc_samples, Lc_list.min(), Lc_list.max())

    points = np.column_stack([g_samples, Lc_samples])

    theta_samples = np.clip(interp_theta(points), 0.0, np.pi)
    T_drop_samples = np.clip(interp_drop(points), 0.0, 1.0)
    T_thru_samples = np.clip(interp_thru(points), 0.0, 1.0)
    T_sum_samples = T_drop_samples + T_thru_samples

    # --------------------------------------------------------
    # Fit models
    # --------------------------------------------------------
    theta_gauss_mean = float(np.mean(theta_samples))
    theta_gauss_std = float(np.std(theta_samples))

    gmm_fit = fit_best_gmm_1d(theta_samples, gmm_components)
    best_gmm = gmm_fit["best_model"]

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------
    save_dict = {
        "theta_target": "theta_cpl_rad",
        "source_theta_map": str(MAT_PATH),
        "nominal_geometry": {
            "g0_m": g0,
            "Lc0_m": Lc0,
        },
        "std_geometry": {
            "sigma_g_m": sigma_g,
            "sigma_Lc_m": sigma_Lc,
        },
        "sampling": {
            "n_samples": n_samples,
            "seed": seed,
        },
        "theta_gaussian": {
            "mean": theta_gauss_mean,
            "std": theta_gauss_std,
        },
        "best_model": {
            "n_components": int(gmm_fit["best_k"]),
            "weights": best_gmm.weights_.tolist(),
            "means": best_gmm.means_.ravel().tolist(),
            "stds": np.sqrt(best_gmm.covariances_.reshape(-1)).tolist(),
        },
        "sample_mean": float(np.mean(theta_samples)),
        "sample_std": float(np.std(theta_samples)),
        "sample_min": float(np.min(theta_samples)),
        "sample_max": float(np.max(theta_samples)),
        "AICs": gmm_fit["aic"],
        "BICs": gmm_fit["bic"],
    }

    with open(OUT_DIR / "theta_cpl_prior_fit.json", "w", encoding="utf-8") as f:
        json.dump(save_dict, f, indent=2)

    np.savez(
        OUT_DIR / "theta_cpl_prior_samples.npz",
        g_samples=g_samples,
        Lc_samples=Lc_samples,
        theta_samples=theta_samples,
        T_drop_samples=T_drop_samples,
        T_thru_samples=T_thru_samples,
        T_sum_samples=T_sum_samples,
    )

    # ========================================================
    # Visualization 1: maps
    # ========================================================
    gap_um = gap_list * 1e6
    Lc_um = Lc_list * 1e6

    fig, axes = plt.subplots(1, 4, figsize=(21, 4.8), constrained_layout=True)

    im0 = axes[0].imshow(
        theta_map.T, origin="lower", aspect="auto",
        extent=[gap_um.min(), gap_um.max(), Lc_um.min(), Lc_um.max()]
    )
    axes[0].set_title(r"$\theta_{\mathrm{cpl}}(g,L_c)$")
    axes[0].set_xlabel("Gap (um)")
    axes[0].set_ylabel(r"$L_c$ (um)")
    plt.colorbar(im0, ax=axes[0], label=r"$\theta_{\mathrm{cpl}}$ (rad)")

    im1 = axes[1].imshow(
        T_thru_map.T, origin="lower", aspect="auto",
        extent=[gap_um.min(), gap_um.max(), Lc_um.min(), Lc_um.max()],
        vmin=0.0, vmax=1.0
    )
    axes[1].set_title(r"$T_{\mathrm{thru}}(g,L_c)$")
    axes[1].set_xlabel("Gap (um)")
    axes[1].set_ylabel(r"$L_c$ (um)")
    plt.colorbar(im1, ax=axes[1], label=r"$T_{\mathrm{thru}}$")

    im2 = axes[2].imshow(
        T_drop_map.T, origin="lower", aspect="auto",
        extent=[gap_um.min(), gap_um.max(), Lc_um.min(), Lc_um.max()],
        vmin=0.0, vmax=1.0
    )
    axes[2].set_title(r"$T_{\mathrm{drop}}(g,L_c)$")
    axes[2].set_xlabel("Gap (um)")
    axes[2].set_ylabel(r"$L_c$ (um)")
    plt.colorbar(im2, ax=axes[2], label=r"$T_{\mathrm{drop}}$")

    im3 = axes[3].imshow(
        T_sum_map.T, origin="lower", aspect="auto",
        extent=[gap_um.min(), gap_um.max(), Lc_um.min(), Lc_um.max()]
    )
    axes[3].set_title(r"$T_{\mathrm{thru}}+T_{\mathrm{drop}}$")
    axes[3].set_xlabel("Gap (um)")
    axes[3].set_ylabel(r"$L_c$ (um)")
    plt.colorbar(im3, ax=axes[3], label="Power sum")

    plt.savefig(OUT_DIR / "dc_theta_maps_extended.png", dpi=220, bbox_inches="tight")
    plt.close()

    # ========================================================
    # Visualization 2: nominal line cuts
    # ========================================================
    idx_g0 = int(np.argmin(np.abs(gap_list - g0)))
    idx_Lc0 = int(np.argmin(np.abs(Lc_list - Lc0)))

    theta_vs_Lc = theta_map[idx_g0, :]
    Tthru_vs_Lc = T_thru_map[idx_g0, :]
    Tdrop_vs_Lc = T_drop_map[idx_g0, :]

    theta_vs_g = theta_map[:, idx_Lc0]
    Tthru_vs_g = T_thru_map[:, idx_Lc0]
    Tdrop_vs_g = T_drop_map[:, idx_Lc0]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    axes[0, 0].plot(Lc_um, Tthru_vs_Lc, marker="o", label="T_thru")
    axes[0, 0].plot(Lc_um, Tdrop_vs_Lc, marker="s", label="T_drop")
    axes[0, 0].set_title(rf"Nominal gap cut: $g\approx {gap_list[idx_g0]*1e6:.3f}\,\mu m$")
    axes[0, 0].set_xlabel(r"$L_c$ (um)")
    axes[0, 0].set_ylabel("Transmission")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(Lc_um, theta_vs_Lc, marker="o")
    axes[0, 1].set_title(r"$\theta_{\mathrm{cpl}}(L_c)$ at nominal gap")
    axes[0, 1].set_xlabel(r"$L_c$ (um)")
    axes[0, 1].set_ylabel(r"$\theta_{\mathrm{cpl}}$ (rad)")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(gap_um, Tthru_vs_g, marker="o", label="T_thru")
    axes[1, 0].plot(gap_um, Tdrop_vs_g, marker="s", label="T_drop")
    axes[1, 0].set_title(rf"Nominal $L_c$ cut: $L_c\approx {Lc_list[idx_Lc0]*1e6:.3f}\,\mu m$")
    axes[1, 0].set_xlabel("Gap (um)")
    axes[1, 0].set_ylabel("Transmission")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(gap_um, theta_vs_g, marker="o")
    axes[1, 1].set_title(r"$\theta_{\mathrm{cpl}}(g)$ at nominal $L_c$")
    axes[1, 1].set_xlabel("Gap (um)")
    axes[1, 1].set_ylabel(r"$\theta_{\mathrm{cpl}}$ (rad)")
    axes[1, 1].grid(alpha=0.3)

    plt.savefig(OUT_DIR / "dc_nominal_linecuts.png", dpi=220, bbox_inches="tight")
    plt.close()

    # ========================================================
    # Visualization 3: contour + sensitivities
    # ========================================================
    dg = np.gradient(theta_map, gap_list, axis=0)
    dLc = np.gradient(theta_map, Lc_list, axis=1)

    X, Y = np.meshgrid(gap_um, Lc_um, indexing="ij")

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), constrained_layout=True)

    cs = axes[0].contourf(X, Y, theta_map, levels=20)
    axes[0].set_title(r"Contour of $\theta_{\mathrm{cpl}}(g,L_c)$")
    axes[0].set_xlabel("Gap (um)")
    axes[0].set_ylabel(r"$L_c$ (um)")
    plt.colorbar(cs, ax=axes[0], label=r"$\theta_{\mathrm{cpl}}$ (rad)")

    im1 = axes[1].imshow(
        dg.T, origin="lower", aspect="auto",
        extent=[gap_um.min(), gap_um.max(), Lc_um.min(), Lc_um.max()]
    )
    axes[1].set_title(r"$\partial \theta_{\mathrm{cpl}} / \partial g$")
    axes[1].set_xlabel("Gap (um)")
    axes[1].set_ylabel(r"$L_c$ (um)")
    plt.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(
        dLc.T, origin="lower", aspect="auto",
        extent=[gap_um.min(), gap_um.max(), Lc_um.min(), Lc_um.max()]
    )
    axes[2].set_title(r"$\partial \theta_{\mathrm{cpl}} / \partial L_c$")
    axes[2].set_xlabel("Gap (um)")
    axes[2].set_ylabel(r"$L_c$ (um)")
    plt.colorbar(im2, ax=axes[2])

    plt.savefig(OUT_DIR / "dc_theta_contour_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close()

    # ========================================================
    # Visualization 4: prior distributions
    # ========================================================
    x_grid = np.linspace(theta_samples.min(), theta_samples.max(), 1000)
    pdf_gauss = norm.pdf(x_grid, loc=theta_gauss_mean, scale=theta_gauss_std)
    pdf_gmm = gmm_pdf_1d(best_gmm, x_grid)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)

    axes[0, 0].hist(g_samples * 1e9, bins=n_bins, edgecolor="black", linewidth=0.3)
    axes[0, 0].set_title("Induced prior of gap")
    axes[0, 0].set_xlabel("Gap (nm)")
    axes[0, 0].set_ylabel("Count")

    axes[0, 1].hist(Lc_samples * 1e6, bins=n_bins, edgecolor="black", linewidth=0.3)
    axes[0, 1].set_title(r"Induced prior of $L_c$")
    axes[0, 1].set_xlabel(r"$L_c$ ($\mu$m)")
    axes[0, 1].set_ylabel("Count")

    axes[0, 2].hist(theta_samples, bins=n_bins, density=True, alpha=0.5, edgecolor="black", linewidth=0.3, label="Histogram")
    axes[0, 2].plot(x_grid, pdf_gauss, label="Single Gaussian")
    axes[0, 2].plot(x_grid, pdf_gmm, linestyle="--", label=f"Best GMM (K={gmm_fit['best_k']})")
    axes[0, 2].set_title(r"Induced prior of $\theta_{\mathrm{cpl}}$")
    axes[0, 2].set_xlabel(r"$\theta_{\mathrm{cpl}}$ (rad)")
    axes[0, 2].set_ylabel("Density")
    axes[0, 2].legend()

    axes[1, 0].hist(T_thru_samples, bins=n_bins, edgecolor="black", linewidth=0.3)
    axes[1, 0].set_title(r"Induced prior of $T_{\mathrm{thru}}$")
    axes[1, 0].set_xlabel(r"$T_{\mathrm{thru}}$")
    axes[1, 0].set_ylabel("Count")

    axes[1, 1].hist(T_drop_samples, bins=n_bins, edgecolor="black", linewidth=0.3)
    axes[1, 1].set_title(r"Induced prior of $T_{\mathrm{drop}}$")
    axes[1, 1].set_xlabel(r"$T_{\mathrm{drop}}$")
    axes[1, 1].set_ylabel("Count")

    axes[1, 2].hist(T_sum_samples, bins=n_bins, edgecolor="black", linewidth=0.3)
    axes[1, 2].set_title(r"Induced prior of $T_{\mathrm{thru}}+T_{\mathrm{drop}}$")
    axes[1, 2].set_xlabel("Power sum")
    axes[1, 2].set_ylabel("Count")

    plt.savefig(OUT_DIR / "theta_cpl_prior_distributions_extended.png", dpi=220, bbox_inches="tight")
    plt.close()

    # ========================================================
    # Visualization 5: scatter plots
    # ========================================================
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), constrained_layout=True)

    axes[0].scatter(g_samples[:5000] * 1e9, theta_samples[:5000], s=8, alpha=0.35)
    axes[0].set_xlabel("Gap (nm)")
    axes[0].set_ylabel(r"$\theta_{\mathrm{cpl}}$ (rad)")
    axes[0].set_title(r"$\theta_{\mathrm{cpl}}$ vs gap")

    axes[1].scatter(Lc_samples[:5000] * 1e6, theta_samples[:5000], s=8, alpha=0.35)
    axes[1].set_xlabel(r"$L_c$ ($\mu$m)")
    axes[1].set_ylabel(r"$\theta_{\mathrm{cpl}}$ (rad)")
    axes[1].set_title(r"$\theta_{\mathrm{cpl}}$ vs $L_c$")

    axes[2].scatter(g_samples[:5000] * 1e9, T_drop_samples[:5000], s=8, alpha=0.35)
    axes[2].set_xlabel("Gap (nm)")
    axes[2].set_ylabel(r"$T_{\mathrm{drop}}$")
    axes[2].set_title(r"$T_{\mathrm{drop}}$ vs gap")

    axes[3].scatter(Lc_samples[:5000] * 1e6, T_drop_samples[:5000], s=8, alpha=0.35)
    axes[3].set_xlabel(r"$L_c$ ($\mu$m)")
    axes[3].set_ylabel(r"$T_{\mathrm{drop}}$")
    axes[3].set_title(r"$T_{\mathrm{drop}}$ vs $L_c$")

    plt.savefig(OUT_DIR / "theta_cpl_joint_scatter_extended.png", dpi=220, bbox_inches="tight")
    plt.close()

    # ========================================================
    # Visualization 6: ECDF vs model CDF
    # ========================================================
    xs = np.sort(theta_samples)
    ecdf = np.arange(1, len(xs) + 1) / len(xs)
    cdf_gauss = norm.cdf(xs, loc=theta_gauss_mean, scale=theta_gauss_std)
    cdf_gmm = gmm_cdf_1d(best_gmm, xs)

    plt.figure(figsize=(7, 5))
    plt.plot(xs, ecdf, label="Empirical CDF")
    plt.plot(xs, cdf_gauss, label="Gaussian CDF")
    plt.plot(xs, cdf_gmm, linestyle="--", label=f"GMM CDF (K={gmm_fit['best_k']})")
    plt.xlabel(r"$\theta_{\mathrm{cpl}}$ (rad)")
    plt.ylabel("CDF")
    plt.title(r"ECDF vs fitted model CDF for $\theta_{\mathrm{cpl}}$")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "theta_cpl_ecdf_vs_model_cdf.png", dpi=220, bbox_inches="tight")
    plt.close()

    # ========================================================
    # Visualization 7: Gaussian Q-Q plot
    # ========================================================
    xs = np.sort(theta_samples)
    n = len(xs)
    emp_cdf = (np.arange(1, n + 1) - 0.5) / n

    gauss_cdf = norm.cdf(xs, loc=theta_gauss_mean, scale=theta_gauss_std)
    gmm_cdf = gmm_cdf_1d(best_gmm, xs)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    # Gaussian P-P
    axes[0].scatter(gauss_cdf, emp_cdf, s=8, alpha=0.5)
    axes[0].plot([0, 1], [0, 1], "r--")
    axes[0].set_xlabel("Model CDF")
    axes[0].set_ylabel("Empirical CDF")
    axes[0].set_title(r"Gaussian P-P plot for $\theta_{\mathrm{cpl}}$")
    axes[0].grid(alpha=0.3)

    # GMM P-P
    axes[1].scatter(gmm_cdf, emp_cdf, s=8, alpha=0.5)
    axes[1].plot([0, 1], [0, 1], "r--")
    axes[1].set_xlabel("Model CDF")
    axes[1].set_ylabel("Empirical CDF")
    axes[1].set_title(r"GMM P-P plot for $\theta_{\mathrm{cpl}}$")
    axes[1].grid(alpha=0.3)

    plt.savefig(OUT_DIR / "theta_cpl_pp_plots.png", dpi=220, bbox_inches="tight")
    plt.close()

    # ========================================================
    # Visualization 8: GMM model selection
    # ========================================================
    plt.figure(figsize=(7, 5))
    plt.plot(gmm_fit["component_list"], gmm_fit["bic"], marker="o", label="BIC")
    plt.plot(gmm_fit["component_list"], gmm_fit["aic"], marker="s", label="AIC")
    plt.xlabel("Number of GMM components")
    plt.ylabel("Score")
    plt.title(r"GMM model selection for $\theta_{\mathrm{cpl}}$")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "theta_cpl_gmm_model_selection.png", dpi=220, bbox_inches="tight")
    plt.close()

    print(f"\nSaved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()

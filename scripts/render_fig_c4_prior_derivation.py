"""Render Extended Data Fig.~C4 — fabrication-scale prior derivation.

2×3 panel layout:

  a  varFDTD LUT  θ_cpl(g, L_c)         | b  MZI splitting block: σ_θ=0.095
  c  MZI phase block: Uniform(-π, π)     |
  d  MODE LUT n_eff(w, h) (smoothed)     | e  MRR detuning block: σ_Δλ
  f  MRR tuning block: σ_φrt             |

Panels a–c read MZI artifacts (untouched by the σ_LUT=4.5 prior fix).
Panels d–f read the regenerated MRR npz under
``fabricated_prior/n_eff/`` plus the smoothed LUT in
``neff_mapping_table.npz``.

All numerical labels (σ, μ, BIC) come from the artifacts at render time —
no hard-coded numbers. So the figure stays in lock-step with the prior
pipeline whenever the npz is regenerated.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.interpolate import RegularGridInterpolator

from src.priors.mrr_resonance import (
    fsr_nm_from_nominal,
    lambda_residual_mean_nm,
    lambda_residual_std_nm,
    load_mrr_prior_samples,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FAB_DIR = REPO_ROOT / "fabricated_prior"
FIG_OUT = REPO_ROOT / "z_paper_writing" / "figures" / "fig_c4_prior_derivation"

# MZI artifacts
DC_LUT_MAT = FAB_DIR / "simulation_data" / "dc_theta_calibration_golden_varfdtd.mat"
DC_FIT = FAB_DIR / "dc_theta_cpl_prior_golden" / "theta_cpl_prior_fit.json"
DC_SAMPLES = FAB_DIR / "dc_theta_cpl_prior_golden" / "theta_cpl_prior_samples.npz"
PHI_SAMPLES = FAB_DIR / "mesh_phi_prior" / "mesh_phi_prior_samples.npz"

# MRR artifacts (regenerated under σ_LUT=4.5)
MRR_NPZ = FAB_DIR / "n_eff" / "mrr_prior_samples.npz"
MRR_LUT_NPZ = FAB_DIR / "n_eff" / "neff_mapping_table.npz"
MRR_CONFIG = FAB_DIR / "n_eff" / "mrr_prior_config.json"

# Style — install the unified paper-style preset, then locally tighten the
# label sizes for this six-panel composite (smaller-than-default to fit panels).
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "experiments" / "figures"))
from _paper_style import apply_paper_style  # noqa: E402

apply_paper_style(font_size=9)
mpl.rcParams.update({
    # Six-panel composite -- shrink labels relative to single-panel preset
    "axes.labelsize": 7,
    "axes.titlesize": 8,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "lines.linewidth": 0.8,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
})

PANEL_LABEL_FS = 9


def _panel_label(ax, txt: str) -> None:
    ax.text(-0.18, 1.05, txt, transform=ax.transAxes,
            fontsize=PANEL_LABEL_FS, fontweight="bold", ha="left", va="bottom")


def _panel_caption(ax, txt: str) -> None:
    """Panel descriptive caption — sits as inset above each axes (not a
    formal title, since the LaTeX figure caption supplies the title)."""
    ax.text(0.5, 1.02, txt, transform=ax.transAxes,
            fontsize=mpl.rcParams['axes.titlesize'],
            ha="center", va="bottom")


def _draw_ellipses(ax, x0, y0, sx, sy, color="white") -> None:
    for k in (1, 2):
        ax.add_patch(Ellipse(
            (x0, y0), 2 * k * sx, 2 * k * sy,
            fill=False, edgecolor=color, linewidth=0.8, alpha=0.9,
        ))


def render_panel_a(ax) -> None:
    with h5py.File(DC_LUT_MAT, "r") as f:
        gap = np.squeeze(np.array(f["gap_list"]))
        lc = np.squeeze(np.array(f["lc_list"]))
        theta_lut = np.array(f["theta_cpl_matrix"])
    if theta_lut.shape != (len(gap), len(lc)):
        if theta_lut.T.shape == (len(gap), len(lc)):
            theta_lut = theta_lut.T
    fit = json.load(open(DC_FIT))
    g0_nm = fit["nominal_geometry"]["g0_m"] * 1e9
    Lc0_um = fit["nominal_geometry"]["Lc0_m"] * 1e6
    sg_nm = fit["std_geometry"]["sigma_g_m"] * 1e9
    sLc_um = fit["std_geometry"]["sigma_Lc_m"] * 1e6

    samples = np.load(DC_SAMPLES)
    g_s = samples["g_samples"] * 1e9
    Lc_s = samples["Lc_samples"] * 1e6

    g_nm = gap * 1e9
    lc_um = lc * 1e6
    im = ax.imshow(
        theta_lut.T, origin="lower", aspect="auto",
        extent=[g_nm.min(), g_nm.max(), lc_um.min(), lc_um.max()],
        cmap="viridis", interpolation="bilinear",
    )
    sub = np.random.default_rng(0).choice(len(g_s), size=1500, replace=False)
    ax.scatter(g_s[sub], Lc_s[sub], s=0.5, c="white", alpha=0.4, linewidths=0)
    _draw_ellipses(ax, g0_nm, Lc0_um, sg_nm, sLc_um)
    ax.scatter([g0_nm], [Lc0_um], s=12, facecolors="white",
               edgecolors="black", linewidths=0.5, zorder=5)
    # Crop to a tolerance-scale window so the MC cloud fills the panel.
    pad_g, pad_Lc = 50, 1.5
    ax.set_xlim(max(g_nm.min(), g0_nm - pad_g), min(g_nm.max(), g0_nm + pad_g))
    ax.set_ylim(max(lc_um.min(), Lc0_um - pad_Lc), min(lc_um.max(), Lc0_um + pad_Lc))
    ax.set_xlabel("Coupler gap g (nm)")
    ax.set_ylabel(r"Coupler length $L_c$ (µm)")
    _panel_caption(ax, r"varFDTD LUT $\theta_{cpl}(g, L_c)$")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"$\theta_{cpl}$ (rad)", fontsize=6)
    cb.ax.tick_params(labelsize=5)


def render_panel_b(ax) -> None:
    samples = np.load(DC_SAMPLES)
    theta = samples["theta_samples"]
    fit = json.load(open(DC_FIT))
    mu = fit["theta_gaussian"]["mean"]
    sg = fit["theta_gaussian"]["std"]
    ax.hist(theta, bins=60, density=True, color="#56B4E9",
            edgecolor="black", linewidth=0.2, alpha=0.85)
    x = np.linspace(theta.min(), theta.max(), 400)
    g = np.exp(-0.5 * ((x - mu) / sg) ** 2) / (sg * math.sqrt(2 * math.pi))
    ax.plot(x, g, color="#D55E00", linewidth=1.0,
            label=fr"$\mathcal{{N}}({mu:.2f}, {sg:.3f}^2)$")
    ax.set_xlabel(r"$\theta$ sample (rad)")
    ax.set_ylabel("Density")
    _panel_caption(ax, fr"MZI splitting block: $\sigma_\theta = {sg:.3f}$ rad")
    ax.legend(loc="upper left", frameon=False)


def render_panel_c(ax) -> None:
    samples = np.load(PHI_SAMPLES)
    phi_w = samples["phi_dev_wrapped"]
    sg = math.pi / math.sqrt(3.0)
    ax.hist(phi_w, bins=60, density=True, color="#56B4E9",
            edgecolor="black", linewidth=0.2, alpha=0.85)
    ax.axhline(1.0 / (2 * math.pi), color="#D55E00", linewidth=1.0,
               label=r"Uniform$(-\pi, \pi)$")
    ax.set_xlabel(r"Wrapped phase $\varphi$ (rad)")
    ax.set_ylabel("Density")
    _panel_caption(ax, fr"MZI phase block: $\sigma_\varphi = \pi/\sqrt{{3}} \approx {sg:.2f}$ rad")
    ax.set_xticks([-math.pi, -math.pi/2, 0, math.pi/2, math.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    ax.legend(loc="lower left", frameon=False)


def render_panel_d(ax) -> None:
    nm = np.load(MRR_LUT_NPZ)
    width_list = nm["width_list"]
    height_list = nm["height_list"]
    neff_smooth = nm["neff_map_smoothed"]
    cfg = json.load(open(MRR_CONFIG))
    w0_nm = cfg["nominal_geometry"]["w0_m"] * 1e9
    h0_nm = cfg["nominal_geometry"]["h0_m"] * 1e9
    sw_nm = cfg["geometric_prior_std"]["sigma_w_m"] * 1e9
    sh_nm = cfg["geometric_prior_std"]["sigma_h_m"] * 1e9
    sigma_lut = cfg["lut_smoothing"]["sigma_cells"]

    s = load_mrr_prior_samples(MRR_NPZ)
    w_nm = s["width_m"] * 1e9
    h_nm = s["height_m"] * 1e9

    W_nm = width_list * 1e9
    H_nm = height_list * 1e9
    im = ax.imshow(
        neff_smooth.T, origin="lower", aspect="auto",
        extent=[W_nm.min(), W_nm.max(), H_nm.min(), H_nm.max()],
        cmap="magma", interpolation="bilinear",
    )
    sub = np.random.default_rng(0).choice(len(w_nm), size=1500, replace=False)
    ax.scatter(w_nm[sub], h_nm[sub], s=0.5, c="white", alpha=0.4, linewidths=0)
    _draw_ellipses(ax, w0_nm, h0_nm, sw_nm, sh_nm)
    ax.scatter([w0_nm], [h0_nm], s=12, facecolors="white",
               edgecolors="black", linewidths=0.5, zorder=5)
    # Crop view to a tolerance-scale window so MC cloud fills the panel.
    pad_w, pad_h = 10, 5
    ax.set_xlim(w0_nm - pad_w, w0_nm + pad_w)
    ax.set_ylim(h0_nm - pad_h, h0_nm + pad_h)
    ax.set_xlabel("Waveguide width w (nm)")
    ax.set_ylabel("Waveguide height h (nm)")
    _panel_caption(ax, fr"MODE LUT $n_{{\mathrm{{eff}}}}(w,h)$ (smoothed, $\sigma_{{\mathrm{{LUT}}}}={sigma_lut:.1f}$)")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"$n_{\mathrm{eff}}$", fontsize=6)
    cb.ax.tick_params(labelsize=5)


def render_panel_e(ax) -> None:
    s = load_mrr_prior_samples(MRR_NPZ)
    fsr = fsr_nm_from_nominal(lambda_c_nm=1550.0, n_g=2.1, radius_m=3.1153e-6)
    delta_nm = s["delta_lambda_m"] * 1e9
    half = 0.5 * fsr
    folded = (delta_nm + half) % fsr - half
    mu = lambda_residual_mean_nm(s, fsr_nm=fsr)
    sg = lambda_residual_std_nm(s, fsr_nm=fsr)
    ax.hist(folded, bins=60, density=True, color="#56B4E9",
            edgecolor="black", linewidth=0.2, alpha=0.85,
            range=(-half, half))
    x = np.linspace(-half, half, 400)
    g = np.exp(-0.5 * ((x - mu) / sg) ** 2) / (sg * math.sqrt(2 * math.pi))
    ax.plot(x, g, color="#D55E00", linewidth=1.0,
            label=fr"$\mathcal{{N}}({mu:.2f}, {sg:.2f}^2)$ nm")
    ax.set_xlim(-half, half)
    ax.set_xlabel(r"Detuning $\Delta\lambda = \lambda_L - \lambda_{\mathrm{res}}$ (nm)")
    ax.set_ylabel("Density")
    _panel_caption(ax, fr"MRR detuning block: $\sigma_{{\Delta\lambda}} \approx {sg:.1f}$ nm  (FSR$\,\approx\,${fsr:.1f} nm)")
    ax.legend(loc="upper left", frameon=False)


def render_panel_f(ax) -> None:
    s = load_mrr_prior_samples(MRR_NPZ)
    phi = s["phi_rad"]
    nm = np.load(MRR_LUT_NPZ)
    width_list = nm["width_list"]
    height_list = nm["height_list"]
    neff_smooth = nm["neff_map_smoothed"]
    cfg = json.load(open(MRR_CONFIG))
    w0 = cfg["nominal_geometry"]["w0_m"]
    h0 = cfg["nominal_geometry"]["h0_m"]
    R0 = cfg["nominal_geometry"]["R0_m"]
    lam_L = cfg["wavelengths"]["lambdaL_m"]
    interp = RegularGridInterpolator((width_list, height_list), neff_smooth)
    neff0 = float(interp([[w0, h0]])[0])
    phi0 = 4 * math.pi ** 2 * R0 * neff0 / lam_L
    dev = phi - phi0
    mu = float(np.mean(dev))
    sg = float(np.std(dev, ddof=1))
    rng = max(abs(dev.min()), abs(dev.max()))
    ax.hist(dev, bins=60, density=True, color="#56B4E9",
            edgecolor="black", linewidth=0.2, alpha=0.85,
            range=(-rng, rng))
    x = np.linspace(-rng, rng, 400)
    g = np.exp(-0.5 * ((x - mu) / sg) ** 2) / (sg * math.sqrt(2 * math.pi))
    ax.plot(x, g, color="#D55E00", linewidth=1.0,
            label=fr"$\mathcal{{N}}({mu:.2f}, {sg:.2f}^2)$ rad")
    ax.set_xlabel(r"Round-trip phase deviation $\varphi_{\mathrm{rt}} - \varphi_{\mathrm{rt},0}$ (rad)")
    ax.set_ylabel("Density")
    _panel_caption(ax, fr"MRR tuning block: $\sigma_{{\varphi_{{\mathrm{{rt}}}}}} \approx {sg:.2f}$ rad")
    ax.legend(loc="upper left", frameon=False)


def main() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8))
    render_panel_a(axes[0, 0]); _panel_label(axes[0, 0], "a")
    render_panel_b(axes[0, 1]); _panel_label(axes[0, 1], "b")
    render_panel_c(axes[0, 2]); _panel_label(axes[0, 2], "c")
    render_panel_d(axes[1, 0]); _panel_label(axes[1, 0], "d")
    render_panel_e(axes[1, 1]); _panel_label(axes[1, 1], "e")
    render_panel_f(axes[1, 2]); _panel_label(axes[1, 2], "f")

    # Two row-banner labels — one for each device-class row, placed between
    # the rows so each banner sits directly ABOVE its row of panels and
    # cannot be misread as a single figure-spanning suptitle.
    fig.subplots_adjust(top=0.92, bottom=0.07, left=0.05, right=0.985,
                        wspace=0.30, hspace=0.55)
    fig.text(0.5, 0.965,
             "MZI mesh — Clements / Reck  (control parameters: θ, φ)",
             ha="center", va="center", fontsize=10, fontweight="bold")
    fig.text(0.5, 0.495,
             "MRR crossbar — PIN mesh  (control parameter: ring detuning)",
             ha="center", va="center", fontsize=10, fontweight="bold")

    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(FIG_OUT) + ".pdf", bbox_inches="tight")
    fig.savefig(str(FIG_OUT) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_OUT}.pdf and .png")


if __name__ == "__main__":
    main()

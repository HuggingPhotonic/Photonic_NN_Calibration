"""Render Fig.~\\ref{fig:vi_ieks_diagnostic} for the main paper Methods.

Two-panel figure showing when to use VI vs IEKS:

Panel a: cos^2(θ/2) with linear-tangent at θ_ref = π/2; three drift sizes
         shown as colored dots on the true curve, illustrating how the linear
         approximation diverges from the true curve as |Δθ| grows.

Panel b: nonlinearity ratio ρ_nonlin(σ) — Monte-Carlo computed for
         cos^2(θ/2) under Δθ ~ N(0, σ^2) and θ_ref ~ Uniform[0, π].  Three
         regimes (VI / transition / IEKS) are shaded at the ρ ≤ 0.3 / 0.5
         thresholds stated in Methods.  Experiment markers:
            - §2.4 stability sweep (Brownian, σ_step ∈ {0.005..0.080}/win)
            - §2.5 PIN motion-gen (AR(1), ε=20) anchored at measured 0.68

Layout rules:
- "a" / "b" panel labels are placed in the upper-left corner using
  transAxes coords (outside the plot region), never overlapping curves.
- All annotation text is placed off the curve with explicit leader lines.
- Drift-size markers in panel a get a small legend in the corner (no inline
  x-axis labels that could overlap each other).
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ---- Colors --------------------------------------------------------------
FAB_BLUE = "#0072B2"
NO_RED   = "#D55E00"
WARN_ORG = "#E69F00"
GOOD_GRN = "#009E73"
GREY     = "#6F6F6F"

# ---- rcParams ------------------------------------------------------------
plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.sans-serif":  ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":        9,
    "axes.linewidth":   0.6,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})


# ---- Panel B helper: Monte-Carlo ρ_nonlin -------------------------------
def rho_nonlin_mc(sigma, n_samples=40000, rng=None):
    """ρ_nonlin = E[|residual|] / E[|Δf|] for f(θ) = cos^2(θ/2) under
    Δθ ~ N(0, σ^2) and θ_ref ~ Uniform[0, π]. Matches Methods Eq.~\\ref{eq:rho-nonlin}.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    theta_ref = rng.uniform(0, np.pi, n_samples)
    dtheta    = rng.normal(0, sigma, n_samples)
    f_true    = np.cos((theta_ref + dtheta) / 2)**2
    f_ref     = np.cos(theta_ref / 2)**2
    f_prime   = -np.sin(theta_ref) / 2
    f_lin     = f_ref + f_prime * dtheta
    num = np.abs(f_true - f_lin).mean()
    den = np.abs(f_true - f_ref).mean()
    return num / den


def solve_sigma_for_rho(target_rho, sigma_grid):
    rhos = np.array([rho_nonlin_mc(s) for s in sigma_grid])
    i = int(np.argmin(np.abs(rhos - target_rho)))
    return sigma_grid[i], rhos


# =========================================================================
# Build the figure
# =========================================================================
fig = plt.figure(figsize=(9.0, 3.7), dpi=300)
gs  = fig.add_gridspec(
    1, 2,
    width_ratios=[1.25, 1.0],
    wspace=0.30,
    left=0.075, right=0.98, top=0.86, bottom=0.16,
)
ax_a = fig.add_subplot(gs[0])
ax_b = fig.add_subplot(gs[1])

# ---- Panel a -----------------------------------------------------------
THETA_REF = np.pi / 2
f_ref     = np.cos(THETA_REF / 2)**2
f_prime   = -np.sin(THETA_REF) / 2

theta = np.linspace(-0.3, np.pi + 1.6, 400)
f_true = np.cos(theta / 2)**2
f_lin  = f_ref + f_prime * (theta - THETA_REF)

ax_a.plot(theta, f_true, color=FAB_BLUE, lw=2.0, label=r"$f(\theta)=\cos^2(\theta/2)$")
ax_a.plot(theta, f_lin, color=NO_RED, lw=1.4, ls="--",
          label=r"linear approx at $\theta_\mathrm{ref}=\pi/2$")
ax_a.scatter([THETA_REF], [f_ref], s=30, color="k", zorder=5)

# Three drift example points — colored dots ON the true curve
drift_cases = [
    (0.30, r"small  $|\Delta\theta|=0.3$",     GOOD_GRN),
    (1.00, r"moderate  $|\Delta\theta|=1.0$",  WARN_ORG),
    (1.80, r"large  $|\Delta\theta|=1.8$",     NO_RED),
]
case_handles = []
for dtheta, lbl, color in drift_cases:
    th = THETA_REF + dtheta
    yt = np.cos(th / 2)**2
    yl = f_ref + f_prime * dtheta
    pt = ax_a.scatter([th], [yt], s=44, color=color, zorder=6,
                      edgecolor="k", lw=0.5, label=lbl)
    case_handles.append(pt)
    # vertical bridge in same color (between linear approx and true value)
    ax_a.plot([th, th], [yl, yt], color=color, lw=1.0, alpha=0.55)

# Mark θ_ref with a small label, away from the curve
ax_a.annotate(r"$\theta_\mathrm{ref}=\pi/2$",
              xy=(THETA_REF, f_ref), xytext=(THETA_REF - 0.25, 0.74),
              fontsize=9, color="k",
              arrowprops=dict(arrowstyle="-", color="k", lw=0.4,
                              shrinkA=0, shrinkB=2))

# Legend in the upper-right (combines curve + linear + three drift markers)
ax_a.legend(loc="upper right", frameon=False, fontsize=8.0,
            handletextpad=0.5, borderpad=0.3)

ax_a.set_xlim(-0.3, np.pi + 1.7)
ax_a.set_ylim(-0.08, 1.18)
ax_a.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2])
ax_a.set_xticklabels(["$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
ax_a.set_xlabel(r"phase parameter $\theta$ (rad)", fontsize=9.5)
ax_a.set_ylabel(r"$\cos^2(\theta/2)$", fontsize=9.5)
ax_a.set_title("Linearization breaks down as drift increases",
               fontsize=10, weight="semibold", pad=6)

# "a" panel label — OUTSIDE plot in transAxes top-left
ax_a.text(-0.13, 1.06, "a", fontsize=13, weight="bold",
          transform=ax_a.transAxes, ha="left", va="bottom")

# ---- Panel b -----------------------------------------------------------
sigma_grid = np.linspace(0.005, 2.6, 130)
rho_master = np.random.default_rng(42)
rhos = np.array([rho_nonlin_mc(s, rng=rho_master) for s in sigma_grid])

# Shaded regimes (very pale so curve and dots stand out)
ax_b.axhspan(0.00, 0.30, color=GOOD_GRN, alpha=0.10, zorder=-3)
ax_b.axhspan(0.30, 0.50, color=WARN_ORG, alpha=0.10, zorder=-3)
ax_b.axhspan(0.50, 1.00, color=NO_RED,   alpha=0.10, zorder=-3)

# Dashed threshold lines
ax_b.axhline(0.30, color=GREY, lw=0.6, ls=":")
ax_b.axhline(0.50, color=GREY, lw=0.6, ls=":")

# The curve itself
ax_b.plot(sigma_grid, rhos, color=FAB_BLUE, lw=2.2, zorder=3)

# Zone labels — pushed FAR right, outside the cluttered curve region
ax_b.text(2.50, 0.13, "VI",         fontsize=10, weight="semibold",
          color=GOOD_GRN, ha="right", va="center")
ax_b.text(2.50, 0.40, "transition", fontsize=9, style="italic",
          color=WARN_ORG, ha="right", va="center")
ax_b.text(2.50, 0.78, "IEKS",       fontsize=10, weight="semibold",
          color=NO_RED, ha="right", va="center")

# Experiment markers --------------------------------------------------
sigma_eps20, _ = solve_sigma_for_rho(0.68, sigma_grid)
sw_sigma_steps = [0.005, 0.010, 0.020, 0.040, 0.080]   # rad/win
sw_sigmas      = [s * np.sqrt(50) for s in sw_sigma_steps]
sw_rhos        = [float(np.interp(s, sigma_grid, rhos)) for s in sw_sigmas]

# §2.4 stability-sweep cluster
ax_b.scatter(sw_sigmas, sw_rhos, s=34, marker="s",
             color=FAB_BLUE, edgecolor="white", lw=0.5, zorder=5)

# §2.5 anchor — large red diamond
ax_b.scatter([sigma_eps20], [0.68], s=95, marker="D",
             color=NO_RED, edgecolor="k", lw=0.9, zorder=6)

# §2.4 sweep label — placed in lower-RIGHT VI zone, away from curve
ax_b.annotate(
    r"§2.4 stability sweep" "\n" r"$\sigma_{\rm step}\!\in\![0.005,0.080]$",
    xy=(sw_sigmas[-1], sw_rhos[-1]),
    xytext=(1.05, 0.04),
    fontsize=8, color=FAB_BLUE, ha="left", va="bottom",
    arrowprops=dict(arrowstyle="->", color=FAB_BLUE, lw=0.5,
                    shrinkA=2, shrinkB=2, alpha=0.7),
)

# §2.3 baseline label — point to the σ_step=0.020 dot, label up-left
i_base = sw_sigma_steps.index(0.020)
ax_b.annotate(
    r"§2.3 baseline",
    xy=(sw_sigmas[i_base], sw_rhos[i_base]),
    xytext=(0.05, 0.27),
    fontsize=8, color=FAB_BLUE, ha="left", va="top",
    arrowprops=dict(arrowstyle="->", color=FAB_BLUE, lw=0.5,
                    shrinkA=2, shrinkB=2, alpha=0.7),
)

# §2.5 anchor label — upper-left, arrow points down-right to diamond
ax_b.annotate(
    r"§2.5 $\varepsilon{=}20$" "\n" r"(measured anchor)",
    xy=(sigma_eps20, 0.68),
    xytext=(0.18, 0.88),
    fontsize=8.5, color=NO_RED, weight="semibold", ha="left", va="top",
    arrowprops=dict(arrowstyle="->", color=NO_RED, lw=0.6,
                    shrinkA=2, shrinkB=2),
)

ax_b.set_xlim(0, 2.65)
ax_b.set_ylim(-0.03, 1.02)
ax_b.set_xlabel(r"cumulative drift $\sigma$ (rad)", fontsize=9.5)
ax_b.set_ylabel(r"nonlinearity ratio $\rho_\mathrm{nonlin}$", fontsize=9.5)
ax_b.set_title("VI vs IEKS regime diagnostic",
               fontsize=10, weight="semibold", pad=6)
ax_b.tick_params(labelsize=8.5)

# "b" panel label — OUTSIDE plot in transAxes top-left
ax_b.text(-0.14, 1.06, "b", fontsize=13, weight="bold",
          transform=ax_b.transAxes, ha="left", va="bottom")

# ---- Save --------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "z_paper_writing" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
pdf_path = OUT_DIR / "vi_ieks_diagnostic.pdf"
png_path = OUT_DIR / "vi_ieks_diagnostic.png"

plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
plt.savefig(png_path, bbox_inches="tight", pad_inches=0.06, dpi=220)
print(f"saved {pdf_path}")
print(f"saved {png_path}")
print(f"σ for §2.5 ε=20 anchor (ρ=0.68): {sigma_eps20:.3f} rad")
print(f"§2.3 baseline σ_cum = {0.02*np.sqrt(50):.3f} rad → ρ ≈ "
      f"{sw_rhos[i_base]:.3f}")
print(f"§2.4 σ_step=0.080 σ_cum = {0.080*np.sqrt(50):.3f} rad → ρ ≈ "
      f"{sw_rhos[-1]:.3f}")

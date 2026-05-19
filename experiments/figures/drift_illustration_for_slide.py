"""Illustrative figure for talk slide 2.2 (Drift dynamics).

Three panels arranged 2x2 (left column stacked top/bottom, right column full
height for the autocorrelation):

  Top-left:    slow AR(1) trajectories (rho_theta = 0.9917, splitting block).
               3 seeds; visibly low-frequency wandering across windows.
  Bottom-left: fast AR(1) trajectories (rho_phi   = 0.9048, phase block).
               3 seeds; high-frequency oscillation, mean-reverts each window.
  Right:       autocorrelation rho^k vs lag k for both rho values, with the
               1/e memory timescale tau = -1/ln rho marked.

Both left panels share the same y-axis range and the stationary +/- 1 sigma
band, so the visual contrast comes only from the decay parameter rho.

The two rho values are anchored to published silicon-photonic phase-shift
correlation-time measurements (Milanizadeh+ 2019, Cheng+ 2020); see paper
Methods Section 2.5.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---- Colors (matching talk.tex palette) ---------------------------------
FAB_BLUE = "#0072B2"   # slow theta block (FABblue)
NO_RED   = "#D55E00"   # fast phi block   (NOred)
GREY     = "#6F6F6F"

# ---- Parameters (paper-anchored) ----------------------------------------
RHO_THETA = 0.9917
RHO_PHI   = 0.9048
N_WINDOWS = 50
N_SEEDS   = 3        # 3 trajectories per panel
SIGMA     = 1.0


def simulate(rho, n_windows, n_seeds, sigma, seed):
    """Stationary AR(1): Var[delta_w] == sigma^2 for all w."""
    rng = np.random.default_rng(seed)
    innovations = rng.standard_normal((n_seeds, n_windows))
    delta = np.zeros((n_seeds, n_windows + 1))
    delta[:, 0] = sigma * rng.standard_normal(n_seeds)
    q_std = sigma * np.sqrt(1.0 - rho**2)
    for w in range(n_windows):
        delta[:, w + 1] = rho * delta[:, w] + q_std * innovations[:, w]
    return delta


delta_theta = simulate(RHO_THETA, N_WINDOWS, N_SEEDS, SIGMA, seed=11)
delta_phi   = simulate(RHO_PHI,   N_WINDOWS, N_SEEDS, SIGMA, seed=11)

# ---- Figure layout ------------------------------------------------------
plt.rcParams.update({
    "font.family":     "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":       9,
    "axes.linewidth":  0.6,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})

fig = plt.figure(figsize=(8.5, 3.6), dpi=300)
gs  = fig.add_gridspec(
    2, 2,
    width_ratios=[1.45, 1.0],
    height_ratios=[1, 1],
    hspace=0.55, wspace=0.32,
    left=0.07, right=0.985, top=0.93, bottom=0.13,
)
ax_slow = fig.add_subplot(gs[0, 0])
ax_fast = fig.add_subplot(gs[1, 0])
ax_acf  = fig.add_subplot(gs[:, 1])

windows = np.arange(N_WINDOWS + 1)
y_range = (-2.8, 2.8)


def draw_trajectory_panel(ax, traj, color, label, character, sigma):
    """Plot N_SEEDS trajectories on `ax`, with stationary +/- 1 sigma band.

    `label`     = top-left tag (one line, e.g. 'rho_theta = 0.9917 (slow)')
    `character` = bottom-right caption (one line, e.g. 'slow drift')
    """
    # +/- 1 sigma band
    ax.axhspan(-sigma, sigma, color=GREY, alpha=0.10, zorder=-10)
    ax.axhline(0, color=GREY, lw=0.5, alpha=0.6)
    # trajectories
    for s in range(traj.shape[0]):
        alpha = 0.95 if s == 0 else 0.55
        lw    = 1.8  if s == 0 else 1.1
        ax.plot(windows, traj[s], color=color, alpha=alpha, lw=lw)
    # cosmetics
    ax.set_xlim(0, N_WINDOWS)
    ax.set_ylim(*y_range)
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.tick_params(axis="both", labelsize=8.5)
    ax.set_ylabel(r"$\delta_w$  ($\sigma$)", fontsize=9.5)
    # top-left: rho value + block descriptor (single line, white bbox so text
    # stays readable over any trajectory crossing it)
    bbox = dict(boxstyle="round,pad=0.22", facecolor="white",
                edgecolor="none", alpha=0.9)
    ax.text(0.015, 0.93, label, transform=ax.transAxes,
            fontsize=9.5, color=color, weight="semibold",
            va="top", ha="left", bbox=bbox)
    # bottom-right: one-word/phrase character of trajectory
    ax.text(0.985, 0.07, character, transform=ax.transAxes,
            fontsize=9, color=color, style="italic",
            va="bottom", ha="right", bbox=bbox)


# Top: slow theta block
draw_trajectory_panel(
    ax_slow, delta_theta, FAB_BLUE,
    rf"$\rho_\theta = {RHO_THETA:.4f}$  (slow, splitting block)",
    "slow drift, persistent excursions",
    SIGMA,
)
ax_slow.tick_params(labelbottom=False)  # x-tick labels only on bottom panel

# Bottom: fast phi block
draw_trajectory_panel(
    ax_fast, delta_phi, NO_RED,
    rf"$\rho_\varphi = {RHO_PHI:.4f}$  (fast, phase block)",
    "high-frequency, mean-reverts each window",
    SIGMA,
)
ax_fast.set_xlabel("deployment window $w$", fontsize=9.5)

# Single shared title for the left column
fig.text(0.34, 0.97, "Same noise structure, two decay rates",
         ha="center", fontsize=10.5, weight="semibold")
# stationary band note placed just below shared title (out of axes)
fig.text(0.34, 0.935, r"(grey band = stationary $\pm 1\sigma$)",
         ha="center", fontsize=8, color=GREY, style="italic")


# ---- Right panel: autocorrelation --------------------------------------
lags      = np.arange(0, N_WINDOWS + 1)
acf_theta = RHO_THETA ** lags
acf_phi   = RHO_PHI   ** lags

ax_acf.plot(lags, acf_theta, color=FAB_BLUE, lw=2.4,
            label=rf"$\rho_\theta^{{\,k}}$")
ax_acf.plot(lags, acf_phi,   color=NO_RED,   lw=2.4,
            label=rf"$\rho_\varphi^{{\,k}}$")

ax_acf.axhline(1 / np.e, color=GREY, ls="--", lw=0.6, alpha=0.7)
ax_acf.text(N_WINDOWS - 0.5, 1 / np.e + 0.025, "$1/e$",
            color=GREY, fontsize=8.5, ha="right")

tau_theta = -1.0 / np.log(RHO_THETA)
tau_phi   = -1.0 / np.log(RHO_PHI)

ax_acf.axvline(tau_phi, color=NO_RED, ls=":", lw=0.9, alpha=0.7)
ax_acf.annotate(rf"$\tau_\varphi \approx {tau_phi:.0f}$ windows",
                xy=(tau_phi, 1 / np.e),
                xytext=(tau_phi + 3, 0.55),
                color=NO_RED, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=NO_RED, lw=0.6))

ax_acf.annotate(rf"$\tau_\theta \approx {tau_theta:.0f}$ windows" + "\n(off-plot)",
                xy=(N_WINDOWS - 1, RHO_THETA**(N_WINDOWS - 1)),
                xytext=(20, 0.86),
                color=FAB_BLUE, fontsize=9)

ax_acf.set_xlabel("lag $k$  (windows)", fontsize=9.5)
ax_acf.set_ylabel(r"autocorrelation $\rho^{\,k}$", fontsize=9.5)
ax_acf.set_title(r"Memory $\tau = -1/\ln\rho$",
                 fontsize=10.5, weight="semibold", pad=4)
ax_acf.set_xlim(0, N_WINDOWS)
ax_acf.set_ylim(-0.02, 1.04)
ax_acf.tick_params(axis="both", labelsize=8.5)
ax_acf.legend(loc="upper right", frameon=False, fontsize=10)

# ---- Save ---------------------------------------------------------------
output_dir = Path("/Users/fans/code/.claude/worktrees/clean-methodology"
                  "/z_paper_writing/talk/figures_pptx")
output_dir.mkdir(parents=True, exist_ok=True)
pdf_path = output_dir / "drift_illustration.pdf"
png_path = output_dir / "drift_illustration.png"
plt.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
plt.savefig(png_path, bbox_inches="tight", pad_inches=0.05, dpi=200)
print(f"Saved {pdf_path}")
print(f"       {png_path}")
print(f"Tau_theta = {tau_theta:.1f} windows, Tau_phi = {tau_phi:.1f} windows")

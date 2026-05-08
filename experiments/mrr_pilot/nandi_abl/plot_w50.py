"""Extended plots including w=50 factorial (2 trans × 3 σ at w=50).

Fig E — σ-sweep at w=50 (PHY vs FROZ bar)
Fig F — horizon 30→50 degradation (PHY vs FROZ by σ)
Fig G — full trajectory 6-panel: cal vs window for all (trans, σ) at w=50
Fig H — Δ vs σ at both w=30 and w=50 (twin panels)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("outputs/mrr_nandi_abl_remote")
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

W50_GRID = {
    ("PHY",  0.030): "D1_phy_w50_s030",
    ("PHY",  0.050): "D2_phy_w50_s050",
    ("PHY",  0.080): "D3_phy_w50_s080",
    ("FROZ", 0.030): "D4_froz_w50_s030",
    ("FROZ", 0.050): "D5_froz_w50_s050",
    ("FROZ", 0.080): "D6_froz_w50_s080",
}
W30_GRID = {
    ("PHY",  0.030): "C5_phy_w30_s030",
    ("PHY",  0.050): "C2_phy_w30_s050",
    ("PHY",  0.080): "C6_phy_w30_s080",
    ("FROZ", 0.050): "C3_froz_w30_s050",
}
SIGMAS = [0.030, 0.050, 0.080]
TRANS_COLOR = {"PHY": "#1f77b4", "FROZ": "#d62728"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.labelsize": 11, "axes.titlesize": 12,
    "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": True, "grid.alpha": 0.3,
    "savefig.dpi": 150, "savefig.bbox": "tight",
})

def load_cond(cond_id):
    files = sorted((ROOT / cond_id).glob("seed_*.json"))
    return [json.loads(f.read_text()) for f in files]

def cal_matrix(jsons, mode="fabrication_scale"):
    return np.array([[r["acc_cal"] for r in j[f"mode_{mode}"]] for j in jsons])

def unc_matrix(jsons, mode="fabrication_scale"):
    return np.array([[r["acc_true"] for r in j[f"mode_{mode}"]] for j in jsons])

def raw_matrix(jsons):
    return np.array([j["acc_raw_per_window"] for j in jsons])

def oracle(jsons): return float(jsons[0]["oracle_acc"])

# ── Fig E — σ-sweep w=50 (PHY vs FROZ) ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.5, 4.2))
x = np.arange(len(SIGMAS))
width = 0.38
for i, trans in enumerate(("PHY", "FROZ")):
    means, stds = [], []
    for sig in SIGMAS:
        js = load_cond(W50_GRID[(trans, sig)])
        cal = cal_matrix(js)
        means.append(cal.mean())
        stds.append(cal.mean(axis=1).std())
    ax.bar(x + (i - 0.5) * width, means, width, yerr=stds, capsize=3,
           label=trans, color=TRANS_COLOR[trans], alpha=0.9)
ax.set_xticks(x); ax.set_xticklabels([f"σ={s}" for s in SIGMAS])
ax.axhline(0.80, color="grey", ls="-.", lw=0.8, alpha=0.6, label="target 0.80")
ax.axhline(oracle(load_cond("D2_phy_w50_s050")), color="k", ls=":", lw=0.9, label="oracle")
ax.set_xlabel("drift σ_step (rad)")
ax.set_ylabel("mean accuracy (committed + window-cal)")
ax.set_title("Fig E · w=50 · PHY vs FROZ across σ (commit-chain + window-cal)")
ax.set_ylim(0.35, 0.96)
ax.legend(loc="upper right")
fig.savefig(FIG_DIR / "E_w50_phy_vs_froz_sigma.png")
fig.savefig(FIG_DIR / "E_w50_phy_vs_froz_sigma.pdf")
plt.close(fig)

# ── Fig F — horizon 30→50 degradation ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.5, 4.2))
x = np.arange(len(SIGMAS))
width = 0.2

def bar_for(trans, horizon, grid, xoffset, color, hatch=None, label=None):
    means, stds = [], []
    for sig in SIGMAS:
        key = (trans, sig)
        if key not in grid:
            means.append(np.nan); stds.append(0); continue
        js = load_cond(grid[key])
        cal = cal_matrix(js)
        means.append(cal.mean())
        stds.append(cal.mean(axis=1).std())
    ax.bar(x + xoffset, means, width, yerr=stds, capsize=3,
           color=color, alpha=0.9, label=label, hatch=hatch, edgecolor="k", linewidth=0.5)

bar_for("PHY",  30, W30_GRID, -1.5 * width, "#1f77b4", None, "PHY w=30")
bar_for("PHY",  50, W50_GRID, -0.5 * width, "#1f77b4", "//", "PHY w=50")
bar_for("FROZ", 30, W30_GRID,  0.5 * width, "#d62728", None, "FROZ w=30")
bar_for("FROZ", 50, W50_GRID,  1.5 * width, "#d62728", "//", "FROZ w=50")

ax.set_xticks(x); ax.set_xticklabels([f"σ={s}" for s in SIGMAS])
ax.axhline(0.80, color="grey", ls="-.", lw=0.8, alpha=0.6, label="target 0.80")
ax.axhline(oracle(load_cond("D2_phy_w50_s050")), color="k", ls=":", lw=0.9, label="oracle")
ax.set_xlabel("drift σ_step (rad)")
ax.set_ylabel("mean accuracy (committed + window-cal)")
ax.set_title("Fig F · horizon sensitivity: PHY commit-chain holds, FROZ degrades")
ax.set_ylim(0.35, 0.96)
ax.legend(loc="upper right", ncol=2, fontsize=8)
fig.savefig(FIG_DIR / "F_horizon_30_vs_50.png")
fig.savefig(FIG_DIR / "F_horizon_30_vs_50.pdf")
plt.close(fig)

# ── Fig G — trajectory grid 2×3 at w=50 ─────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True, sharey=True)
for r, trans in enumerate(("PHY", "FROZ")):
    for c, sig in enumerate(SIGMAS):
        ax = axes[r, c]
        js = load_cond(W50_GRID[(trans, sig)])
        cal = cal_matrix(js); unc = unc_matrix(js); raw = raw_matrix(js)
        w = np.arange(1, cal.shape[1] + 1)
        m, s_ = cal.mean(axis=0), cal.std(axis=0)
        u, us_ = unc.mean(axis=0), unc.std(axis=0)
        rr, rs = raw.mean(axis=0), raw.std(axis=0)
        ax.plot(w, rr, color="#444", ls=":", lw=1.2, label="raw drift (no control)")
        ax.fill_between(w, rr - rs, rr + rs, color="#444", alpha=0.10)
        ax.plot(w, u, color="grey", ls="--", lw=1.1, label="committed only")
        ax.fill_between(w, u - us_, u + us_, color="grey", alpha=0.12)
        ax.plot(w, m, color=TRANS_COLOR[trans], lw=1.4, label="committed + window-cal")
        ax.fill_between(w, m - s_, m + s_, color=TRANS_COLOR[trans], alpha=0.18)
        ax.axhline(oracle(js), color="k", ls="-", lw=0.7, alpha=0.5)
        ax.axhline(0.80, color="#999", ls="-.", lw=0.6)
        ax.set_title(f"{trans} σ={sig}")
        if r == 1: ax.set_xlabel("window w")
        if c == 0: ax.set_ylabel("accuracy")
        ax.set_ylim(0.15, 0.98)
        if r == 0 and c == 0:
            ax.legend(loc="lower left", fontsize=7, ncol=1, framealpha=0.85)
fig.suptitle("Fig G · w=50 trajectory · dotted=raw drift · dashed=committed only · solid=+ window-cal · thin solid=oracle", y=0.99)
fig.tight_layout()
fig.savefig(FIG_DIR / "G_w50_trajectory_grid.png")
fig.savefig(FIG_DIR / "G_w50_trajectory_grid.pdf")
plt.close(fig)

# ── Fig H — stacked Δ-decomposition vs σ at w=30 and w=50 ───────────────────
# Δ₁ = committed-only − raw  (credit attributable to commit chain)
# Δ₂ = window-cal  − committed-only  (credit from window posterior-mean overlay)
# Stacked bars, PHY & FROZ side-by-side per σ, one subplot per horizon.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
width = 0.38
x = np.arange(len(SIGMAS))
DELTA1_COLOR = {"PHY": "#1f77b4", "FROZ": "#d62728"}  # commit credit (solid)
DELTA2_HATCH = "//"                                   # win-cal credit (hatched)

for ax, horizon, grid, title in zip(axes,
                                     (30, 50),
                                     (W30_GRID, W50_GRID),
                                     ("w=30", "w=50")):
    for i, trans in enumerate(("PHY", "FROZ")):
        d1_m, d1_s, d2_m, d2_s = [], [], [], []
        for sig in SIGMAS:
            key = (trans, sig)
            if key not in grid:
                d1_m.append(np.nan); d1_s.append(0)
                d2_m.append(np.nan); d2_s.append(0); continue
            js = load_cond(grid[key])
            cal = cal_matrix(js); unc = unc_matrix(js); raw = raw_matrix(js)
            d1 = unc.mean(axis=1) - raw.mean(axis=1)   # per seed
            d2 = cal.mean(axis=1) - unc.mean(axis=1)
            d1_m.append(d1.mean()); d1_s.append(d1.std())
            d2_m.append(d2.mean()); d2_s.append(d2.std())
        xoff = (i - 0.5) * width
        # Δ₁ bottom (commit-chain credit)
        ax.bar(x + xoff, d1_m, width, yerr=d1_s, capsize=3,
               color=DELTA1_COLOR[trans], alpha=0.9,
               label=f"{trans}  Δ₁ commit-chain")
        # Δ₂ stacked (window-cal credit)
        ax.bar(x + xoff, d2_m, width, bottom=d1_m, yerr=d2_s, capsize=3,
               color=DELTA1_COLOR[trans], alpha=0.45, hatch=DELTA2_HATCH,
               edgecolor="k", linewidth=0.5,
               label=f"{trans}  Δ₂ window-cal")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(f"Fig H · Δ decomposition ({title})")
    ax.set_xlabel("drift σ_step (rad)")
    ax.set_xticks(x); ax.set_xticklabels([f"σ={s}" for s in SIGMAS])

axes[0].set_ylabel("Δ = Δ₁ (commit−raw) + Δ₂ (win-cal−commit)")
axes[0].legend(loc="upper left", ncol=2, fontsize=7.5)
fig.suptitle("Fig H · stacked credit: commit-chain vs window-cal, across σ and horizon", y=1.0)
fig.tight_layout()
fig.savefig(FIG_DIR / "H_delta_vs_sigma_twin.png")
fig.savefig(FIG_DIR / "H_delta_vs_sigma_twin.pdf")
plt.close(fig)

print(f"wrote w=50 figures to {FIG_DIR}/")
for f in sorted(FIG_DIR.glob("[EFGH]_*.png")):
    print(f"  {f}")

"""Plot Nandi 6×5 ablation into 4 paper-ready figures.

Saves to outputs/mrr_nandi_abl_remote/figures/{A,B,C,D}_*.png (+ .pdf).
"""
from __future__ import annotations
import json, glob, statistics as s
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("outputs/mrr_nandi_abl_remote")
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = {
    "C1_phy_w10_s050":  ("PHY",  0.05,  10),
    "C2_phy_w30_s050":  ("PHY",  0.05,  30),
    "C3_froz_w30_s050": ("FROZ", 0.05,  30),
    "C4_phy_w50_s050":  ("PHY",  0.05,  50),
    "C5_phy_w30_s030":  ("PHY",  0.030, 30),
    "C6_phy_w30_s080":  ("PHY",  0.080, 30),
}
MODES = ("fabrication_scale", "weak_gaussian", "no_prior")
MODE_LABEL = {"fabrication_scale": "fab", "weak_gaussian": "weak_g", "no_prior": "none"}
# Legend conventions used throughout:
#   "committed + window-cal" (acc_cal) = closed-loop state after commit-chain + this-window posterior-mean overlay
#   "committed only"          (acc_true) = closed-loop state after commit-chain alone (no window-cal)
#   "oracle"                              = classifier accuracy at z_ref (fabrication operating point)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

def load_cond(cond_id):
    """Returns array shape (n_seeds, n_windows) for (acc_cal, acc_true, acc_oracle_scalar)."""
    files = sorted((ROOT / cond_id).glob("seed_*.json"))
    per_seed = []
    for f in files:
        j = json.loads(f.read_text())
        per_seed.append({"json": j, "seed": j["seed"]})
    return per_seed

def mode_matrix(per_seed, mode, key="acc_cal"):
    rows = []
    for s_ in per_seed:
        recs = s_["json"].get(f"mode_{mode}", [])
        rows.append([r[key] for r in recs])
    return np.array(rows)  # (n_seeds, n_windows)

def unc_matrix(per_seed, mode):
    return mode_matrix(per_seed, mode, "acc_true")

def raw_matrix(per_seed):
    # acc_raw_per_window is mode-invariant (no commit chain at all).
    return np.array([s_["json"]["acc_raw_per_window"] for s_ in per_seed])

def oracle(per_seed):
    return float(per_seed[0]["json"]["oracle_acc"])

# ───────────────────────── Fig A: cal/unc/oracle vs window (C2 PHY 30w σ=0.05) ─────────────────────────
fig, ax = plt.subplots(figsize=(6.5, 4.2))
cond = "C2_phy_w30_s050"
ps = load_cond(cond)
windows = np.arange(1, 31)
ora = oracle(ps)

for mode, color, marker in [("fabrication_scale", "#1f77b4", "o"),
                             ("weak_gaussian",    "#ff7f0e", "s"),
                             ("no_prior",         "#2ca02c", "^")]:
    cal = mode_matrix(ps, mode, "acc_cal")  # (5, 30)
    mean = cal.mean(axis=0); std = cal.std(axis=0)
    ax.plot(windows, mean, color=color, marker=marker, markersize=3.5, lw=1.3,
            label=f"commit+win-cal ({MODE_LABEL[mode]})")
    ax.fill_between(windows, mean - std, mean + std, color=color, alpha=0.18)

# committed-only — shares commit-chain with cal run (same seed/drift), uses any mode
unc = unc_matrix(ps, "fabrication_scale")
ax.plot(windows, unc.mean(axis=0), color="#d62728", lw=1.3, ls="--", marker="x",
        markersize=3.5, label="committed only")
ax.fill_between(windows, unc.mean(axis=0) - unc.std(axis=0), unc.mean(axis=0) + unc.std(axis=0),
                color="#d62728", alpha=0.12)

# raw drift — no commit chain, no window-cal, classifier at z_ref+cum_drift+ctrl_noise
raw = raw_matrix(ps)
ax.plot(windows, raw.mean(axis=0), color="#444", lw=1.2, ls=":", marker=".",
        markersize=3.5, label="raw drift (no control)")
ax.fill_between(windows, raw.mean(axis=0) - raw.std(axis=0), raw.mean(axis=0) + raw.std(axis=0),
                color="#444", alpha=0.10)

ax.axhline(ora, color="k", lw=1.0, ls=":", label=f"oracle={ora:.3f}")
ax.axhline(0.80, color="grey", lw=0.8, ls="-.", alpha=0.7, label="target 0.80")

ax.set_xlabel("window w")
ax.set_ylabel("test accuracy")
ax.set_title("Fig A · PHY σ=0.05 w=30 · 5 seeds · raw / committed-only / + window-cal")
ax.set_ylim(0.15, 0.98)
ax.legend(loc="lower left", ncol=2, framealpha=0.9)
fig.savefig(FIG_DIR / "A_cal_unc_vs_window.png")
fig.savefig(FIG_DIR / "A_cal_unc_vs_window.pdf")
plt.close(fig)

# ───────────────────────── Fig B: Δ vs σ_step (PHY) + FROZ contrast ─────────────────────────
fig, ax = plt.subplots(figsize=(6.5, 4.2))
sigmas = [0.030, 0.050, 0.080]
sigma_conds = {0.030: "C5_phy_w30_s030", 0.050: "C2_phy_w30_s050", 0.080: "C6_phy_w30_s080"}

width = 0.25
x = np.arange(len(sigmas))
mode_colors = {"fabrication_scale": "#1f77b4", "weak_gaussian": "#ff7f0e", "no_prior": "#2ca02c"}

for i, mode in enumerate(MODES):
    means = []; stds = []
    for sig in sigmas:
        ps = load_cond(sigma_conds[sig])
        cal = mode_matrix(ps, mode, "acc_cal")  # (5, 30)
        unc = unc_matrix(ps, mode)
        deltas_per_seed = cal.mean(axis=1) - unc.mean(axis=1)  # (5,) per-seed Δ
        means.append(deltas_per_seed.mean())
        stds.append(deltas_per_seed.std())
    ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=3,
           label=MODE_LABEL[mode], color=mode_colors[mode], alpha=0.9)

# FROZ contrast at σ=0.05
ps_froz = load_cond("C3_froz_w30_s050")
cal_froz = mode_matrix(ps_froz, "fabrication_scale", "acc_cal")
unc_froz = unc_matrix(ps_froz, "fabrication_scale")
delta_froz = cal_froz.mean(axis=1) - unc_froz.mean(axis=1)
ax.errorbar([1], [delta_froz.mean()], yerr=[delta_froz.std()], fmt="x",
            color="k", markersize=10, capsize=4, lw=1.5,
            label="FROZ σ=0.05 fab (contrast)")

ax.set_xticks(x); ax.set_xticklabels([f"σ={s}" for s in sigmas])
ax.set_xlabel("drift magnitude σ_step (rad)")
ax.set_ylabel("Δ = window-cal − committed-only")
ax.set_title("Fig B · window-cal increment scales monotonically with drift")
ax.legend(loc="upper left", ncol=2)
ax.axhline(0, color="k", lw=0.6)
fig.savefig(FIG_DIR / "B_delta_vs_sigma.png")
fig.savefig(FIG_DIR / "B_delta_vs_sigma.pdf")
plt.close(fig)

# ───────────────────────── Fig C: cal_mean & cal_last vs horizon ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
horizons = [10, 30, 50]
horizon_conds = {10: "C1_phy_w10_s050", 30: "C2_phy_w30_s050", 50: "C4_phy_w50_s050"}

for ax, metric_key, title in zip(axes,
                                  ["cal_mean", "cal_last"],
                                  ["mean over windows", "last-window"]):
    for mode in MODES:
        ms, ss = [], []
        for h in horizons:
            ps = load_cond(horizon_conds[h])
            cal = mode_matrix(ps, mode, "acc_cal")  # (5, h)
            if metric_key == "cal_mean":
                per_seed = cal.mean(axis=1)
            else:
                per_seed = cal[:, -1]
            ms.append(per_seed.mean()); ss.append(per_seed.std())
        ax.errorbar(horizons, ms, yerr=ss, marker="o", lw=1.4, capsize=4,
                    label=f"PHY {MODE_LABEL[mode]}", color=mode_colors[mode])

    # FROZ contrast at w=30
    ps_froz = load_cond("C3_froz_w30_s050")
    cal_froz = mode_matrix(ps_froz, "fabrication_scale", "acc_cal")
    if metric_key == "cal_mean":
        froz_per_seed = cal_froz.mean(axis=1)
    else:
        froz_per_seed = cal_froz[:, -1]
    ax.errorbar([30], [froz_per_seed.mean()], yerr=[froz_per_seed.std()],
                fmt="x", color="k", markersize=10, capsize=4, lw=1.5,
                label="FROZ fab (w=30)")

    ax.axhline(oracle(ps), color="grey", ls=":", lw=0.9, label=f"oracle")
    ax.axhline(0.80, color="grey", ls="-.", lw=0.8, alpha=0.6, label="target 0.80")

    ax.set_xticks(horizons)
    ax.set_xlabel("horizon n_windows")
    ax.set_title(f"Fig C · commit+window-cal accuracy ({title}) vs horizon (σ=0.05)")

axes[0].set_ylabel("commit+window-cal accuracy")
axes[0].legend(loc="lower left", ncol=2, fontsize=8)
fig.savefig(FIG_DIR / "C_horizon_sweep.png")
fig.savefig(FIG_DIR / "C_horizon_sweep.pdf")
plt.close(fig)

# ───────────────────────── Fig D: FROZ vs PHY late-horizon trajectory ─────────────────────────
fig, ax = plt.subplots(figsize=(7.0, 4.4))
for cond, color, label in [("C2_phy_w30_s050", "#1f77b4", "PHY  σ=0.05 w=30"),
                            ("C3_froz_w30_s050", "#d62728", "FROZ σ=0.05 w=30"),
                            ("C4_phy_w50_s050", "#2ca02c", "PHY  σ=0.05 w=50")]:
    ps = load_cond(cond)
    cal = mode_matrix(ps, "fabrication_scale", "acc_cal")
    w_n = cal.shape[1]
    windows = np.arange(1, w_n + 1)
    mean = cal.mean(axis=0); std = cal.std(axis=0)
    ax.plot(windows, mean, color=color, lw=1.5, label=f"{label}  (commit+win-cal)")
    ax.fill_between(windows, mean - std, mean + std, color=color, alpha=0.18)

# shared raw-drift envelope (drift+noise streams are cond-matched per seed;
# plot one representative since the drift ladder is the same across conds at same σ).
ps_raw_ref = load_cond("C2_phy_w30_s050")
raw_ref = raw_matrix(ps_raw_ref)
w_ref = np.arange(1, raw_ref.shape[1] + 1)
ax.plot(w_ref, raw_ref.mean(axis=0), color="#444", ls=":", lw=1.2,
        label="raw drift (no control, σ=0.05)")
ax.fill_between(w_ref, raw_ref.mean(axis=0) - raw_ref.std(axis=0),
                raw_ref.mean(axis=0) + raw_ref.std(axis=0),
                color="#444", alpha=0.10)

ora = oracle(load_cond("C2_phy_w30_s050"))
ax.axhline(ora, color="k", ls=":", lw=1.0, label=f"oracle={ora:.3f}")
ax.axhline(0.80, color="grey", ls="-.", lw=0.8, alpha=0.7)
ax.set_xlabel("window w")
ax.set_ylabel("test accuracy (fab prior)")
ax.set_title("Fig D · PHY commit-chain prevents late-horizon collapse")
ax.legend(loc="lower left", fontsize=8)
ax.set_ylim(0.15, 0.98)
fig.savefig(FIG_DIR / "D_phy_vs_froz_trajectory.png")
fig.savefig(FIG_DIR / "D_phy_vs_froz_trajectory.pdf")
plt.close(fig)

print(f"wrote figures to {FIG_DIR}/")
for f in sorted(FIG_DIR.glob("*.png")):
    print(f"  {f}")

"""Fashion-MNIST MRR-classification w=50 σ=0.03 ablation figure.

Adapts the MNIST plot_w50.py to the F1 (PHY) + F4 (FROZ) σ=0.03 grid
delivered by Nandi job 29474.

Three panels in a single figure:
  Panel A — per-window trajectory (raw / committed / cal × 3 modes), PHY vs FROZ
  Panel B — bar chart of mean accuracy by (transition × prior_mode)
  Panel C — Δ decomposition (Δ₁ commit-chain credit + Δ₂ window-cal credit)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("outputs/mrr_nandi_abl_fashion_remote")
FIG_DIR = Path("experiments/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

GRID = {"PHY": "F1_phy_w50_s030", "FROZ": "F4_froz_w50_s030"}
MODES = [
    ("fabrication_scale", "fabrication", "tab:blue"),
    ("weak_gaussian",     "weak Gaussian", "tab:green"),
    ("no_prior",          "no prior", "tab:red"),
]
TRANS_COLOR = {"PHY": "#1f77b4", "FROZ": "#d62728"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.labelsize": 11, "axes.titlesize": 12,
    "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": True, "grid.alpha": 0.3,
    "savefig.dpi": 150, "savefig.bbox": "tight",
})


def load(cond_id):
    files = sorted((ROOT / cond_id).glob("seed_*.json"))
    return [json.loads(f.read_text()) for f in files]


def stack(seeds, mode_key, field):
    return np.array([[r[field] for r in s[f"mode_{mode_key}"]] for s in seeds])


def raw_mat(seeds): return np.array([s["acc_raw_per_window"] for s in seeds])


phy = load(GRID["PHY"])
froz = load(GRID["FROZ"])
oracle = float(np.mean([s["oracle_acc"] for s in phy + froz]))
n_w = len(phy[0]["mode_fabrication_scale"])
w = np.arange(1, n_w + 1)

fig = plt.figure(figsize=(15.5, 9.5))
gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1.0])

# ── Panel A — trajectory PHY vs FROZ (top, span 3) ─────────────────────
axA1 = fig.add_subplot(gs[0, 0:2])
axA2 = fig.add_subplot(gs[0, 2], sharey=axA1)

for ax, trans, seeds in [(axA1, "PHY", phy), (axA2, "FROZ", froz)]:
    raw = raw_mat(seeds)
    rr_m, rr_s = raw.mean(axis=0), raw.std(axis=0)
    ax.plot(w, rr_m, color="#444", ls=":", lw=1.4, label="raw drift (no controller)")
    ax.fill_between(w, rr_m - rr_s, rr_m + rr_s, color="#444", alpha=0.10)
    for mode_key, mode_lbl, color in MODES:
        cal = stack(seeds, mode_key, "acc_cal")
        unc = stack(seeds, mode_key, "acc_true")
        cm, cs = cal.mean(axis=0), cal.std(axis=0)
        um = unc.mean(axis=0)
        ax.plot(w, cm, color=color, lw=1.5, label=f"cal · {mode_lbl}")
        ax.fill_between(w, cm - cs, cm + cs, color=color, alpha=0.18)
        ax.plot(w, um, color=color, lw=0.7, ls="--", alpha=0.55)
    ax.axhline(oracle, color="k", ls="-", lw=0.7, alpha=0.7,
               label=f"oracle = {oracle:.3f}")
    ax.set_title(f"{trans}  σ=0.03  w=50  (n_seeds={len(seeds)})")
    ax.set_xlabel("drift window  w")
    ax.set_xlim(1, n_w)
axA1.set_ylabel("test accuracy (Fashion-MNIST)")
axA1.set_ylim(0.30, 0.92)
axA1.legend(loc="lower left", ncol=2, framealpha=0.85)

# ── Panel B — bar mean acc by (trans × mode) (bottom-left) ─────────────
axB = fig.add_subplot(gs[1, 0])
xpos = np.arange(len(MODES))
width = 0.36
for i, (trans, seeds) in enumerate([("PHY", phy), ("FROZ", froz)]):
    cal_m, cal_s = [], []
    for mode_key, _, _ in MODES:
        cal = stack(seeds, mode_key, "acc_cal")
        cal_m.append(cal.mean()); cal_s.append(cal.mean(axis=1).std())
    axB.bar(xpos + (i - 0.5) * width, cal_m, width, yerr=cal_s, capsize=3,
            color=TRANS_COLOR[trans], alpha=0.92, edgecolor="k", linewidth=0.5,
            label=trans)
axB.axhline(oracle, color="k", ls="-", lw=0.7, alpha=0.7,
            label=f"oracle = {oracle:.3f}")
raw_phy_mean = float(raw_mat(phy).mean())
axB.axhline(raw_phy_mean, color="#666", ls=":", lw=1.0,
            label=f"PHY raw mean = {raw_phy_mean:.3f}")
axB.set_xticks(xpos); axB.set_xticklabels([m[1] for m in MODES])
axB.set_ylabel("mean cal accuracy (windows × seeds)")
axB.set_title("Panel B · cal mean by (transition × prior_mode)")
axB.set_ylim(0.30, 0.92)
axB.legend(loc="lower left", fontsize=8)

# ── Panel C — Δ decomposition (bottom-mid) ─────────────────────────────
axC = fig.add_subplot(gs[1, 1])
xpos = np.arange(len(MODES))
width = 0.36
for i, (trans, seeds) in enumerate([("PHY", phy), ("FROZ", froz)]):
    raw = raw_mat(seeds).mean(axis=1)
    d1_m, d1_s, d2_m, d2_s = [], [], [], []
    for mode_key, _, _ in MODES:
        unc = stack(seeds, mode_key, "acc_true").mean(axis=1)
        cal = stack(seeds, mode_key, "acc_cal").mean(axis=1)
        d1 = unc - raw      # commit-chain credit
        d2 = cal - unc      # window-cal credit
        d1_m.append(d1.mean()); d1_s.append(d1.std())
        d2_m.append(d2.mean()); d2_s.append(d2.std())
    xoff = (i - 0.5) * width
    axC.bar(xpos + xoff, d1_m, width, yerr=d1_s, capsize=3,
            color=TRANS_COLOR[trans], alpha=0.95,
            label=f"{trans}  Δ₁ commit-chain")
    axC.bar(xpos + xoff, d2_m, width, bottom=d1_m, yerr=d2_s, capsize=3,
            color=TRANS_COLOR[trans], alpha=0.45, hatch="//",
            edgecolor="k", linewidth=0.5,
            label=f"{trans}  Δ₂ window-cal")
axC.axhline(0, color="k", lw=0.6)
axC.set_xticks(xpos); axC.set_xticklabels([m[1] for m in MODES])
axC.set_ylabel("Δ accuracy (vs raw mean)")
axC.set_title("Panel C · Δ decomposition (commit-chain + window-cal)")
axC.legend(loc="upper right", fontsize=7.5, ncol=2)

# ── Panel D — terminal-window collapse (bottom-right) ──────────────────
axD = fig.add_subplot(gs[1, 2])
xpos = np.arange(len(MODES))
width = 0.36
for i, (trans, seeds) in enumerate([("PHY", phy), ("FROZ", froz)]):
    last_m, last_s = [], []
    for mode_key, _, _ in MODES:
        cal = stack(seeds, mode_key, "acc_cal")
        last_m.append(cal[:, -1].mean()); last_s.append(cal[:, -1].std())
    axD.bar(xpos + (i - 0.5) * width, last_m, width, yerr=last_s, capsize=3,
            color=TRANS_COLOR[trans], alpha=0.92, edgecolor="k", linewidth=0.5,
            label=trans)
axD.axhline(oracle, color="k", ls="-", lw=0.7, alpha=0.7,
            label=f"oracle = {oracle:.3f}")
axD.set_xticks(xpos); axD.set_xticklabels([m[1] for m in MODES])
axD.set_ylabel(f"acc at w={n_w} (terminal)")
axD.set_title("Panel D · terminal-window cal acc")
axD.set_ylim(0.30, 0.92)
axD.legend(loc="lower left", fontsize=8)

fig.suptitle(
    "Fashion-MNIST MRR · §2.4 calibration · w=50 σ=0.03 · "
    "PHY commit-chain vs FROZ  (Nandi job 29474, MNIST winning recipe)",
    y=1.005, fontsize=13,
)
fig.tight_layout()

out_png = FIG_DIR / "fashion_mrr_classification_nandi_w50_s030.png"
out_pdf = FIG_DIR / "fashion_mrr_classification_nandi_w50_s030.pdf"
fig.savefig(out_png)
fig.savefig(out_pdf)
print(f"wrote {out_png}")
print(f"wrote {out_pdf}")

# Console summary
print()
print(f"oracle = {oracle:.3f}   (Fashion-MNIST 16-D MRR signed hybrid checkpoint)")
print(f"raw drift mean: PHY={raw_mat(phy).mean():.3f}  FROZ={raw_mat(froz).mean():.3f}")
print()
for trans, seeds in [("PHY", phy), ("FROZ", froz)]:
    print(f"{trans}  σ=0.03  w=50:")
    for mode_key, mode_lbl, _ in MODES:
        cal = stack(seeds, mode_key, "acc_cal")
        unc = stack(seeds, mode_key, "acc_true")
        last = cal[:, -1]
        floor = sum(int(r["floor_fired"]) for s in seeds for r in s[f"mode_{mode_key}"])
        n = sum(len(s[f"mode_{mode_key}"]) for s in seeds)
        print(f"  {mode_lbl:14s}  cal={cal.mean():.3f}±{cal.mean(axis=1).std():.3f}  "
              f"cal_last={last.mean():.3f}±{last.std():.3f}  "
              f"unc={unc.mean():.3f}  floor={floor}/{n}")

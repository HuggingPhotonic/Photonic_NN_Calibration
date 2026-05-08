"""Visualise the Fashion-MNIST MRR-classification SMOKE result
(2 seeds × 3 prior modes × w=10 with the MNIST winning recipe applied to a
Fashion-MNIST-pretrained checkpoint).

Two-panel figure:
  Left  — per-window trajectory: raw drift / committed-only / cal (3 modes) / oracle
  Right — mean-accuracy bar with σ across seeds, fab vs weak vs no_prior
          + Δ = cal_mean − raw_mean annotation per mode

Reads:  outputs/mrr_pilot_signed_hybrid_fashion_smoke/seed_*.json
Writes: experiments/figures/fashion_mrr_classification_smoke.png + .pdf
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("outputs/mrr_pilot_signed_hybrid_fashion_smoke")
OUT_DIR = Path("experiments/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODES = [
    ("fabrication_scale", "fabrication", "#1f77b4"),
    ("weak_gaussian",     "weak Gaussian", "#2ca02c"),
    ("no_prior",          "no prior",     "#d62728"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.labelsize": 11, "axes.titlesize": 12,
    "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": True, "grid.alpha": 0.3,
    "savefig.dpi": 150, "savefig.bbox": "tight",
})


def load_seeds():
    files = sorted(ROOT.glob("seed_*.json"))
    if not files:
        raise SystemExit(f"no seed files in {ROOT}")
    return [json.loads(fp.read_text()) for fp in files]


def stack(seeds, mode_key, field):
    return np.array([[r[field] for r in s[f"mode_{mode_key}"]] for s in seeds])


seeds = load_seeds()
n_seeds = len(seeds)
oracle = float(np.mean([s["oracle_acc"] for s in seeds]))
raw = np.array([s["acc_raw_per_window"] for s in seeds])  # (n_seeds, n_w)
n_w = raw.shape[1]
w = np.arange(1, n_w + 1)

# ── Figure ──
fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 4.6),
                                gridspec_kw={"width_ratios": [1.55, 1.0]})

# LEFT — per-window trajectories
rr_m, rr_s = raw.mean(axis=0), raw.std(axis=0)
axL.plot(w, rr_m, color="#444", ls=":", lw=1.4, label="raw drift (no controller)")
axL.fill_between(w, rr_m - rr_s, rr_m + rr_s, color="#444", alpha=0.10)

for mode_key, mode_lbl, color in MODES:
    cal = stack(seeds, mode_key, "acc_cal")
    unc = stack(seeds, mode_key, "acc_true")
    cm, cs = cal.mean(axis=0), cal.std(axis=0)
    um, us = unc.mean(axis=0), unc.std(axis=0)
    axL.plot(w, cm, color=color, lw=1.6, label=f"cal · {mode_lbl}")
    axL.fill_between(w, cm - cs, cm + cs, color=color, alpha=0.18)
    axL.plot(w, um, color=color, lw=0.9, ls="--", alpha=0.6,
             label=f"committed only · {mode_lbl}")

axL.axhline(oracle, color="k", ls="-", lw=0.8, alpha=0.7,
            label=f"oracle = {oracle:.3f}")
axL.set_xticks(w)
axL.set_xlabel("drift window  w")
axL.set_ylabel("test accuracy (Fashion-MNIST, 2000 samples)")
axL.set_title(f"Fashion-MNIST MRR · per-window trajectory  (n_seeds={n_seeds}, w={n_w})")
axL.set_ylim(0.50, 0.92)
axL.legend(loc="lower left", ncol=2, fontsize=7.5, framealpha=0.85)

# RIGHT — bar chart: cal / unc means across modes (averaged over windows & seeds)
labels = [m[1] for m in MODES]
colors = [m[2] for m in MODES]
xpos = np.arange(len(MODES))
width = 0.36

cal_m, cal_s, unc_m, unc_s = [], [], [], []
for mode_key, _, _ in MODES:
    cal = stack(seeds, mode_key, "acc_cal")
    unc = stack(seeds, mode_key, "acc_true")
    cal_m.append(cal.mean()); cal_s.append(cal.mean(axis=1).std())  # σ across seeds
    unc_m.append(unc.mean()); unc_s.append(unc.mean(axis=1).std())

axR.bar(xpos - width/2, unc_m, width, yerr=unc_s, capsize=3,
        color=colors, alpha=0.40, edgecolor="k", linewidth=0.5,
        label="committed only")
axR.bar(xpos + width/2, cal_m, width, yerr=cal_s, capsize=3,
        color=colors, alpha=0.95, edgecolor="k", linewidth=0.5,
        label="committed + window-cal")

raw_mean = float(raw.mean())
axR.axhline(oracle, color="k", ls="-", lw=0.8, alpha=0.7, label=f"oracle = {oracle:.3f}")
axR.axhline(raw_mean, color="#555", ls=":", lw=1.2, alpha=0.85,
            label=f"raw mean = {raw_mean:.3f}")

# annotate Δ above each cal bar
for i, (cm, um) in enumerate(zip(cal_m, unc_m)):
    delta = cm - raw_mean
    axR.text(xpos[i] + width/2, cm + 0.015, f"Δ={delta:+.3f}",
             ha="center", fontsize=8, color=colors[i])

axR.set_xticks(xpos); axR.set_xticklabels(labels)
axR.set_ylabel("mean accuracy (windows × seeds)")
axR.set_title("mean accuracy by prior mode  (Δ vs raw)")
axR.set_ylim(0.50, 0.92)
axR.legend(loc="lower right", fontsize=8, framealpha=0.85)

fig.suptitle(
    "Fashion-MNIST classification calibration smoke "
    f"(MNIST winning recipe: PHY+offset=0.15+composite+IEKF, σ_step=0.03, w={n_w}, n_seeds={n_seeds})",
    y=1.02,
)
fig.tight_layout()
out_png = OUT_DIR / "fashion_mrr_classification_smoke.png"
out_pdf = OUT_DIR / "fashion_mrr_classification_smoke.pdf"
fig.savefig(out_png)
fig.savefig(out_pdf)
print(f"wrote {out_png}")
print(f"wrote {out_pdf}")

# console summary
print()
print(f"oracle               = {oracle:.3f}")
print(f"raw drift mean       = {raw_mean:.3f}  (no controller)")
print(f"raw drift  w=1 / w={n_w} = {raw[:,0].mean():.3f} / {raw[:,-1].mean():.3f}")
print()
print(f"{'mode':22s}  cal_mean   cal_w_last  unc_mean   Δ(cal−raw)  floor_fired")
for mode_key, mode_lbl, _ in MODES:
    cal = stack(seeds, mode_key, "acc_cal")
    unc = stack(seeds, mode_key, "acc_true")
    floor = sum(int(r["floor_fired"]) for s in seeds for r in s[f"mode_{mode_key}"])
    n_total = sum(len(s[f"mode_{mode_key}"]) for s in seeds)
    print(f"{mode_lbl:22s}  {cal.mean():.3f}      {cal[:,-1].mean():.3f}      "
          f"{unc.mean():.3f}     {cal.mean()-raw_mean:+.3f}      {floor}/{n_total}")

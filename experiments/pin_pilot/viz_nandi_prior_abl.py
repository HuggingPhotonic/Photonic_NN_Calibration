"""Visualize the Nandi §2.3 PriorMode ablation (15 tasks = 3 modes × 5 seeds × 50w)."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150,
                     "font.size": 9, "axes.titlesize": 10,
                     "axes.labelsize": 9, "legend.fontsize": 8})

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "experiments" / "pin_pilot" / "artifacts" / "nandi_prior_abl_20260424_1504"
MODES = [("fab", "#2e7d32"), ("weak", "#1565c0"), ("no_prior", "#c62828")]
SEEDS = range(5)

def load(mode, seed):
    p = ART / mode / f"seed_{seed:03d}" / "smoke_10w_cal.json"
    with open(p) as f: d = json.load(f)
    w = d["seeds"][0]["windows"]
    return {
        "uncal": np.array([x["accuracy_uncal"] for x in w]),
        "cal":   np.array([x["accuracy_cal"]   for x in w]),
        "delta": np.array([x["delta_cal_vs_uncal"] for x in w]),
        "sp":    np.array([x["post_std_mzi_mean"]  for x in w]),
        "wbar":  np.array([x["shrink_w_mzi_mean"]  for x in w]),
        "vi":    np.array([x["vi_steps"] for x in w]),
        "oracle": d["accuracy_oracle"],
    }

data = {m: [load(m, s) for s in SEEDS] for m, _ in MODES}
oracle = data["fab"][0]["oracle"]
W = data["fab"][0]["cal"].size
ww = np.arange(W)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle(
    f"PIN-MNIST §2.3 PriorMode ablation — 3 modes × 5 seeds × 50 windows "
    f"(Nandi 28841, oracle={oracle:.4f})",
    fontsize=11, fontweight="bold")

# a. cal mean ± std by mode + uncal mean
ax = axes[0, 0]
for mode, c in MODES:
    cs = np.stack([d["cal"] for d in data[mode]])
    mu, sd = cs.mean(0), cs.std(0)
    ax.plot(ww, mu, color=c, lw=1.8, label=f"cal {mode} (μ)")
    ax.fill_between(ww, mu-sd, mu+sd, color=c, alpha=0.15)
us = np.stack([d["uncal"] for d in data["fab"]])  # same across modes
ax.plot(ww, us.mean(0), "k--", lw=1.2, alpha=0.7, label="uncal (μ)")
ax.fill_between(ww, us.mean(0)-us.std(0), us.mean(0)+us.std(0), color="k", alpha=0.08)
ax.axhline(oracle, color="k", ls=":", lw=0.8, label=f"oracle={oracle:.3f}")
ax.axhline(0.85, color="gray", ls=":", lw=0.6, alpha=0.5)
ax.set_xlabel("window"); ax.set_ylabel("accuracy")
ax.set_title("a. cal(mode) vs uncal vs oracle — mean ± 1σ over 5 seeds")
ax.legend(loc="lower left", fontsize=7); ax.grid(alpha=0.25)
ax.set_ylim(0.40, 0.92)

# b. Δ(cal-uncal) mean ± std
ax = axes[0, 1]
for mode, c in MODES:
    ds = np.stack([d["delta"] for d in data[mode]])
    mu, sd = ds.mean(0), ds.std(0)
    ax.plot(ww, mu, color=c, lw=1.8, label=f"{mode} μ={mu.mean():+.3f}")
    ax.fill_between(ww, mu-sd, mu+sd, color=c, alpha=0.15)
ax.axhline(0, color="k", lw=0.8)
ax.axhspan(0.02, 0.30, alpha=0.06, color="green")
ax.axhspan(-0.10, -0.02, alpha=0.06, color="red")
ax.set_xlabel("window"); ax.set_ylabel("Δ(cal − uncal)")
ax.set_title("b. calibration gain per mode (mean ± 1σ)")
ax.legend(fontsize=7); ax.grid(alpha=0.25)

# c. cal trajectory per seed (spaghetti) for fab
ax = axes[0, 2]
for mode, c in MODES:
    for d in data[mode]:
        ax.plot(ww, d["cal"], color=c, alpha=0.25, lw=0.8)
    cs = np.stack([d["cal"] for d in data[mode]])
    ax.plot(ww, cs.mean(0), color=c, lw=2.0, label=f"{mode} μ={cs.mean():.3f}")
ax.axhline(oracle, color="k", ls=":", lw=0.8)
ax.set_xlabel("window"); ax.set_ylabel("cal accuracy")
ax.set_title("c. per-seed cal trajectories (3 modes × 5 seeds)")
ax.legend(fontsize=7); ax.grid(alpha=0.25)
ax.set_ylim(0.70, 0.92)

# d. per-mode Δ distribution — boxplot across all (seed, window)
ax = axes[1, 0]
bx_data = [np.concatenate([d["delta"] for d in data[m]]) for m, _ in MODES]
bp = ax.boxplot(bx_data, labels=[m for m, _ in MODES], patch_artist=True,
                medianprops={"color": "black", "lw": 1.5})
for patch, (_, c) in zip(bp["boxes"], MODES):
    patch.set_facecolor(c); patch.set_alpha(0.5)
ax.axhline(0, color="k", lw=0.8)
ax.axhline(0.02, color="green", ls=":", lw=0.8, alpha=0.6)
ax.set_ylabel("Δ(cal − uncal)")
ax.set_title("d. Δ distribution over all (seed × window) per mode")
ax.grid(alpha=0.25, axis="y")

# e. shrinkage w̄_mzi trajectory (mean ± std)
ax = axes[1, 1]
for mode, c in MODES:
    ws = np.stack([d["wbar"] for d in data[mode]])
    mu, sd = ws.mean(0), ws.std(0)
    ax.plot(ww, mu, color=c, lw=1.8, label=f"{mode}")
    ax.fill_between(ww, mu-sd, mu+sd, color=c, alpha=0.15)
ax.axhline(0.7, color="green", ls=":", lw=0.8, alpha=0.7)
ax.set_xlabel("window"); ax.set_ylabel("w̄_mzi")
ax.set_title("e. MZI shrinkage weight (mean ± 1σ)")
ax.legend(fontsize=7); ax.grid(alpha=0.25)
ax.set_ylim(0, 1)

# f. VI steps histogram per mode
ax = axes[1, 2]
bins = np.linspace(0, 2000, 21)
for mode, c in MODES:
    vs = np.concatenate([d["vi"] for d in data[mode]])
    ax.hist(vs, bins=bins, color=c, alpha=0.45, label=f"{mode} μ={vs.mean():.0f}")
ax.axvline(2000, color="red", ls=":", lw=0.8, alpha=0.6, label="max_steps")
ax.set_xlabel("VI steps"); ax.set_ylabel("count (750 windows/mode)")
ax.set_title("f. VI convergence — fewer steps = earlier ELBO plateau")
ax.legend(fontsize=7); ax.grid(alpha=0.25, axis="y")

plt.tight_layout(rect=[0, 0, 1, 0.96])
out = ART / "viz_nandi_prior_abl.png"
plt.savefig(out, bbox_inches="tight")
print(f"wrote {out}")

# Also dump a machine-readable summary
summary = {"oracle": oracle, "modes": {}}
for mode, _ in MODES:
    cs = np.stack([d["cal"] for d in data[mode]])
    us = np.stack([d["uncal"] for d in data[mode]])
    ds = np.stack([d["delta"] for d in data[mode]])
    summary["modes"][mode] = {
        "cal_mean": float(cs.mean()), "cal_std": float(cs.std()),
        "uncal_mean": float(us.mean()), "uncal_std": float(us.std()),
        "delta_mean": float(ds.mean()), "delta_median": float(np.median(ds)),
        "cal_ge_0.85_frac": float((cs >= 0.85).mean()),
        "delta_ge_0.02_frac": float((ds >= 0.02).mean()),
    }
with open(ART / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"wrote {ART / 'summary.json'}")

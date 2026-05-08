"""Plot gauge-corrected vs raw fidelity per bank (Supp. Fig. S5)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
files = {
    "Random-46 (1 seed, 10 w)": ROOT / "outputs/_analysis/gauge_fidelity_random46.json",
    "Anchor-46 (5 seeds, 30 w)": ROOT / "outputs/_analysis/gauge_fidelity_anchor46_5seed.json",
    "Identity-16 (5 seeds, 30 w)": ROOT / "outputs/_analysis/gauge_fidelity_identity16_5seed.json",
}
COLOURS = {"Random-46 (1 seed, 10 w)": "#2ca02c",
           "Anchor-46 (5 seeds, 30 w)": "#1f77b4",
           "Identity-16 (5 seeds, 30 w)": "#d62728"}

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)

# Panel (a) — bar chart of raw vs gauge per bank
ax = axes[0]
labels = list(files.keys())
F_raw = []
F_gauge = []
for name, p in files.items():
    d = json.loads(p.read_text())
    F_raw.append(d["F_raw_mean"])
    F_gauge.append(d["F_gauge_mean"])

xs = np.arange(len(labels))
ax.bar(xs - 0.2, F_raw, width=0.4, color=[COLOURS[k] for k in labels],
       alpha=0.45, edgecolor="black", linewidth=0.6, label="F raw")
ax.bar(xs + 0.2, F_gauge, width=0.4, color=[COLOURS[k] for k in labels],
       alpha=0.95, edgecolor="black", linewidth=0.6, label="F gauge-corrected")
ax.axhline(0.90, color="green", linestyle=":", linewidth=1.2,
           label="G3 threshold (0.90)")
ax.set_xticks(xs)
ax.set_xticklabels(labels, rotation=10, ha="right")
ax.set_ylabel("Horizon-mean operator fidelity")
ax.set_ylim(0.0, 1.05)
ax.set_title("(a) Raw vs gauge-corrected F")
ax.legend(loc="lower right", fontsize=9)
ax.grid(True, axis="y", alpha=0.3)

# Panel (b) — per-window trajectory
ax = axes[1]
for name, p in files.items():
    d = json.loads(p.read_text())
    ws = [rec["window"] for rec in d["per_window"]]
    f_raw = [rec["F_raw"] for rec in d["per_window"]]
    f_gauge = [rec["F_gauge"] for rec in d["per_window"]]
    ax.plot(ws, f_raw, marker="o", color=COLOURS[name], alpha=0.5, linewidth=1.2,
            markersize=3.5, linestyle=":", label=f"{name} raw")
    ax.plot(ws, f_gauge, marker="s", color=COLOURS[name], alpha=0.95, linewidth=1.6,
            markersize=4, linestyle="-", label=f"{name} gauge")
ax.axhline(0.90, color="green", linestyle=":", linewidth=1.0)
ax.set_xlabel("Deployment window")
ax.set_ylabel("Operator fidelity per window")
ax.set_ylim(0.0, 1.02)
ax.set_title("(b) Per-window trajectory")
ax.legend(fontsize=7, loc="lower left", ncol=2)
ax.grid(True, alpha=0.3)

fig.suptitle("Supp. Fig. S5 — Output-phase-gauge explains most of the G3 gap",
             fontsize=12)

out_pdf = ROOT / "outputs/_analysis/gauge_fidelity.pdf"
out_png = ROOT / "outputs/_analysis/gauge_fidelity.png"
fig.savefig(out_pdf)
fig.savefig(out_png, dpi=150)
print(f"wrote {out_pdf}")
print(f"wrote {out_png}")

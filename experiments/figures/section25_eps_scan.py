"""§2.5 ε-robustness sweep figure (Extended Data Fig. A8).

Aggregates pooled prediction-recovery fraction across ε ∈ {5, 10, 20, 30}
from jobs 31146 (W=15, ε∈{5,10,30}, n=15 each) + the W=50 canonical run
(ε=20, n=30, pulled from pin_motion_v2_section25_W50).

Design: single panel, no overlapping titles or annotations. PASS_T1=0.30
threshold sits as a horizontal reference; the pre-registered monotone
prediction is drawn as a guide line.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "figures"))
from _paper_style import apply_paper_style, ROLE_COLORS, PALETTE  # noqa: E402

EPS_ROOT = REPO / "_remote_data" / "pin_motion_v2_eps_scan"
W50_ROOT = REPO / "_remote_data" / "pin_motion_v2_section25_W50"
OUT = REPO / "figures" / "regenerated" / "section25_eps_scan"


def aggregate_eps_scan() -> dict[int, dict]:
    """Return {eps: {n, mean, std, ci_lo, ci_hi, per_action: {act: mean}}}."""
    cells: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    for f in sorted(EPS_ROOT.glob("eps_*.json")):
        m = re.match(r"eps_(\d+)_seed_(\d+)_act_(\d+)_W_15.json", f.name)
        if not m:
            continue
        eps, seed, act = int(m[1]), int(m[2]), int(m[3])
        d = json.loads(f.read_text())
        cells[eps].append((act, seed, d["ladder"][0]["pred_recovered_frac"]["mean"]))
    for f in sorted(W50_ROOT.glob("seed_*.json")):
        m = re.match(r"seed_(\d+)_act_(\d+)_eps_(\d+)_W_50.json", f.name)
        if not m:
            continue
        seed, act, eps = int(m[1]), int(m[2]), int(m[3])
        d = json.loads(f.read_text())
        cells[eps].append((act, seed, d["ladder"][0]["pred_recovered_frac"]["mean"]))
    rng = np.random.default_rng(0)
    out = {}
    for eps, lst in cells.items():
        arr = np.array([x[2] for x in lst])
        boots = np.array([rng.choice(arr, len(arr), replace=True).mean() for _ in range(5000)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        per_act = defaultdict(list)
        for act, _, pr in lst:
            per_act[act].append(pr)
        out[eps] = dict(
            n=len(arr),
            mean=float(arr.mean()),
            std=float(arr.std(ddof=1)),
            ci_lo=float(lo), ci_hi=float(hi),
            per_action={a: float(np.mean(v)) for a, v in per_act.items()},
        )
    return out


def main():
    apply_paper_style(font_size=8.5)  # on-page ~7.5 bp at f=0.888
    stats = aggregate_eps_scan()
    eps_vals = sorted(stats.keys())

    fig, ax = plt.subplots(figsize=(6.0, 3.7))

    means = [stats[e]["mean"] for e in eps_vals]
    lo = [stats[e]["ci_lo"] for e in eps_vals]
    hi = [stats[e]["ci_hi"] for e in eps_vals]
    err = np.vstack([np.array(means) - np.array(lo), np.array(hi) - np.array(means)])
    ns = [stats[e]["n"] for e in eps_vals]

    # Pooled trace
    ax.errorbar(
        eps_vals, means, yerr=err, fmt="o-",
        color=ROLE_COLORS["FAB"], lw=1.8, markersize=7,
        capsize=4, elinewidth=1.2,
        label="pooled (95% bootstrap CI)",
        zorder=4,
    )

    # Per-action faint dots — one legend entry per action
    action_marker = {1: "o", 5: "^", 15: "s"}
    action_label  = {1: "wave", 5: "punch", 15: "kick"}
    for act, marker in action_marker.items():
        xs = [e for e in eps_vals if act in stats[e]["per_action"]]
        ys = [stats[e]["per_action"][act] for e in xs]
        ax.scatter(
            xs, ys, marker=marker, s=24, alpha=0.55,
            color=PALETTE["neutral_mid"], zorder=2,
            label=action_label[act],
        )

    ax.axhline(
        0.30, color=PALETTE["neutral_mid"], ls="--", lw=1.0, zorder=1,
        label=r"$\mathrm{PASS}_{T1}=0.30$",
    )

    # ε=20 callout — below CI lower bound, no curve crossing
    ax.annotate(
        "W=50 canonical (N=30)",
        xy=(20, stats[20]["ci_lo"]),
        xytext=(20, 0.245),
        fontsize=8.5, color=PALETTE["neutral_dark"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["neutral_mid"],
                        lw=0.6, shrinkB=4),
    )

    # Per-point n labels — placed ABOVE the upper CI bar, not below
    for e, m, n, h in zip(eps_vals, means, ns, hi):
        ax.text(e, h + 0.012, f"n={n}", fontsize=8.5,
                color=PALETTE["neutral_dark"], ha="center", va="bottom")

    ax.set_xscale("log")
    ax.set_xticks(eps_vals)
    ax.set_xticklabels([str(e) for e in eps_vals])
    ax.minorticks_off()
    ax.set_xlim(4.2, 38)
    ax.set_ylim(0.20, 0.66)
    ax.set_xlabel(r"drift scale $\varepsilon$ (multiples of $\sigma_\mathrm{obs}$)")
    ax.set_ylabel(r"pooled $r_\mathrm{pred}$")
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 4, 1, 2, 3]
    fig.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        loc="upper center", bbox_to_anchor=(0.5, 0.99), fontsize=8.5,
        frameon=False, handlelength=1.25, handletextpad=0.35, ncol=5,
        columnspacing=0.75,
    )
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    fig.tight_layout(rect=[0, 0, 1, 0.88])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUT) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(OUT) + ".pdf", bbox_inches="tight")
    fig.savefig(str(OUT) + ".svg", bbox_inches="tight")
    print(f"wrote {OUT}.png / .pdf / .svg")
    print("\nNumbers (verify against paper text):")
    for e in eps_vals:
        s = stats[e]
        print(f"  ε={e:2d}  n={s['n']:2d}  pred_rec = {s['mean']:+.3f}"
              f"  CI [{s['ci_lo']:+.3f}, {s['ci_hi']:+.3f}]")


if __name__ == "__main__":
    main()

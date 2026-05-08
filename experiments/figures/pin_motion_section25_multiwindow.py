"""§11.9 PIN motion multi-window Kalman pooling figure.

Panels:
  A: P2 pred_gain vs W (W∈{1,2,5}) — ε=5 and ε=20 lines
  B: P3 om_gain  vs W (W∈{1,2,5}) — ε=5 and ε=20 lines
  C: ε=5 per-seed paired scatter (W=1 §11.8 → W=5 §11.9 N=20 overlap)
  D: MPJPE-vs-GT triple at the W=5 regime for both ε

Shows the headline result: multi-window pooling rescues the ε=5
om_gain from +0.04 (single-window null) to +0.58 (W=5 N=20 PASS).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N5_PATH = ROOT / "logs/pin_motion_pilot/stage1b_v2_action1_20260424_052227.json"  # §11.8
NANDI_PATH = ROOT / "logs/pin_motion_pilot/stage1b_v2_kalman_nandi_29783.json"   # §11.9 N=20
OUT = ROOT / "experiments/figures/pin_motion_section25_multiwindow.png"


def load_w1_ref(path: Path) -> dict:
    """§11.8 ladder → {(eps, seed): {pred_gain, om_gain, mpjpe_*}}."""
    d = json.load(open(path))
    out = {}
    for r in d["ladder"]:
        eps = float(r["eps_scale"])
        for s in r["seed_results"]:
            out[(eps, int(s["seed"]))] = dict(
                pred_gain=s["prediction"]["gain"],
                om_gain=s["output_match"]["gain"],
                mpjpe_cal=s["cal_vs_gt"]["mpjpe_vs_gt"],
                mpjpe_oracle=s["oracle_vs_gt"]["mpjpe_vs_gt"],
                mpjpe_uncal=s["uncal_vs_gt"]["mpjpe_vs_gt"],
            )
    return out


def load_kalman_n20(path: Path) -> dict:
    """§11.9 ladder → {(eps, W): list of seed dicts}."""
    d = json.load(open(path))
    out = {}
    for r in d["ladder"]:
        key = (float(r["eps_scale"]), int(r["W"]))
        out[key] = [
            dict(
                seed=int(s["seed"]),
                pred_gain=s["final"]["pred_gain"],
                om_gain=s["final"]["om_gain"],
                mpjpe_cal=s["final"]["mpjpe_cal_vs_gt"],
                mpjpe_oracle=s["final"]["mpjpe_oracle_vs_gt"],
                mpjpe_uncal=s["final"]["mpjpe_uncal_vs_gt"],
            )
            for s in r["seed_results"]
        ]
    return out


def aggregate(rows: list[dict], key: str) -> tuple[float, float, int]:
    vals = np.array([r[key] for r in rows], dtype=np.float64)
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, len(vals)


def main():
    ref = load_w1_ref(N5_PATH)
    kal = load_kalman_n20(NANDI_PATH)

    # Build aggregate table for plotting.
    # x-axis = W; series per ε.
    eps_list = [5.0, 20.0]
    W_list = [1, 2, 5]
    pred = {eps: {} for eps in eps_list}
    om = {eps: {} for eps in eps_list}
    for eps in eps_list:
        # W=1 from §11.8 ladder (5 seeds [10835..10839])
        ref_rows = [v for (e, s), v in ref.items() if e == eps]
        pred[eps][1] = aggregate(ref_rows, "pred_gain")
        om[eps][1]   = aggregate(ref_rows, "om_gain")
        for W in [2, 5]:
            rows = kal.get((eps, W), [])
            pred[eps][W] = aggregate(rows, "pred_gain")
            om[eps][W]   = aggregate(rows, "om_gain")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    fig.suptitle(
        "PIN motion multi-window Kalman pooling",
        fontsize=12, fontweight="bold",
    )

    eps_color = {5.0: "C1", 20.0: "C2"}
    eps_label = {5.0: r"$\varepsilon=5$ (mid drift)", 20.0: r"$\varepsilon=20$ (deep drift)"}

    # ----- Panel A: pred_gain vs W -----
    ax = axes[0, 0]
    for eps in eps_list:
        means = np.array([pred[eps][W][0] for W in W_list])
        sds   = np.array([pred[eps][W][1] for W in W_list])
        ns    = [pred[eps][W][2] for W in W_list]
        ax.errorbar(W_list, means, yerr=sds,
                    fmt="o-", lw=2, markersize=10, capsize=5,
                    color=eps_color[eps],
                    label=f"{eps_label[eps]} (N={','.join(str(n) for n in ns)})")
    ax.axhline(0.30, color="gray", ls="--", lw=1, alpha=0.7)
    ax.text(5.1, 0.32, "P2 PASS (0.30)", fontsize=8, color="gray", ha="right")
    ax.set_xlabel("multi-window W (block-tridiag depth)")
    ax.set_ylabel(r"pred_gain $= 1 - \mathrm{MSE}_{cal}/\mathrm{MSE}_{uncal}$")
    ax.set_title("a   P2 — held-out probe prediction (PRIMARY)",
                 loc="left", fontsize=10, fontweight="bold")
    ax.set_xticks(W_list)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_ylim(0.4, 1.05)

    # ----- Panel B: om_gain vs W -----
    ax = axes[0, 1]
    for eps in eps_list:
        means = np.array([om[eps][W][0] for W in W_list])
        sds   = np.array([om[eps][W][1] for W in W_list])
        ns    = [om[eps][W][2] for W in W_list]
        ax.errorbar(W_list, means, yerr=sds,
                    fmt="o-", lw=2, markersize=10, capsize=5,
                    color=eps_color[eps],
                    label=f"{eps_label[eps]} (N={','.join(str(n) for n in ns)})")
    ax.axhline(0.20, color="gray", ls="--", lw=1, alpha=0.7)
    ax.text(5.1, 0.22, "P3 PASS (0.20)", fontsize=8, color="gray", ha="right")
    ax.axhline(0.0, color="black", ls=":", lw=0.8, alpha=0.5)
    ax.set_xlabel("multi-window W")
    ax.set_ylabel(r"om_gain (Yan-refinement output match)")
    ax.set_title("b   P3 — refinement trajectory match  ★ rescue at ε=5",
                 loc="left", fontsize=10, fontweight="bold")
    ax.set_xticks(W_list)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.annotate("",
                xy=(5, om[5.0][5][0]), xytext=(1, om[5.0][1][0]),
                arrowprops=dict(arrowstyle="->", color="C1", lw=1.5, alpha=0.7))
    ax.text(2.5, (om[5.0][1][0] + om[5.0][5][0]) / 2 + 0.05,
            f"+{om[5.0][5][0] - om[5.0][1][0]:.2f}\n(14× lift)",
            color="C1", fontsize=9, fontweight="bold", ha="center")

    # ----- Panel C: ε=5 per-seed scatter (W=1 → W=5) -----
    ax = axes[1, 0]
    overlap_seeds = sorted(set(s for (e, s) in ref.keys() if e == 5.0))
    for s in overlap_seeds:
        # W=1 from §11.8
        w1_pg = ref[(5.0, s)]["pred_gain"]
        w1_om = ref[(5.0, s)]["om_gain"]
        # W=5 from Nandi (must intersect)
        w5_rec = next((r for r in kal[(5.0, 5)] if r["seed"] == s), None)
        if w5_rec is None: continue
        ax.plot([1, 5], [w1_om, w5_rec["om_gain"]],
                "o-", color="C1", alpha=0.5, markersize=8)
        ax.text(5.05, w5_rec["om_gain"], f"s{s}", fontsize=7, va="center", alpha=0.7)
    ax.axhline(0.20, color="gray", ls="--", lw=1, alpha=0.5)
    ax.axhline(0.0, color="black", ls=":", lw=0.8, alpha=0.5)
    ax.set_xticks([1, 5])
    ax.set_xticklabels(["W=1", "W=5"])
    ax.set_ylabel("om_gain")
    ax.set_title("c   Paired per-seed lift at ε=5 (overlap N=5)",
                 loc="left", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.set_xlim(0.5, 5.6)

    # ----- Panel D: MPJPE triple at W=5 -----
    ax = axes[1, 1]
    width = 0.25
    eps_idx = np.arange(len(eps_list))
    triple_keys = ["mpjpe_uncal", "mpjpe_oracle", "mpjpe_cal"]
    triple_labels = ["uncal (= z_ref)", "oracle (= z_drifted)", "cal at W=5 (= μ_post)"]
    triple_colors = ["C7", "C2", "C0"]
    for i, (key, lab, col) in enumerate(zip(triple_keys, triple_labels, triple_colors)):
        means = []
        sds = []
        for eps in eps_list:
            rows = kal[(eps, 5)]
            vals = np.array([r[key] for r in rows])
            means.append(vals.mean()); sds.append(vals.std(ddof=1))
        ax.bar(eps_idx + (i - 1) * width, means, width, yerr=sds,
               color=col, label=lab, capsize=3, alpha=0.85)
    ax.set_xticks(eps_idx)
    ax.set_xticklabels([f"ε={int(e)}" for e in eps_list])
    ax.set_ylabel("MPJPE vs GT (m)")
    ax.set_title("d   MPJPE-vs-GT triple at W=5 (P4, reported not gated)",
                 loc="left", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    # Annotate cal≈oracle convergence
    for j, eps in enumerate(eps_list):
        rows = kal[(eps, 5)]
        cal_m = np.mean([r["mpjpe_cal"] for r in rows])
        orc_m = np.mean([r["mpjpe_oracle"] for r in rows])
        if abs(cal_m - orc_m) / max(orc_m, 1e-9) < 0.15:
            ax.annotate("cal $\\approx$ oracle",
                        xy=(j + width / 2, max(cal_m, orc_m)),
                        xytext=(j - 0.3, max(cal_m, orc_m) * 1.3),
                        fontsize=8, color="C0", fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="C0", lw=1))

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

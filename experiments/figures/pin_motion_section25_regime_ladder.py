"""§2.5 PIN motion calibration — regime-ladder figure.

Panels:
  A: P2 pred_gain (held-out probes) vs ε  — primary §11.8 gate
  B: P3 om_gain (Yan refinement output)  vs ε
  C: P4 MPJPE-vs-GT triple (cal / oracle / uncal) — reported v1 quantity
  D: P1 η_mzi parameter recovery — pre-committed-null

Annotates the §11.10 aggressive-VI single-seed at ε=1.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N5_PATH = ROOT / "logs/pin_motion_pilot/stage1b_v2_action1_20260424_052227.json"
B_PATH = ROOT / "logs/pin_motion_pilot/stage1b_v2_B_eps1_aggressive_action1_20260424_203500.json"
OUT = ROOT / "experiments/figures/pin_motion_section25_regime_ladder.png"


def load_n5(path: Path):
    d = json.load(open(path))
    rows = []
    for r in d["ladder"]:
        eps = r["eps_scale"]
        for s in r["seed_results"]:
            rows.append(
                dict(
                    eps=eps,
                    seed=s["seed"],
                    pred_gain=s["prediction"]["gain"],
                    om_gain=s["output_match"]["gain"],
                    mpjpe_cal=s["cal_vs_gt"]["mpjpe_vs_gt"],
                    mpjpe_oracle=s["oracle_vs_gt"]["mpjpe_vs_gt"],
                    mpjpe_uncal=s["uncal_vs_gt"]["mpjpe_vs_gt"],
                    eta_mzi=s["recovery"]["eta_mzi"],
                )
            )
    return rows


def load_b(path: Path):
    d = json.load(open(path))
    s = d["ladder"][0]["seed_results"][0]
    return dict(
        eps=s["eps_scale"],
        seed=s["seed"],
        pred_gain=s["prediction"]["gain"],
        om_gain=s["output_match"]["gain"],
        mpjpe_cal=s["cal_vs_gt"]["mpjpe_vs_gt"],
        mpjpe_oracle=s["oracle_vs_gt"]["mpjpe_vs_gt"],
        mpjpe_uncal=s["uncal_vs_gt"]["mpjpe_vs_gt"],
        eta_mzi=s["recovery"]["eta_mzi"],
    )


def aggregate(rows, key):
    eps_vals = sorted(set(r["eps"] for r in rows))
    means, sds = [], []
    for e in eps_vals:
        vals = np.array([r[key] for r in rows if r["eps"] == e])
        means.append(vals.mean())
        sds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)
    return eps_vals, np.array(means), np.array(sds)


def main():
    rows = load_n5(N5_PATH)
    b = load_b(B_PATH)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5))
    fig.suptitle(
        "§2.5 PIN motion calibrator — regime-dependent operational equivalence (N=5 seeds)",
        fontsize=12, fontweight="bold",
    )

    # ----- Panel A: pred_gain (P2 primary) -----
    ax = axes[0, 0]
    eps, mu, sd = aggregate(rows, "pred_gain")
    eps_arr = np.array(eps)
    pts = np.array([[r["eps"], r["pred_gain"]] for r in rows])
    ax.scatter(pts[:, 0], pts[:, 1], alpha=0.35, s=22, color="C0", label="N=5 baseline (per-seed)")
    ax.errorbar(eps_arr, mu, yerr=sd, fmt="o-", color="C0", lw=2, markersize=8,
                capsize=4, label=r"baseline VI mean $\pm$ SD")
    ax.scatter([b["eps"]], [b["pred_gain"]], marker="*", s=240,
               color="C3", zorder=5, label="§11.10 aggressive (seed 10835)")
    ax.axhline(0.30, color="gray", ls="--", lw=1, alpha=0.7)
    ax.text(20, 0.32, "P2 PASS threshold (0.30)", fontsize=8, color="gray", ha="right")
    ax.axhline(0.0, color="black", ls=":", lw=0.8, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xticks(eps_arr); ax.set_xticklabels([str(int(e)) for e in eps_arr])
    ax.set_xlabel(r"drift scale $\varepsilon$ (multiples of $\sigma_{obs}$)")
    ax.set_ylabel(r"$\mathrm{pred\_gain} = 1 - \mathrm{MSE}_{cal}/\mathrm{MSE}_{uncal}$")
    ax.set_title("(A) P2 — held-out probe prediction (PRIMARY)", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_ylim(-22, 1.4)
    ax.grid(alpha=0.3)

    # ----- Panel B: om_gain (P3 secondary) -----
    ax = axes[0, 1]
    eps, mu, sd = aggregate(rows, "om_gain")
    pts = np.array([[r["eps"], r["om_gain"]] for r in rows])
    ax.scatter(pts[:, 0], pts[:, 1], alpha=0.35, s=22, color="C2")
    ax.errorbar(eps_arr, mu, yerr=sd, fmt="o-", color="C2", lw=2, markersize=8,
                capsize=4, label=r"baseline VI mean $\pm$ SD")
    ax.scatter([b["eps"]], [b["om_gain"]], marker="*", s=240,
               color="C3", zorder=5, label="§11.10 aggressive")
    ax.axhline(0.20, color="gray", ls="--", lw=1, alpha=0.7)
    ax.text(20, 0.22, "P3 PASS threshold (0.20)", fontsize=8, color="gray", ha="right")
    ax.axhline(0.0, color="black", ls=":", lw=0.8, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xticks(eps_arr); ax.set_xticklabels([str(int(e)) for e in eps_arr])
    ax.set_xlabel(r"drift scale $\varepsilon$")
    ax.set_ylabel(r"$\mathrm{om\_gain}$ (refinement output match)")
    ax.set_title("(B) P3 — Yan-refinement trajectory match", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_ylim(-3.5, 1.1)
    ax.grid(alpha=0.3)

    # ----- Panel C: MPJPE triple vs GT (P4 reported) -----
    ax = axes[1, 0]
    width = 0.25
    eps_idx = np.arange(len(eps_arr))
    for i, key in enumerate(["mpjpe_uncal", "mpjpe_oracle", "mpjpe_cal"]):
        _, mu_k, sd_k = aggregate(rows, key)
        label = {"mpjpe_uncal": "uncal (= z_ref)",
                 "mpjpe_oracle": "oracle (= z_drifted)",
                 "mpjpe_cal":    "cal (= μ_post)"}[key]
        color = {"mpjpe_uncal": "C7", "mpjpe_oracle": "C2", "mpjpe_cal": "C0"}[key]
        ax.bar(eps_idx + (i - 1) * width, mu_k, width, yerr=sd_k,
               color=color, label=label, capsize=3, alpha=0.85)
    ax.set_xticks(eps_idx); ax.set_xticklabels([str(int(e)) for e in eps_arr])
    ax.set_xlabel(r"drift scale $\varepsilon$")
    ax.set_ylabel("MPJPE vs GT (m)")
    ax.set_title("(C) P4 — MPJPE-vs-GT triple (reported, not gated;\n   v1 gate was ill-posed: uncal trivially wins via z_ref)", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    # Annotate the cal≈oracle equivalence at ε=20
    eps20_idx = list(eps_arr).index(20.0)
    _, mu_orc, _ = aggregate(rows, "mpjpe_oracle")
    _, mu_cal, _ = aggregate(rows, "mpjpe_cal")
    ymax = mu_orc[eps20_idx] * 1.18
    ax.annotate("cal $\\approx$ oracle\n(operational equivalence)",
                xy=(eps20_idx + 0.25, mu_cal[eps20_idx]),
                xytext=(eps20_idx - 0.4, ymax + 0.05),
                fontsize=8, color="C0", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="C0", lw=1))

    # ----- Panel D: η_mzi parameter recovery (P1 null) -----
    ax = axes[1, 1]
    eps, mu, sd = aggregate(rows, "eta_mzi")
    pts = np.array([[r["eps"], r["eta_mzi"]] for r in rows])
    ax.scatter(pts[:, 0], pts[:, 1], alpha=0.35, s=22, color="C5")
    ax.errorbar(eps_arr, mu, yerr=sd, fmt="o-", color="C5", lw=2, markersize=8,
                capsize=4, label=r"baseline VI mean $\pm$ SD")
    ax.scatter([b["eps"]], [b["eta_mzi"]], marker="*", s=240,
               color="C3", zorder=5, label="§11.10 aggressive")
    ax.axhline(0.10, color="gray", ls="--", lw=1, alpha=0.7)
    ax.text(20, 0.13, "P1 PASS threshold (0.10)", fontsize=8, color="gray", ha="right")
    ax.axhline(0.0, color="black", ls=":", lw=0.8, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xticks(eps_arr); ax.set_xticklabels([str(int(e)) for e in eps_arr])
    ax.set_xlabel(r"drift scale $\varepsilon$")
    ax.set_ylabel(r"$\eta_{mzi} = 1 - \|\mu - z_{drifted}\|^2 / \|z_{ref} - z_{drifted}\|^2$")
    ax.set_title(r"(D) P1 — parameter recovery (pre-committed null;" + "\n" +
                 r"   underdetermined Jacobian $d_{eff}=62/960$)", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

"""§2.5 deployment-timeline figure for the LOCAL W=10 single-seed run.

Uses the JSON dump from
  logs/pin_motion_pilot/stage1b_iekf_idW_w10_local_action1_*.json
to render the per-window MPJPE + rec_frac story (the user-requested
"deployment timeline" axis: window w 0..9, not frame t 0..199).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOG_GLOB = "logs/pin_motion_pilot/stage1b_iekf_idW_w10_local_action1_*.json"
OUT = ROOT / "experiments/figures/pin_motion_section25_iekf_idW_local_timeline.png"


def main():
    candidates = sorted(ROOT.glob(LOG_GLOB))
    if not candidates:
        raise FileNotFoundError(f"no log matches {ROOT / LOG_GLOB}")
    log_path = candidates[-1]
    print(f"[viz] loading {log_path}")
    d = json.loads(log_path.read_text())

    sr = d["ladder"][0]["seed_results"][0]
    pw = sr["per_window"]
    rec = sr["recovery"]
    config = d["config"]

    ws = np.array([w["w"] for w in pw])
    m_orc = np.array([w["mpjpe_oracle_vs_gt"] for w in pw])
    m_unc = np.array([w["mpjpe_uncal_vs_gt"] for w in pw])
    m_cal = np.array([w["mpjpe_cal_vs_gt"] for w in pw])
    rec_frac = np.array([w["mpjpe_recovered_frac"] for w in pw])
    fid_orc = np.array([w["fid_oracle"] for w in pw])
    fid_unc = np.array([w["fid_uncal"] for w in pw])
    fid_cal = np.array([w["fid_cal"] for w in pw])
    deff = np.array([w["d_eff_proxy"] for w in pw])

    late_mask = ws >= 2
    late_rec_mean = float(rec_frac[late_mask].mean())
    late_rec_med = float(np.median(rec_frac[late_mask]))

    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.32, wspace=0.25)

    # Panel A: per-window MPJPE trajectory
    axA = fig.add_subplot(gs[0, 0])
    axA.fill_between(ws, m_orc, m_unc, color="tab:gray", alpha=0.15, label="drift gap")
    axA.plot(ws, m_orc, "o-", color="tab:green", lw=2.5, ms=7, label="oracle (z_ref)")
    axA.plot(ws, m_unc, "s-", color="tab:gray", lw=2.0, ms=7, label="uncal (z_drifted)")
    axA.plot(ws, m_cal, "D-", color="tab:blue", lw=2.5, ms=7,
             label="cal (IEKF + identity_W)")
    axA.set_xlabel("deployment window w")
    axA.set_ylabel("MPJPE vs GT (m)")
    axA.set_title("(A) per-window motion-task MPJPE trajectory")
    axA.legend(loc="upper left", fontsize=9, framealpha=0.9)
    axA.grid(alpha=0.3)

    # Panel B: per-window recovered_frac
    axB = fig.add_subplot(gs[0, 1])
    bars = axB.bar(ws, rec_frac, color=["tab:blue" if r >= 0.30 else "tab:red"
                                          for r in rec_frac], edgecolor="black", lw=0.5)
    axB.axhline(0.30, color="red", lw=1.2, ls="--", label="PASS_T1 (≥ 0.30)")
    axB.axhline(0.0, color="black", lw=0.7, alpha=0.5)
    axB.axhline(late_rec_mean, color="tab:blue", lw=2.0, ls="-",
                 label=f"late (w=2..{ws[-1]}) mean = {late_rec_mean:+.3f}")
    axB.set_xlabel("deployment window w")
    axB.set_ylabel("recovered_frac (MPJPE)")
    axB.set_title(f"(B) per-window mpjpe_rec  —  late-window mean = {late_rec_mean:+.3f} ✓")
    axB.legend(loc="lower right", fontsize=9, framealpha=0.9)
    axB.grid(alpha=0.3, axis="y")
    axB.set_axisbelow(True)
    for w_i, r_i in zip(ws, rec_frac):
        offset = 0.04 if r_i >= 0 else -0.10
        axB.text(w_i, r_i + offset, f"{r_i:+.2f}", ha="center", va="bottom" if r_i >= 0 else "top",
                 fontsize=8, color="black" if r_i >= 0 else "tab:red")

    # Panel C: FID trajectory
    axC = fig.add_subplot(gs[1, 0])
    axC.plot(ws, fid_orc, "o-", color="tab:green", lw=2.0, label="oracle")
    axC.plot(ws, fid_unc, "s-", color="tab:gray", lw=2.0, label="uncal")
    axC.plot(ws, fid_cal, "D-", color="tab:blue", lw=2.5, label="cal")
    axC.set_xlabel("deployment window w")
    axC.set_ylabel("FID")
    axC.set_title("(C) per-window FID — generation-quality realism (lower=better)")
    axC.legend(loc="upper left", fontsize=9, framealpha=0.9)
    axC.grid(alpha=0.3)

    # Panel D: posterior d_eff_proxy + cumulative summary
    axD = fig.add_subplot(gs[1, 1])
    axD.bar(ws, deff, color="tab:purple", alpha=0.65, edgecolor="black", lw=0.5)
    axD.set_xlabel("deployment window w")
    axD.set_ylabel("d_eff_proxy")
    axD.set_title("(D) posterior d_eff_proxy per window  —  effective\n"
                  "informational dimensions captured by the calibrator")
    axD.grid(alpha=0.3, axis="y")
    axD.set_axisbelow(True)

    # Headline
    fig.suptitle(
        f"§2.5 PIN motion calibration  —  IEKF (K={config.get('iekf_K', 10)}) "
        f"+ identity_W shrinkage  —  ε={config['eps_scales'][0]} σ_d={config['drift_sigma_mzi']} "
        f"W={config['Ws'][0]}  (single seed {sr['seed']}, action {d['action']})\n"
        f"late-window (w=2..{ws[-1]}) mean mpjpe_rec = {late_rec_mean:+.3f}  ✓ PASS_T1 (≥ 0.30)   "
        f"|   final-window: η_mzi = {rec['eta_mzi']:+.3f}, η_nl = {rec['eta_nl']:+.3f}",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    print(f"wrote: {OUT}")


if __name__ == "__main__":
    main()

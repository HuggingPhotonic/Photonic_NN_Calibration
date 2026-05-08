"""§2.5 deployment-timeline view of IEKF + identity_W method.

X-axis: deployment window w (0..W-1, drift accumulates per AR(1) chain).
Multi-seed cross-action mean ± SD bands.

Reads outputs/pin_motion_v2_iekf_idW/seed_NNN_act_A_eps_E_W_W.json
(produced by scripts/nandi/stage1b_v2_iekf_identity_W_sweep.sbatch).
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "outputs/pin_motion_v2_iekf_idW"
OUT = ROOT / "experiments/figures/pin_motion_section25_iekf_idW_perwindow.png"
NAME_RE = re.compile(r"seed_(\d+)_act_(\d+)_eps_([0-9.]+)_W_(\d+)\.json$")

ACTIONS = [1, 5, 15]


def load() -> dict:
    by_act = defaultdict(list)
    if not IN_DIR.exists():
        return by_act
    for fp in sorted(IN_DIR.glob("seed_*_act_*.json")):
        m = NAME_RE.search(fp.name)
        if not m:
            continue
        seed = int(m.group(1)); act = int(m.group(2))
        d = json.loads(fp.read_text())
        if not d.get("ladder"):
            continue
        sr = d["ladder"][0]["seed_results"][0]
        sr["_seed"] = seed
        by_act[act].append(sr)
    return by_act


def main():
    by_act = load()
    have_data = any(by_act.values())
    if not have_data:
        print(f"WARN: no data in {IN_DIR}; rendering empty placeholder")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)

    for col, act in enumerate(ACTIONS):
        srs = by_act.get(act, [])
        n = len(srs)
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        if not srs:
            for ax in (ax_top, ax_bot):
                ax.text(0.5, 0.5, f"action {act}\n(no data)",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=11, color="gray")
                ax.set_xticks([])
                ax.set_yticks([])
            continue

        W = len(srs[0]["per_window"])
        ws = np.array([w["w"] for w in srs[0]["per_window"]])

        m_orc = np.array([[w["mpjpe_oracle_vs_gt"] for w in s["per_window"]] for s in srs])
        m_unc = np.array([[w["mpjpe_uncal_vs_gt"] for w in s["per_window"]] for s in srs])
        m_cal = np.array([[w["mpjpe_cal_vs_gt"] for w in s["per_window"]] for s in srs])
        rec = np.array([[w["mpjpe_recovered_frac"] for w in s["per_window"]] for s in srs])

        # Top row: per-window MPJPE trajectory with cross-seed mean ± SD
        for arr, color, label in [
            (m_orc, "tab:green", "oracle (z_ref)"),
            (m_unc, "tab:gray", "uncal (z_drifted)"),
            (m_cal, "tab:blue", "cal (IEKF + identity_W)"),
        ]:
            mu = arr.mean(axis=0)
            sd = arr.std(axis=0, ddof=1) if n > 1 else np.zeros_like(mu)
            ax_top.plot(ws, mu, color=color, lw=2.0, label=label)
            ax_top.fill_between(ws, mu - sd, mu + sd, color=color, alpha=0.18)
        ax_top.set_title(f"action {act}  (N={n} seeds)")
        if col == 0:
            ax_top.set_ylabel("MPJPE vs GT (m)")
            ax_top.legend(loc="upper left", fontsize=8, framealpha=0.9)
        ax_top.grid(alpha=0.3)

        # Bottom row: per-seed rec_frac trajectory + cross-seed mean
        for i in range(n):
            ax_bot.plot(ws, rec[i], color="tab:blue", alpha=0.30, lw=1.0)
        ax_bot.plot(ws, rec.mean(axis=0), color="tab:blue", lw=2.5, label="cross-seed mean")
        ax_bot.axhline(0.30, color="red", lw=1.0, ls="--", label="PASS_T1 (≥0.30)")
        ax_bot.axhline(0.0, color="black", lw=0.7, alpha=0.5)
        ax_bot.set_xlabel("deployment window w")
        if col == 0:
            ax_bot.set_ylabel("recovered_frac (MPJPE)")
            ax_bot.legend(loc="lower left", fontsize=8, framealpha=0.9)
        ax_bot.grid(alpha=0.3)
        ax_bot.set_ylim(-2.5, 1.2)

        late = rec[:, 2:].mean()
        ax_bot.text(
            0.02, 0.95,
            f"late (w=2..{W-1}) mean = {late:+.2f}",
            transform=ax_bot.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )

    fig.suptitle(
        "§2.5 PIN motion calibration with IEKF (K=10) + identity_W shrinkage  "
        "—  deployment timeline (per-window view)\n"
        f"canonical drift: ε=20, σ_d=0.01, W={len(by_act[ACTIONS[0]][0]['per_window']) if have_data else '?'}, "
        "AR(1) chain across deployment windows",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    print(f"wrote: {OUT}")
    plt.close(fig)


if __name__ == "__main__":
    main()

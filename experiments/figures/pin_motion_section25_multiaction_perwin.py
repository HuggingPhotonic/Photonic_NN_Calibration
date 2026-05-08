"""§2.5 canonical multi-action × per-window figure (N=5 × 3 actions, ε=20 σ=0.01 W=10).

Story (per-multi-seed N=5 result):
- pred_recovered_frac (output-space probe predictions) is consistently positive
  across all 3 actions and 5 seeds (+0.37 / +0.37 / +0.53).
- mpjpe_recovered_frac (motion output) is high-variance and unstable cross-seed.
- η_mzi (param-space recovery) ≈ -0.65: parameters non-identifiable (NN
  symmetry); operational equivalence story.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "outputs/pin_motion_v2_ma_pw_e20"
OUT = ROOT / "experiments/figures/pin_motion_section25_multiaction_perwin.png"
NAME_RE = re.compile(r"seed_(\d+)_act_(\d+)_eps_([0-9.]+)_W_(\d+)\.json$")

ACTIONS = [1, 5, 15]
ACT_LABEL = {1: "action 1", 5: "action 5", 15: "action 15"}


def load() -> dict:
    by_act = defaultdict(list)
    for fp in sorted(IN_DIR.glob("seed_*_act_*.json")):
        m = NAME_RE.search(fp.name)
        if not m:
            continue
        d = json.loads(fp.read_text())
        sr = d["ladder"][0]["seed_results"][0]
        sr["_seed"] = int(m.group(1))
        by_act[int(m.group(2))].append(sr)
    return by_act


def main() -> None:
    by_act = load()

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)

    for col, act in enumerate(ACTIONS):
        srs = by_act.get(act, [])
        n = len(srs)
        # extract per-window arrays (n_seeds, W)
        W = len(srs[0]["per_window"])
        ws = np.array([w["w"] for w in srs[0]["per_window"]])
        m_orc = np.array([[w["mpjpe_oracle_vs_gt"] for w in s["per_window"]] for s in srs])
        m_unc = np.array([[w["mpjpe_uncal_vs_gt"] for w in s["per_window"]] for s in srs])
        m_cal = np.array([[w["mpjpe_cal_vs_gt"] for w in s["per_window"]] for s in srs])
        rec = np.array([[w["mpjpe_recovered_frac"] for w in s["per_window"]] for s in srs])

        # row 0: MPJPE trajectory (oracle / uncal / cal), cross-seed mean ± SD
        ax = axes[0, col]
        for arr, color, label in [
            (m_orc, "tab:green", "oracle (z_ref)"),
            (m_unc, "tab:gray", "uncal (z_drifted)"),
            (m_cal, "tab:blue", "cal (basis-shrink)"),
        ]:
            mu = arr.mean(axis=0)
            sd = arr.std(axis=0, ddof=1)
            ax.plot(ws, mu, color=color, lw=2.0, label=label)
            ax.fill_between(ws, mu - sd, mu + sd, color=color, alpha=0.18)
        ax.set_title(f"{ACT_LABEL[act]}  (N={n})")
        ax.set_ylabel("MPJPE vs GT" if col == 0 else "")
        ax.grid(alpha=0.3)
        if col == 0:
            ax.legend(loc="upper left", fontsize=8, framealpha=0.85)

        # row 1: per-seed rec_frac trajectory + cross-seed mean
        ax = axes[1, col]
        for i in range(n):
            ax.plot(ws, rec[i], color="tab:blue", alpha=0.30, lw=1.0)
        ax.plot(ws, rec.mean(axis=0), color="tab:blue", lw=2.5, label="cross-seed mean")
        ax.axhline(0.30, color="red", lw=1.0, ls="--", label="PASS_T1 (≥ 0.30)")
        ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
        ax.set_xlabel("deployment window w")
        ax.set_ylabel("recovered_frac (MPJPE)" if col == 0 else "")
        ax.grid(alpha=0.3)
        late = rec[:, 2:].mean()
        ax.text(
            0.02, 0.95,
            f"late (w=2..9) mean = {late:+.2f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )
        if col == 0:
            ax.legend(loc="lower left", fontsize=8, framealpha=0.85)
        ax.set_ylim(-2.5, 1.2)

    fig.suptitle(
        "§2.5 PIN motion calibration (canonical ε=20 σ=0.01 W=10)  —  "
        "Cross-seed N=5 × 3 actions:  motion-output rec_frac is unstable; "
        "operational-equivalence on probe predictions is consistent (+0.37 to +0.53)",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"wrote: {OUT}")
    plt.close(fig)


if __name__ == "__main__":
    main()

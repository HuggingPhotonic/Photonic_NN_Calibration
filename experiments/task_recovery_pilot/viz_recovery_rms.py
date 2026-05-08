"""Head-to-head visualisation: identity vs anchor-46 per-window diagnostics.

Panels (single figure, 2×2 grid):
  (a) Recovery ratio per window — bars, identity vs anchor-46. Baseline = 0.
  (b) Accuracy curves — oracle / uncal / cal, identity vs anchor-46.
  (c) rms_residual (|z_hat − z_true|) per window.
  (d) Shrinkage weight w̄ per window (θ and φ split).

Reads the per-seed JSON for each bank and aligns on `window`.

Usage:
    python -m experiments.task_recovery_pilot.viz_recovery_rms \
        --identity outputs/task_recovery_hybrid_kscan/seed_000_K001.json \
        --anchor46 outputs/task_recovery_hybrid_k46/seed_000.json \
        --out-dir outputs/task_recovery_hybrid_k46 \
        --n-windows 10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(p: Path, n_windows: int) -> list[dict]:
    recs = json.loads(Path(p).read_text())
    return [r for r in recs if int(r["window"]) < n_windows]


def _col(recs, key, default=np.nan):
    return np.asarray([r.get(key, default) if r.get(key) is not None else default
                       for r in recs], dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--identity", type=Path, required=True)
    ap.add_argument("--anchor46", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-windows", type=int, default=10)
    ap.add_argument("--identity-label", type=str, default="Identity (K=16)")
    ap.add_argument("--anchor46-label", type=str, default="Anchor-46 phase-diverse")
    args = ap.parse_args()

    id_recs = _load(args.identity, args.n_windows)
    a46_recs = _load(args.anchor46, args.n_windows)

    w = np.arange(args.n_windows)
    id_recov = _col(id_recs, "recovery_ratio")
    a46_recov = _col(a46_recs, "recovery_ratio")
    id_rms = _col(id_recs, "rms_residual")
    a46_rms = _col(a46_recs, "rms_residual")
    id_wmean = _col(id_recs, "w_mean")
    a46_wmean = _col(a46_recs, "w_mean")
    id_wth = _col(id_recs, "w_theta_mean")
    id_wph = _col(id_recs, "w_phi_mean")
    a46_wth = _col(a46_recs, "w_theta_mean")
    a46_wph = _col(a46_recs, "w_phi_mean")

    id_oracle = _col(id_recs, "acc_oracle")
    id_uncal = _col(id_recs, "acc_uncal")
    id_cal = _col(id_recs, "acc_cal")
    a46_oracle = _col(a46_recs, "acc_oracle")
    a46_uncal = _col(a46_recs, "acc_uncal")
    a46_cal = _col(a46_recs, "acc_cal")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)

    # (a) Recovery per window — bars.
    ax = axes[0, 0]
    width = 0.38
    xs = np.arange(args.n_windows)
    def mask(a): return np.where(np.isnan(a), 0.0, a)
    ax.bar(xs - width/2, mask(id_recov), width=width, color="#d62728",
           label=args.identity_label, alpha=0.82)
    ax.bar(xs + width/2, mask(a46_recov), width=width, color="#1f77b4",
           label=args.anchor46_label, alpha=0.82)
    # Hatched bars where FLOOR (recov = nan).
    for i in range(args.n_windows):
        if np.isnan(id_recov[i]):
            ax.bar(xs[i] - width/2, 0.02, width=width, color="grey", alpha=0.4, hatch="///", linewidth=0)
        if np.isnan(a46_recov[i]):
            ax.bar(xs[i] + width/2, 0.02, width=width, color="grey", alpha=0.4, hatch="///", linewidth=0)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axhline(1, color="green", linestyle=":", linewidth=0.8, label="Oracle ceiling")
    ax.set_xlabel("Deployment window")
    ax.set_ylabel("Recovery ratio (cal − uncal) / (oracle − uncal)")
    ax.set_title("(a) Per-window recovery — identity vs anchor-46")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)

    # (b) Accuracy curves.
    ax = axes[0, 1]
    ax.plot(w, id_oracle, color="green", linestyle=":", linewidth=1.5, label="Ideal hardware")
    ax.plot(w, id_uncal, color="#d62728", linewidth=1.4, marker="o", markersize=4,
            label=f"Uncal ({args.identity_label[:4]})")
    ax.plot(w, id_cal, color="#d62728", linestyle="-", linewidth=2, marker="s",
            alpha=0.6, label=f"Cal ({args.identity_label})")
    ax.plot(w, a46_cal, color="#1f77b4", linestyle="-", linewidth=2, marker="^",
            label=f"Cal ({args.anchor46_label})")
    ax.set_xlabel("Deployment window")
    ax.set_ylabel("Test accuracy")
    ax.set_title("(b) Accuracy trajectory")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)

    # (c) rms_residual.
    ax = axes[1, 0]
    ax.plot(w, id_rms, color="#d62728", linewidth=2, marker="o", label=args.identity_label)
    ax.plot(w, a46_rms, color="#1f77b4", linewidth=2, marker="^", label=args.anchor46_label)
    ax.set_xlabel("Deployment window")
    ax.set_ylabel("rms( z_hat − z_true )  [rad]")
    ax.set_title("(c) Posterior residual in parameter space")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (d) Shrinkage weight split.
    ax = axes[1, 1]
    ax.plot(w, id_wth, color="#d62728", linewidth=1.5, linestyle=":",
            marker="o", label=f"θ-block ({args.identity_label})")
    ax.plot(w, id_wph, color="#d62728", linewidth=1.5, linestyle="--",
            marker="s", label=f"φ-block ({args.identity_label})")
    ax.plot(w, a46_wth, color="#1f77b4", linewidth=1.5, linestyle=":",
            marker="^", label=f"θ-block ({args.anchor46_label})")
    ax.plot(w, a46_wph, color="#1f77b4", linewidth=1.5, linestyle="--",
            marker="d", label=f"φ-block ({args.anchor46_label})")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Deployment window")
    ax.set_ylabel("Shrinkage weight w̄  (0=ignore posterior, 1=trust it)")
    ax.set_title("(d) James-Stein shrinkage weight, per block")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    fig.suptitle("§2.3 closed-loop diagnostics — identity vs phase-diverse probes", fontsize=12)
    out_pdf = args.out_dir / "recovery_rms_compare.pdf"
    out_png = args.out_dir / "recovery_rms_compare.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=150)
    print(f"wrote {out_pdf}")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()

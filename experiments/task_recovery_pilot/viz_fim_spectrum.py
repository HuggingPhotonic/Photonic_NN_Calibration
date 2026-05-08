"""FIM spectrum / overlap visualisation for §2.3 supplementary.

Reads the diag_fim_probe_bank_sweep_w{window:03d}.json artefacts and produces
a 3-panel figure:
  (a) ρ_top(k) — Wasserstein-style overlap of top-k task-Hessian eigenvectors
      with FIM null-space, for k ∈ {5, 10, 20, 40}, three probe banks.
  (b) Top-5 FIM eigenvalue spectrum — bar chart, identifies leading modes.
  (c) Rank / d + ρ_top(10) summary table inside the figure.

Usage:
    python -m experiments.task_recovery_pilot.viz_fim_spectrum \
        --diag-json outputs/task_recovery_hybrid_kscan/diag_fim_probe_bank_sweep_w020.json \
                    outputs/task_recovery_hybrid_kscan/diag_fim_probe_bank_sweep_w029.json \
        --out-dir outputs/task_recovery_hybrid_kscan
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BANK_ORDER = ["identity-16", "anchor-46", "adjacent-46"]
BANK_COLOUR = {
    "identity-16": "#d62728",
    "anchor-46":   "#1f77b4",
    "adjacent-46": "#2ca02c",
}
BANK_LABEL = {
    "identity-16": "Identity (K=16)",
    "anchor-46":   "Anchor-46  (Prop. 1)",
    "adjacent-46": "Adjacent-46",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-json", type=Path, nargs="+", required=True,
                    help="One or more diag_fim_probe_bank_sweep_wXXX.json files.")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    payloads = [json.loads(p.read_text()) for p in args.diag_json]
    windows = [int(d["window"]) for d in payloads]
    n_windows = len(payloads)

    fig, axes = plt.subplots(
        n_windows, 3, figsize=(13.5, 3.6 * n_windows + 0.6),
        constrained_layout=True,
    )
    if n_windows == 1:
        axes = axes.reshape(1, 3)

    for row, (payload, w) in enumerate(zip(payloads, windows)):
        banks = payload["banks"]
        d_params = payload["n_params"]

        # --- (a) ρ_top(k) curves --------------------------------------------
        ax = axes[row, 0]
        ks = None
        for name in BANK_ORDER:
            if name not in banks:
                continue
            rho = banks[name]["rho_per_k_top"]
            ks_i = sorted(int(k) for k in rho.keys())
            vals = [rho[str(k)] for k in ks_i]
            if ks is None:
                ks = ks_i
            ax.plot(ks_i, vals, marker="o", linewidth=1.8,
                    color=BANK_COLOUR[name], label=BANK_LABEL[name])
        ax.set_yscale("log")
        ax.set_xlabel("Top-k task Hessian eigenvectors")
        ax.set_ylabel(r"$\rho_{\mathrm{top}}(k)$ (task-FIM null overlap)")
        ax.set_title(f"(a) w={w} — task-direction unobservability")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, loc="best")

        # --- (b) Top-5 FIM eigenvalue bar chart ------------------------------
        ax = axes[row, 1]
        width = 0.27
        xs = np.arange(5)
        for i, name in enumerate(BANK_ORDER):
            if name not in banks:
                continue
            lam = banks[name]["lam_FIM_top5"]
            ax.bar(xs + (i - 1) * width, lam, width=width,
                   color=BANK_COLOUR[name], alpha=0.85,
                   label=BANK_LABEL[name])
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"$\\lambda_{{{i+1}}}$" for i in xs])
        ax.set_ylabel("FIM eigenvalue (log)")
        ax.set_title(f"(b) w={w} — leading FIM spectrum")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3, axis="y")

        # --- (c) Summary table -----------------------------------------------
        ax = axes[row, 2]
        ax.axis("off")
        cell_text = []
        for name in BANK_ORDER:
            if name not in banks:
                continue
            b = banks[name]
            rho10 = b["rho_per_k_top"]["10"]
            cell_text.append([
                name,
                f"{b['n_probes']}",
                f"{b['rank_FIM']}/{d_params}",
                f"{rho10:.4f}",
                f"{b['lam_FIM_top5'][0]:.0f}",
                f"{b['lam_FIM_bot5'][0]:.2e}",
            ])
        cols = ["bank", "K", "rank/d", r"$\rho(10)$", r"$\lambda_{F,\max}$", r"$\lambda_{F,\min}$"]
        tbl = ax.table(cellText=cell_text, colLabels=cols,
                       loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1, 1.4)
        ax.set_title(f"(c) w={w} — diagnostics", fontsize=10)

    fig.suptitle(r"§2.3 FIM geometry — phase-diverse probes remove the task-direction ceiling",
                 fontsize=12)
    out_pdf = args.out_dir / "fim_spectrum.pdf"
    out_png = args.out_dir / "fim_spectrum.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=150)
    print(f"wrote {out_pdf}")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()

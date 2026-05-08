"""Multi-start VI basin-structure visualisation for §2.3 supplementary.

Reads diag_vi_multistart_offline_wXXX.json artefacts from identity and
anchor-46 runs, produces a 2-panel figure:
  (a) Scatter of (post→true rms) vs (final ELBO) across 10 random restarts
      + anchor (deterministic start from prior.mean). Basin region shaded.
  (b) Landing-fraction bar chart (% of restarts in basin).

Usage:
    python -m experiments.task_recovery_pilot.viz_vi_multistart \
        --identity-json outputs/task_recovery_hybrid_kscan/diag_vi_multistart_offline_w020.json \
        --anchor-json   outputs/task_recovery_hybrid_k46/diag_vi_multistart_offline_w009.json \
        --out-dir       outputs/_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BANK_COLOUR = {"identity": "#d62728", "anchor": "#1f77b4"}
BANK_LABEL = {"identity": "Identity (K=16)", "anchor": "Anchor-46 (Prop. 1)"}


def _load(p: Path) -> dict:
    return json.loads(p.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--identity-json", type=Path, required=True)
    ap.add_argument("--anchor-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    payloads = {"identity": _load(args.identity_json),
                "anchor":   _load(args.anchor_json)}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)

    # (a) Scatter: post→true rms vs ELBO
    ax = axes[0]
    basin_rms = payloads["identity"]["basin_rms_thresh"]
    basin_elbo = payloads["identity"]["basin_elbo_thresh"]
    xmin = 0
    xmax = 0
    ymin = np.inf; ymax = -np.inf
    for tag, payload in payloads.items():
        anc = payload["anchor"]
        restarts = payload["random_starts"]
        rms = [r["post_rms_vs_true"] for r in restarts]
        elbos = [r["final_elbo"] for r in restarts]
        ax.scatter(rms, elbos, color=BANK_COLOUR[tag], alpha=0.75,
                   s=50, label=f"{BANK_LABEL[tag]} (random restart)",
                   edgecolors="black", linewidths=0.5)
        # Anchor (star marker).
        ax.scatter([anc["post_rms_vs_true"]], [anc["final_elbo"]],
                   color=BANK_COLOUR[tag], marker="*", s=320,
                   edgecolors="black", linewidths=1.0,
                   label=f"{BANK_LABEL[tag]} (prior.mean anchor)")
        xmax = max(xmax, max(rms + [anc["post_rms_vs_true"]]))
        ymin = min(ymin, min(elbos + [anc["final_elbo"]]))
        ymax = max(ymax, max(elbos + [anc["final_elbo"]]))
    # Shade basin region.
    ax.axvspan(0, basin_rms, color="green", alpha=0.08, zorder=0)
    ax.axhline(basin_elbo, color="green", linestyle=":", linewidth=0.8,
               label=f"basin ELBO ≥ {basin_elbo:.0f}")
    ax.axvline(basin_rms, color="green", linestyle=":", linewidth=0.8,
               label=f"basin rms ≤ {basin_rms:.2f}")
    ax.set_xlabel(r"Posterior mean vs truth ( rms in rad )")
    ax.set_ylabel("Final ELBO")
    ax.set_title("(a) VI basin structure — 10 random restarts per bank")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(True, alpha=0.3)

    # (b) Landing fraction bars.
    ax = axes[1]
    tags = ["identity", "anchor"]
    xs = np.arange(len(tags))
    fracs = [payloads[t]["landing_fraction"] for t in tags]
    ax.bar(xs, fracs, color=[BANK_COLOUR[t] for t in tags], alpha=0.85,
           edgecolor="black", linewidth=0.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(xs)
    ax.set_xticklabels([BANK_LABEL[t] for t in tags])
    ax.set_ylabel(r"Landing fraction  (basin rms ≤ $\epsilon$ AND ELBO ≥ $\tau$)")
    ax.set_title("(b) Fraction of restarts reaching basin")
    ax.grid(True, axis="y", alpha=0.3)
    for i, f in enumerate(fracs):
        ax.text(i, f + 0.02, f"{f:.0%}", ha="center", fontsize=10)

    # Verdict annotations
    id_w = payloads["identity"]["window"]
    a_w = payloads["anchor"]["window"]
    fig.suptitle(f"§2.3 VI basin structure — identity (w={id_w}) vs anchor-46 (w={a_w})",
                 fontsize=12)
    out_pdf = args.out_dir / "vi_multistart.pdf"
    out_png = args.out_dir / "vi_multistart.png"
    fig.savefig(out_pdf); fig.savefig(out_png, dpi=150)
    print(f"wrote {out_pdf}")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()

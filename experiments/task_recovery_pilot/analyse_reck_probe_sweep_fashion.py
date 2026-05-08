"""§2.4 stability sub-result: Reck Fashion-MNIST probe-pool sweep verification.

Re-aggregates the now-complete reck_s23sidecar_fashion sweep (12 seeds × 5 P
values × 3 priors) and verifies the paper-quoted "+0.110 to +0.165" Reck
FAB-Weak band and "p ≤ 5e-4 every cell" claim against the data after the
job 31603 TIMEOUT-rerun gaps were filled.

Outputs
-------
1. experiments/figures/reck_probe_sweep_fashion_summary.json
2. experiments/figures/reck_probe_sweep_fashion_FAB_Weak.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "figures"))
from _paper_style import apply_paper_style, ROLE_COLORS  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

PRIORS = ("fab", "weak", "noprior")
P_LIST = (50, 100, 250, 500, 1000)


def _load_cell(root: Path, prior: str, p_pool: int) -> np.ndarray:
    cell = root / prior / "gaingrid_1p0" / f"adapt_probes_P{p_pool}_sel-greedy" / "w50"
    files = sorted(cell.glob("seed_*.json"))
    if not files:
        raise FileNotFoundError(str(cell))
    seeds = [json.loads(f.read_text()) for f in files]
    n_w = max(len(s) for s in seeds)
    arr = np.full((len(seeds), n_w), np.nan)
    for i, s in enumerate(seeds):
        for j, rec in enumerate(s):
            arr[i, j] = rec.get("acc_cal", np.nan)
    return arr


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path,
                   default=REPO_ROOT / "_remote_data" / "reck_s23sidecar_fashion")
    p.add_argument("--out-fig", type=Path,
                   default=REPO_ROOT / "experiments" / "figures" / "reck_probe_sweep_fashion_FAB_Weak")
    p.add_argument("--out-json", type=Path,
                   default=REPO_ROOT / "experiments" / "figures" / "reck_probe_sweep_fashion_summary.json")
    p.add_argument("--w-terminal", type=int, default=49)
    args = p.parse_args()

    apply_paper_style()

    summary = {"by_pool": {}}
    fab_means, weak_means, deltas, ci_lo, ci_hi, wp = [], [], [], [], [], []

    for P_pool in P_LIST:
        cells = {}
        for pr in PRIORS:
            try:
                cells[pr] = _load_cell(args.root, pr, P_pool)
                n_seeds = cells[pr].shape[0]
                print(f"[P={P_pool} {pr}] n_seeds={n_seeds}")
            except FileNotFoundError as e:
                print(f"[P={P_pool} {pr}] MISSING: {e}", file=sys.stderr)
                cells[pr] = None
        if cells["fab"] is None or cells["weak"] is None:
            continue
        fab_term = cells["fab"][:, args.w_terminal]
        weak_term = cells["weak"][:, args.w_terminal]
        diff = fab_term - weak_term
        diff = diff[~np.isnan(diff)]
        wstat = stats.wilcoxon(diff, alternative="greater") if diff.size >= 2 else None
        # bootstrap 95% CI on the paired-Δ mean
        rng = np.random.default_rng(0)
        boot = np.array([rng.choice(diff, diff.size, replace=True).mean() for _ in range(2000)])
        lo, hi = np.percentile(boot, [2.5, 97.5])

        block = {
            "P_pool": P_pool,
            "n_paired_seeds": int(diff.size),
            "fab_terminal_mean": float(np.nanmean(fab_term)),
            "weak_terminal_mean": float(np.nanmean(weak_term)),
            "delta_mean": float(np.mean(diff)),
            "delta_std": float(np.std(diff, ddof=1)),
            "delta_ci95_lo": float(lo),
            "delta_ci95_hi": float(hi),
            "wilcoxon_p_one_sided": float(wstat.pvalue) if wstat is not None else None,
        }
        summary["by_pool"][f"P{P_pool}"] = block
        fab_means.append(block["fab_terminal_mean"])
        weak_means.append(block["weak_terminal_mean"])
        deltas.append(block["delta_mean"])
        ci_lo.append(lo)
        ci_hi.append(hi)
        wp.append(block["wilcoxon_p_one_sided"])

    deltas = np.asarray(deltas)
    ci_lo = np.asarray(ci_lo)
    ci_hi = np.asarray(ci_hi)
    summary["band"] = {
        "delta_min": float(deltas.min()),
        "delta_max": float(deltas.max()),
        "delta_mean_across_P": float(deltas.mean()),
        "max_wilcoxon_p": float(np.max(wp)),
    }
    summary["paper_claim"] = {
        "claim_in_paper": "+0.110 to +0.165 across P; p ≤ 5e-4 every cell",
        "data_min_max":   f"{deltas.min():+.3f} to {deltas.max():+.3f}",
        "data_max_p":     f"{np.max(wp):.2e}",
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, sort_keys=False))
    print("\n=== Reck Fashion FAB-Weak Δ vs P ===")
    print(json.dumps(summary["band"], indent=2))
    print(json.dumps(summary["paper_claim"], indent=2))

    # Figure: Δ vs P with 95% CI
    fig, ax = plt.subplots(1, 1, figsize=(4.0, 2.7))
    pos = np.arange(len(P_LIST))
    err = np.vstack([deltas - ci_lo, ci_hi - deltas])
    ax.errorbar(pos, deltas, yerr=err, fmt="o-", capsize=3,
                color=ROLE_COLORS["Reck"], lw=1.4, mfc=ROLE_COLORS["Reck"])
    ax.axhline(0, ls="-", lw=0.4, c="black")
    ax.set_xticks(pos)
    ax.set_xticklabels([str(P) for P in P_LIST])
    ax.set_xlabel("Probe-pool size $P$")
    ax.set_ylabel(r"$\Delta_{\mathrm{FAB-Weak}}$ at $w=49$")
    ax.set_title("Reck Fashion-MNIST", fontsize=8)
    for x, p_, d in zip(pos, wp, deltas):
        if p_ is not None:
            ax.text(x, d + 0.012, f"$p\\!=\\!{p_:.1e}$".replace("e-0", "e-"),
                    ha="center", fontsize=6)
    ax.set_ylim(0.0, max(ci_hi) * 1.25)
    fig.tight_layout()
    fig.savefig(str(args.out_fig) + ".pdf", bbox_inches="tight")
    fig.savefig(str(args.out_fig) + ".png", bbox_inches="tight", dpi=300)
    print(f"\nWrote → {args.out_fig}.pdf / .png")


if __name__ == "__main__":
    main()

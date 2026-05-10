"""W1 figure: probe-budget K-sweep + information-theoretic ceiling.

Reads ``trajectories.json`` from each K-sweep run and plots:
  Panel a -- terminal-window accuracy under FAB / WEAK / DRIFTED / ORACLE
             versus K, with information-theoretic ceiling overlaid as the
             rank fraction R(K) = K * n_out / N_params.
  Panel b -- recovery ratio (FAB - DRIFTED)/(ORACLE - DRIFTED) vs K, with
             theoretical bound saturating at R(K) = 1.

The information-theoretic ceiling is derived from the linearised-Jacobian
rank: at each window, the closed-form Gaussian update can resolve at most
rank(J) = min(K * n_out, N_params) directions of the W1 parameter space
from data.  Beyond that the prior alone determines the posterior.  If the
empirical FAB recovery tracks R(K), the framework is *information-budget-
limited* (an information-theoretic boundary, not a method limitation);
if it falls short by a constant factor, that factor is the FAB prior's
practical sub-optimality.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ── Unified paper style (single source of truth) ─────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "figures"))
from _paper_style import apply_paper_style, PALETTE, ROLE_COLORS  # noqa: E402
apply_paper_style(font_size=9)


PROTOCOLS = ("ORACLE", "DRIFTED", "FAB", "WEAK", "NO_PRI")
COLOR = {
    "ORACLE":  ROLE_COLORS['oracle'],
    "DRIFTED": ROLE_COLORS['drifted'],
    "FAB":     ROLE_COLORS['FAB'],
    "WEAK":    ROLE_COLORS['Weak'],
    "NO_PRI":  ROLE_COLORS['No prior'],
    "BOUND":   PALETTE['green'],
}
LABEL = {
    "ORACLE":  "ideal state",
    "DRIFTED": "no calibration",
    "FAB":     "FAB",
    "WEAK":    "weak prior",
    "NO_PRI":  "no prior",
}
MARKER = {
    "ORACLE":  "s",
    "DRIFTED": "v",
    "FAB":     "o",
    "WEAK":    "^",
    "NO_PRI":  "X",
}


def load_terminal(path: Path) -> dict[str, np.ndarray]:
    """Return per-protocol terminal-window accuracy across seeds."""
    payload = json.loads(path.read_text())
    seeds = payload["seeds"]
    out = {p: [] for p in PROTOCOLS}
    for seed in seeds:
        last = seed["trajectory"][-1]
        for p in PROTOCOLS:
            out[p].append(last["accuracy"][p])
    return {p: np.asarray(v) for p, v in out.items()}, payload["config"]


def info_ceiling(K: int, n_out: int, n_params: int) -> float:
    """Linearised-Jacobian rank fraction = identifiable subspace fraction."""
    return min(K * n_out, n_params) / n_params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--K_values", type=int, nargs="+",
                        default=[32, 64, 128, 256, 512])
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--tag", default="memristive_pilot_p1_Ksweep")
    parser.add_argument("--out", type=Path,
                        default=Path("z_paper_writing/figures/memristive_K_sweep.png"))
    parser.add_argument("--n_out", type=int, default=10,
                        help="MLP output dimension (used for info ceiling)")
    parser.add_argument("--n_in", type=int, default=784)
    parser.add_argument("--n_hidden", type=int, default=16)
    args = parser.parse_args()

    n_params = args.n_in * args.n_hidden                    # W1 parameter count

    terminals: dict[int, dict[str, np.ndarray]] = {}
    config = None
    for K in args.K_values:
        path = args.root / f"{args.tag}_K{K}" / "trajectories.json"
        terminals[K], config = load_terminal(path)

    means = {p: np.array([terminals[K][p].mean() for K in args.K_values])
             for p in PROTOCOLS}
    sems = {p: np.array([terminals[K][p].std() / np.sqrt(len(terminals[K][p]))
                          for K in args.K_values])
            for p in PROTOCOLS}

    # Recovery ratio: (FAB - DRIFTED) / (ORACLE - DRIFTED) per seed
    recovery_means = []
    recovery_sems = []
    for K in args.K_values:
        t = terminals[K]
        rec = (t["FAB"] - t["DRIFTED"]) / (t["ORACLE"] - t["DRIFTED"] + 1e-9)
        recovery_means.append(rec.mean())
        recovery_sems.append(rec.std() / np.sqrt(len(rec)))
    recovery_means = np.array(recovery_means)
    recovery_sems = np.array(recovery_sems)

    info_bound = np.array([info_ceiling(K, args.n_out, n_params)
                            for K in args.K_values])

    # Sized close to Nature single-column linewidth (~6.5") so labels stay
    # legible after print compression.
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))

    # Panel a: terminal accuracy vs K
    ax = axes[0]
    for p in PROTOCOLS:
        ax.errorbar(args.K_values, means[p], yerr=sems[p],
                    color=COLOR[p], marker=MARKER[p], capsize=2,
                    label=LABEL[p], linewidth=1.4, markersize=5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(args.K_values)
    ax.set_xticklabels([str(K) for K in args.K_values])
    ax.set_xlabel("probe budget $K$ per window")
    ax.set_ylabel("terminal-window accuracy ($w\!=\!49$)")
    ax.text(-0.18, 1.04, "a", transform=ax.transAxes,
            fontsize=12, fontweight="bold", ha="left", va="top")
    ax.set_ylim(0.0, 1.0)

    # Panel b: recovery ratio vs K with info-theoretic ceiling overlay
    ax = axes[1]
    ax.errorbar(args.K_values, recovery_means, yerr=recovery_sems,
                color=COLOR["FAB"], marker="o", capsize=3, linewidth=1.6,
                markersize=6,
                label="FAB recovery ratio $r$ (empirical)")
    ax.plot(args.K_values, info_bound,
            color=COLOR["BOUND"], linestyle="--", linewidth=1.5,
            label="rank fraction $K\\!\\cdot\\!n_\\mathrm{out}/N_\\mathrm{params}$ (info ceiling)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(args.K_values)
    ax.set_xticklabels([str(K) for K in args.K_values])
    ax.set_xlabel("probe budget $K$ per window")
    ax.set_ylabel("recovery / identifiable fraction")
    ax.text(-0.18, 1.04, "b", transform=ax.transAxes,
            fontsize=12, fontweight="bold", ha="left", va="top")
    ax.set_ylim(0.0, 1.05)
    ax.axhline(1.0, linestyle=":", color="k", alpha=0.3)

    # Suptitle dropped — the LaTeX caption supplies the figure title.
    # Combine handles from both panels so the b-only "info ceiling" entry is shown.
    h_a, l_a = axes[0].get_legend_handles_labels()
    h_b, l_b = axes[1].get_legend_handles_labels()
    seen = set(l_a)
    handles = list(h_a)
    labels = list(l_a)
    for h, lab in zip(h_b, l_b):
        if lab not in seen:
            handles.append(h)
            labels.append(lab)
            seen.add(lab)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=len(handles), frameon=False, fontsize=7.5,
               handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"[make_K_figure] wrote {args.out}")
    print(f"[make_K_figure] wrote {args.out.with_suffix('.pdf')}")

    # Numerical summary
    print("\n[make_K_figure] summary table (mean acc ± s.e.m.):")
    header = "  K   " + "  ".join(f"{p:>7s}" for p in PROTOCOLS) + "   recovery   info_bound"
    print(header)
    for i, K in enumerate(args.K_values):
        row = f"  {K:4d}  " + "  ".join(f"{means[p][i]:5.3f}" for p in PROTOCOLS)
        row += f"   {recovery_means[i]:6.3f}    {info_bound[i]:6.3f}"
        print(row)


if __name__ == "__main__":
    main()

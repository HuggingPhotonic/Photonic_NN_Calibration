"""Generate the cross-domain demo figure for Section 4.6 (Beyond photonics).

Reads ``trajectories.json`` produced by ``run_demo.py`` and produces a single
two-panel Nature-style figure:

  Panel a: Per-window classification accuracy on MNIST under five protocols
           (ORACLE, DRIFTED, FAB, WEAK, NO_PRI) with shaded 1-s.e.m. bands
           over the seed-paired ensemble.
  Panel b: Per-window L2 distance between the digital target weights and the
           pre-deployment reference (a fabrication+drift accumulator), to
           confirm that the calibrated arms successfully shrink the deviation
           while NO_PRI does not.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


COLOR = {
    "ORACLE":  "#000000",
    "DRIFTED": "#7f7f7f",
    "FAB":     "#1f77b4",
    "WEAK":    "#ff7f0e",
    "NO_PRI":  "#d62728",
}
LSTYLE = {
    "ORACLE":  "--",
    "DRIFTED": ":",
    "FAB":     "-",
    "WEAK":    "--",
    "NO_PRI":  "-.",
}
LABEL = {
    "ORACLE":  "ideal state",
    "DRIFTED": "no calibration",
    "FAB":     "FAB",
    "WEAK":    "weak prior",
    "NO_PRI":  "no prior",
}


def load_trajectories(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """Return (config, accuracy[seed, w, protocol], rmse[seed, w, protocol])."""
    payload = json.loads(path.read_text())
    seeds = payload["seeds"]
    n_seeds = len(seeds)
    n_windows = len(seeds[0]["trajectory"])
    protocols = list(seeds[0]["trajectory"][0]["accuracy"].keys())

    acc = np.zeros((n_seeds, n_windows, len(protocols)))
    rmse = np.zeros_like(acc)
    for s, seed in enumerate(seeds):
        for w, rec in enumerate(seed["trajectory"]):
            for p, name in enumerate(protocols):
                acc[s, w, p] = rec["accuracy"][name]
                rmse[s, w, p] = rec["posterior_rmse"].get(
                    name, np.nan)
    return payload["config"], acc, rmse, protocols


def make_figure(traj_path: Path, out_path: Path) -> None:
    config, acc, rmse, protocols = load_trajectories(traj_path)
    n_seeds, n_windows, _ = acc.shape

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    w_axis = np.arange(n_windows)

    # ---- Panel a: per-window accuracy
    ax = axes[0]
    for p, name in enumerate(protocols):
        m = acc[:, :, p].mean(axis=0)
        sem = acc[:, :, p].std(axis=0) / np.sqrt(n_seeds)
        ax.plot(w_axis, m, color=COLOR[name], linestyle=LSTYLE[name],
                label=LABEL[name], linewidth=1.5)
        ax.fill_between(w_axis, m - sem, m + sem, color=COLOR[name], alpha=0.18)
    ax.set_xlabel("deployment window $w$")
    ax.set_ylabel("MNIST classification accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(0, n_windows - 1)
    ax.set_title("a. Memristive crossbar (PCM): cross-domain calibration", loc="left",
                 fontsize=10)

    # ---- Panel b: per-window weight L2 distance from W_ref (ignore ORACLE)
    ax = axes[1]
    for p, name in enumerate(protocols):
        if name == "ORACLE":
            continue
        m = rmse[:, :, p].mean(axis=0)
        sem = rmse[:, :, p].std(axis=0) / np.sqrt(n_seeds)
        ax.plot(w_axis, m, color=COLOR[name], linestyle=LSTYLE[name],
                label=LABEL[name], linewidth=1.5)
        ax.fill_between(w_axis, m - sem, m + sem, color=COLOR[name], alpha=0.18)
    ax.set_xlabel("deployment window $w$")
    ax.set_ylabel(r"$\|W_\mathrm{deployed} - W_\mathrm{ref}\|_F\ /\ \sqrt{N}$")
    ax.set_yscale("log")
    ax.set_xlim(0, n_windows - 1)
    ax.set_title("b. Posterior shrinkage tracks $W_\\mathrm{ref}$", loc="left", fontsize=10)

    # Layout: suptitle on row 1, shared legend on row 2 (below the title,
    # above the panel titles), panels below. tight_layout is given enough
    # top margin so the legend never collides with the data.
    fig.suptitle(
        f"Cross-domain demonstration: same FAB framework on a memristive PCM "
        f"crossbar ($n={n_seeds}$ seeds, $K=${config.get('K')} probes/window, "
        f"$\\Delta t=${config.get('delta_t')/86400:.0f}d/window).",
        y=1.18, fontsize=10,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=len(handles), frameon=False, fontsize=8.5,
               handlelength=1.8, columnspacing=1.4)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    print(f"[make_figure] wrote {out_path}")
    print(f"[make_figure] wrote {out_path.with_suffix('.pdf')}")

    # Numerical summary
    print("\n[make_figure] terminal-window mean accuracy across seeds:")
    for p, name in enumerate(protocols):
        terminal = acc[:, -1, p]
        print(f"  {name:8s}  mean={terminal.mean():.4f}  "
              f"sem={terminal.std()/np.sqrt(n_seeds):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj", type=Path,
                        default=Path("outputs/memristive_pilot_run1/trajectories.json"))
    parser.add_argument("--out", type=Path,
                        default=Path("z_paper_writing/figures/memristive_demo.png"))
    args = parser.parse_args()
    make_figure(args.traj, args.out)


if __name__ == "__main__":
    main()

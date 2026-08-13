"""Plot the FAB vs output-residual baseline gap as a function of probe budget K.

Shows the central paper claim: FAB hidden-state inference dominates output-only
ridge correction in the data-scarce regime (K ≤ 10), and the advantage scales
with budget scarcity.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "figures"))
from _paper_style import apply_paper_style, ROLE_COLORS, PALETTE, set_panel_label  # noqa: E402

CELLS = [
    {
        "label": "Clem · Fashion",
        "n_seeds": 8,
        "fab_dir": REPO / "_remote_data/clem_sigma_sweep/sig020/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "res_tmpl": REPO / "_remote_data/clem_sigma_sweep/sig020/output_residual_baseline_K{K}",
        "res_46_alt": REPO / "_remote_data/clem_sigma_sweep/sig020/output_residual_baseline",
        "nn_tmpl":  REPO / "_remote_data/clem_sigma_sweep/sig020/nn_corrector_baseline_K{K}",
    },
    {
        "label": "Reck · Fashion",
        "n_seeds": 12,
        "fab_dir": REPO / "_remote_data/reck_s23sidecar_fashion/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "res_tmpl": REPO / "_remote_data/reck_s23sidecar_fashion/output_residual_baseline_K{K}",
        "nn_tmpl":  REPO / "_remote_data/reck_s23sidecar_fashion/nn_corrector_baseline_K{K}",
    },
    {
        "label": "Clem · MNIST",
        "n_seeds": 8,
        "fab_dir": REPO / "_remote_data/clem_sigma_sweep_mnist/sig020/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "res_tmpl": REPO / "_remote_data/clem_sigma_sweep_mnist/sig020/output_residual_baseline_K{K}",
        "nn_tmpl":  REPO / "_remote_data/clem_sigma_sweep_mnist/sig020/nn_corrector_baseline_K{K}",
    },
]
OUT = REPO / "figures" / "regenerated" / "fab_vs_residual_K_sweep"
SUMMARY = REPO / "source_data" / "fab_vs_residual_K_sweep_summary.json"

K_LIST = (5, 10, 20, 46)


def collect_cell(cell):
    rows = []
    for K in K_LIST:
        res_dir = Path(str(cell["res_tmpl"]).format(K=K))
        if not res_dir.exists() and "res_46_alt" in cell and K == 46:
            res_dir = cell["res_46_alt"]
        nn_dir = Path(str(cell["nn_tmpl"]).format(K=K)) if "nn_tmpl" in cell else None
        if not res_dir.exists():
            rows.append({"K": K, "missing": True})
            continue
        fab, res, nn_, uncal, oracle = [], [], [], [], []
        for s in range(cell["n_seeds"]):
            f_path = cell["fab_dir"] / f"seed_{s:03d}.json"
            r_path = res_dir / f"seed_{s:03d}.json"
            n_path = (nn_dir / f"seed_{s:03d}.json") if nn_dir is not None else None
            if not (f_path.exists() and r_path.exists()):
                continue
            d_fab = json.loads(f_path.read_text())
            d_res = json.loads(r_path.read_text())
            fab.append(d_fab[-1]["acc_cal"])
            res.append(d_res[-1]["acc_cal"])
            uncal.append(d_fab[-1]["acc_uncal"])
            oracle.append(d_fab[-1]["acc_oracle"])
            if n_path is not None and n_path.exists():
                d_nn = json.loads(n_path.read_text())
                nn_.append(d_nn[-1]["acc_cal"])
            else:
                nn_.append(np.nan)
        if not fab:
            rows.append({"K": K, "missing": True})
            continue
        fab, res, nn_, uncal, oracle = map(np.array, (fab, res, nn_, uncal, oracle))
        recov_fab = (fab - uncal) / (oracle - uncal)
        recov_res = (res - uncal) / (oracle - uncal)
        recov_nn  = (nn_ - uncal) / (oracle - uncal)
        diff = fab - res
        try:
            w_p = float(stats.wilcoxon(diff, alternative="greater").pvalue)
        except Exception:
            w_p = float("nan")
        d_cohen = (diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else float("nan")
        # NN-arm Wilcoxon (FAB > NN)
        nn_w_p = float("nan")
        try:
            valid = ~np.isnan(nn_)
            if valid.sum() >= 5:
                nn_w_p = float(stats.wilcoxon(fab[valid], nn_[valid], alternative="greater").pvalue)
        except Exception:
            pass
        rows.append({
            "K": K, "n_paired": len(fab),
            "fab_recov_mean": recov_fab.mean(),
            "fab_recov_se": recov_fab.std(ddof=1) / np.sqrt(len(fab)),
            "res_recov_mean": recov_res.mean(),
            "res_recov_se": recov_res.std(ddof=1) / np.sqrt(len(fab)),
            "nn_recov_mean": float(np.nanmean(recov_nn)) if np.any(~np.isnan(recov_nn)) else float("nan"),
            "nn_recov_se": float(np.nanstd(recov_nn, ddof=1) / np.sqrt(np.sum(~np.isnan(recov_nn)))) if np.sum(~np.isnan(recov_nn)) > 1 else float("nan"),
            "delta_recov_mean": (recov_fab - recov_res).mean(),
            "wilcoxon_p": w_p,
            "wilcoxon_p_fab_vs_nn": nn_w_p,
            "cohens_d": d_cohen,
            # Per-seed arrays kept so the plotter can render bee-swarm dots
            # alongside the mean+CI summary.
            "fab_recov_per_seed": recov_fab.tolist(),
            "res_recov_per_seed": recov_res.tolist(),
            "nn_recov_per_seed":  recov_nn.tolist(),
        })
    return rows


def collect():
    return [{"label": cell["label"], "rows": collect_cell(cell)} for cell in CELLS]


def _format_wilcoxon_strip(rows):
    entries = []
    for r in rows:
        p = r.get("wilcoxon_p")
        if p is None or not np.isfinite(p) or p >= 0.1:
            continue
        p_txt = "$p<10^{-3}$" if p < 0.001 else f"$p={p:.3f}$"
        entries.append(f"$K{{=}}{r['K']}$: {p_txt}")
    if not entries:
        entries = ["no $p<0.1$"]
    return "Wilcoxon (FAB $>$ ridge)\n" + ",  ".join(entries)


def plot(cells):
    # font/figsize chosen so on-page text matches the sibling recovery
    # figures (Fig. 4 / ED Fig. 3), which render at ~7.7 pt. The p-value
    # note is kept INSIDE each axis so bbox_inches='tight' does not inflate
    # the effective figure width (an outside right-margin strip previously
    # squeezed everything to 4-6 pt on the page).
    apply_paper_style(font_size=13)
    # 3x1 vertical stack, included at full \linewidth.
    fig, axes = plt.subplots(len(cells), 1, figsize=(6.6, 9.4),
                             gridspec_kw={"hspace": 0.55}, sharex=True)
    if len(cells) == 1:
        axes = [axes]

    panel_letters = ["a", "b", "c"]
    for letter, ax, cell in zip(panel_letters, axes, cells):
        rows = [r for r in cell["rows"] if not r.get("missing")]
        Ks = np.array([r["K"] for r in rows])
        fab_recov = np.array([r["fab_recov_mean"] for r in rows])
        fab_se = np.array([r["fab_recov_se"] for r in rows])
        res_recov = np.array([r["res_recov_mean"] for r in rows])
        res_se = np.array([r["res_recov_se"] for r in rows])
        nn_recov = np.array([r.get("nn_recov_mean", np.nan) for r in rows])
        nn_se    = np.array([r.get("nn_recov_se", np.nan) for r in rows])

        # Bee-swarm of per-seed dots (drawn first, low z-order so the mean
        # line + CI sit on top).  Horizontal jitter is computed in log-K
        # space because Ks are spaced 5/10/20/46.
        rng = np.random.default_rng(0)
        def _scatter(per_seed_field, base_color, marker, jitter_scale=0.04,
                     z=1):
            for r in rows:
                vals = np.asarray(r.get(per_seed_field, []), dtype=float)
                vals = vals[~np.isnan(vals)]
                if vals.size == 0:
                    continue
                # log-space jitter so seeds at K=5 don't bleed into K=10.
                logK = np.log(r["K"])
                jx = rng.uniform(-jitter_scale, jitter_scale, size=vals.size)
                xs = np.exp(logK + jx)
                ax.scatter(xs, vals, marker=marker, s=14, color=base_color,
                           alpha=0.30, edgecolors="none", zorder=z)

        # FAB is a single production run at its fixed adaptive budget K=46:
        # draw it once, as a horizontal reference band (mean line + 95% CI)
        # spanning the K axis, with its per-seed dots placed only at K=46.
        # Repeating identical FAB markers at every corrector budget (the old
        # rendering) read as if FAB had been rerun at each K.
        ref_row = next((r for r in rows if r["K"] == 46), rows[-1])
        fab_seeds = np.asarray(ref_row["fab_recov_per_seed"], dtype=float)
        fab_mean = float(fab_seeds.mean())
        fab_ci = 1.96 * float(fab_seeds.std(ddof=1) / np.sqrt(fab_seeds.size))
        x_lo, x_hi = 4, 55
        ax.axhspan(fab_mean - fab_ci, fab_mean + fab_ci,
                   color=ROLE_COLORS["FAB"], alpha=0.15, zorder=1.4, lw=0)
        ax.axhline(fab_mean, color=ROLE_COLORS["FAB"], lw=1.8, zorder=4,
                   label="FAB (fixed adaptive $K{=}46$)")
        jx = rng.uniform(-0.02, 0.02, size=fab_seeds.size)
        ax.scatter(np.exp(np.log(46) + jx), fab_seeds, marker="o", s=16,
                   color=ROLE_COLORS["FAB"], alpha=0.45, edgecolors="none",
                   zorder=4.5)

        _scatter("res_recov_per_seed", PALETTE["neutral_mid"], "s", z=1.0)
        if np.all(~np.isnan(nn_recov)):
            _scatter("nn_recov_per_seed", PALETTE["vermilion"], "^", z=1.2)

        ax.errorbar(Ks, res_recov, yerr=1.96 * res_se, fmt="s--",
                    color=PALETTE["neutral_mid"], lw=1.4, markersize=5, capsize=3,
                    label="output-residual ridge (swept)", zorder=2)
        if np.all(~np.isnan(nn_recov)):
            ax.errorbar(Ks, nn_recov, yerr=1.96 * nn_se, fmt="^:",
                        color=PALETTE["vermilion"], lw=1.4, markersize=5, capsize=3,
                        label="output-residual MLP (swept)", zorder=3)

        ax.set_xscale("log")
        ax.set_xticks(K_LIST)
        ax.set_xticklabels([str(K) for K in K_LIST])
        ax.minorticks_off()
        ax.set_xlabel("Probe budget  $K$")
        ax.set_xlim(4, 55)
        ax.axhline(1.0, ls=":", c=PALETTE["neutral_mid"], lw=0.5, alpha=0.5)
        ax.axhline(0.0, ls=":", c=PALETTE["neutral_mid"], lw=0.4, alpha=0.4)
        # Panel letter inset top-left; descriptive cell label at top-right
        # (configuration name like "Clements · Fashion-MNIST").
        ax.text(-0.12, 1.06, letter, transform=ax.transAxes, fontsize=16,
                fontweight="bold", ha="left", va="top")
        ax.text(0.5, 1.03, cell['label'], transform=ax.transAxes,
                fontsize=13, fontweight="normal", ha="center", va="bottom",
                color=PALETTE["neutral_dark"])
        # Wilcoxon p-values placed INSIDE the axis (bottom-right), so the
        # note does not extend the figure bbox.
        ax.text(0.985, 0.04, _format_wilcoxon_strip(rows),
                transform=ax.transAxes, fontsize=9.5, ha="right", va="bottom",
                linespacing=1.2, color=PALETTE["neutral_dark"])
        ax.set_ylabel("Recovery ratio  $r$")
        ax.set_ylim(-0.6, 1.20)

    # No suptitle — the LaTeX caption is the figure title. Reserve a slim
    # strip at the top for the shared legend. right≈0.97: no outside strip.
    fig.subplots_adjust(top=0.93, bottom=0.06, left=0.14, right=0.97,
                        hspace=0.62)

    # Single shared figure-level legend at the top of the figure. Three
    # entries, single horizontal row.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, 0.995),
               ncol=3, fontsize=12, frameon=False,
               handlelength=1.8, columnspacing=1.4)
    # Re-show x-tick labels on every panel (sharex=True hides them by default).
    for ax in axes:
        ax.tick_params(axis="x", labelbottom=True)
    axes[-1].set_xlabel("Probe budget  $K$")
    for ax in axes[:-1]:
        ax.set_xlabel("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(OUT) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(OUT) + ".pdf", bbox_inches="tight")
    fig.savefig(str(OUT) + ".svg", bbox_inches="tight")
    print(f"Wrote {OUT}.png / .pdf / .svg")


def main():
    # The Figshare snapshot stores the paired per-seed recovery ratios used by
    # the submitted figure. This rerenders the display without duplicating the
    # much larger public-dataset caches and intermediate trajectory files.
    cells = json.loads(SUMMARY.read_text())
    print(f"Source data → {SUMMARY}\n")
    for cell in cells:
        print(f"\n=== {cell['label']} ===")
        print(f"{'K':>4}  {'n':>3}  {'FAB recov':>10}  {'Res recov':>10}  {'Δ recov':>9}  {'Wilcoxon p':>11}  {'d':>5}")
        print("-" * 60)
        for r in cell["rows"]:
            if r.get("missing"):
                print(f"{r['K']:>4}  -- missing --")
                continue
            print(f"{r['K']:>4}  {r['n_paired']:>3}  {r['fab_recov_mean']:>10.3f}  {r['res_recov_mean']:>10.3f}  "
                  f"{r['delta_recov_mean']:>+9.3f}  {r['wilcoxon_p']:>11.3e}  {r['cohens_d']:>5.2f}")
    plot(cells)


if __name__ == "__main__":
    main()

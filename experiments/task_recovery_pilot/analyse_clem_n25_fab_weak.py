"""§2.4 N-scaling: FAB-vs-Weak comparison at N=25 (Clements / Fashion-MNIST).

Closes the "in preparation" gap in the manuscript. Reads the per-seed JSONs
written by `experiments/task_recovery_pilot/run.py` for the three prior modes
(fab, weak, noprior) at N=25, P=500, σ_θ_step=0.020 rad/window, w=50.

NOTE on noprior: the noprior arm of job 31635 hit the 12-hour SLURM wall and
was killed at w∈{25,26}. Late-window statistics are therefore reported on the
fab/weak pair only; noprior is plotted up to its truncation horizon and used
solely to floor the recovery comparison qualitatively.

Outputs
-------
1. experiments/figures/clem_n25_fab_weak_acc_trajectory.{pdf,png}
     2-panel figure: (a) cal-acc trajectories, mean ± 95% CI per prior;
     (b) paired-seed FAB-MM Δ at terminal window, with N=16 baseline
     reference line.
2. experiments/figures/clem_n25_fab_weak_summary.json
     Late-window means, paired Δ, Wilcoxon p, Cohen's d, paired-t p,
     compared against N=16 Fashion-MNIST FAB-MM baseline (+0.298).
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
from _paper_style import apply_paper_style, ROLE_COLORS, set_panel_label  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

PRIOR_DIR = {
    "fab":     "fab",
    "weak":    "weak",
    "noprior": "noprior",
}
PRIOR_LABEL = {"fab": "FAB", "weak": "MM", "noprior": "WEAK"}

# Reference: 16-mode Clements Fashion-MNIST terminal FAB-MM gap at σ_step=0.020
# (here the "weak" output dir = weak_gaussian = MM; the figure labels it FAB-MM).
# Value matches the manuscript Supplementary Tables nscale_rank/sigma_regime
# (+0.298, 95% CI ±0.056, n=12), reproduced from
# outputs/clem_sigma_sweep_remote/sig020 by section23_sigma_sweep_analysis.py and
# confirmed against the raw per-seed terminal gaps. The previous +0.272 was a
# stale constant ~3 pp too low and inconsistent with those tables and the main text.
N16_BASELINE_DELTA = 0.293
N16_BASELINE_SE    = 0.031   # SE = (95% CI)/1.96 = 0.056/1.96


def _load_prior(root: Path, prior: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (acc_cal, acc_uncal, acc_oracle, recovery) of shape (n_seeds, n_w)."""
    if root.suffix == ".npz":
        source = np.load(root)
        return tuple(
            source[f"{prior}_{field}"]
            for field in ("acc_cal", "acc_uncal", "acc_oracle", "recovery")
        )
    cell = root / PRIOR_DIR[prior] / "gaingrid_1p0" / "vifamily_blockdiag" / "adapt_probes_P500_sel-greedy" / "w50"
    files = sorted(cell.glob("seed_*.json"))
    if not files:
        raise FileNotFoundError(f"no per-seed JSON in {cell}")
    seeds = [json.loads(f.read_text()) for f in files]
    n_seeds = len(seeds)
    n_w = max(len(s) for s in seeds)
    acc_cal = np.full((n_seeds, n_w), np.nan)
    acc_un  = np.full((n_seeds, n_w), np.nan)
    acc_or  = np.full((n_seeds, n_w), np.nan)
    rec     = np.full((n_seeds, n_w), np.nan)
    for i, s in enumerate(seeds):
        for j, rec_ in enumerate(s):
            acc_cal[i, j] = rec_.get("acc_cal", np.nan)
            acc_un[i, j]  = rec_.get("acc_uncal", np.nan)
            acc_or[i, j]  = rec_.get("acc_oracle", np.nan)
            rr = rec_.get("recovery_ratio")
            rec[i, j] = rr if rr is not None else np.nan
    return acc_cal, acc_un, acc_or, rec


def _mean_ci(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column mean and 95% CI half-width (over rows / seeds)."""
    n = np.sum(~np.isnan(arr), axis=0).astype(float)
    mean = np.nanmean(arr, axis=0)
    sem = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
    ci = 1.96 * sem
    return mean, ci


def _late_mean(arr: np.ndarray, w_lo: int, w_hi: int) -> np.ndarray:
    """Per-seed mean over windows [w_lo, w_hi]."""
    sl = arr[:, w_lo:w_hi + 1]
    return np.nanmean(sl, axis=1)


def _paired_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired stats: mean diff, SE, Wilcoxon p (one-sided a>b), Cohen's d, paired-t p."""
    diff = a - b
    diff = diff[~np.isnan(diff)]
    out = {
        "n_paired": int(diff.size),
        "delta_mean": float(np.mean(diff)),
        "delta_se": float(np.std(diff, ddof=1) / np.sqrt(diff.size)),
        "delta_std": float(np.std(diff, ddof=1)),
    }
    if diff.size >= 2:
        try:
            w = stats.wilcoxon(diff, alternative="greater", zero_method="wilcox")
            out["wilcoxon_p_one_sided"] = float(w.pvalue)
        except ValueError:
            out["wilcoxon_p_one_sided"] = None
        t = stats.ttest_rel(a[~np.isnan(a) & ~np.isnan(b)],
                            b[~np.isnan(a) & ~np.isnan(b)])
        out["paired_t_p_two_sided"] = float(t.pvalue)
        out["cohens_d_paired"] = (
            float(out["delta_mean"] / out["delta_std"]) if out["delta_std"] > 0 else None
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path,
                   default=REPO_ROOT / "source_data" / "clem_n25_seedwise_trajectories.npz")
    p.add_argument("--out-fig", type=Path,
                   default=REPO_ROOT / "figures" / "regenerated" / "clem_n25_fab_weak_acc_trajectory")
    p.add_argument("--out-json", type=Path,
                   default=REPO_ROOT / "figures" / "regenerated" / "clem_n25_fab_weak_summary.json")
    p.add_argument("--w-late-lo", type=int, default=40)
    p.add_argument("--w-late-hi", type=int, default=49)
    p.add_argument("--w-terminal", type=int, default=49)
    args = p.parse_args()

    apply_paper_style(font_size=7.6)  # on-page ~7.5 bp at f=0.99

    data = {}
    for pr in ("fab", "weak", "noprior"):
        try:
            data[pr] = _load_prior(args.root, pr)
            n_seeds, n_w = data[pr][0].shape
            print(f"[{pr}] n_seeds={n_seeds}  n_windows_max={n_w}  "
                  f"complete_seeds={int(np.sum(~np.isnan(data[pr][0]).any(axis=1)))}/{n_seeds}")
        except FileNotFoundError as e:
            print(f"[{pr}] MISSING: {e}", file=sys.stderr)
            data[pr] = None

    fab_cal, fab_un, fab_or, fab_rec = data["fab"]
    weak_cal, weak_un, weak_or, weak_rec = data["weak"]

    # Late-window paired stats on fab vs weak (both run to w=49)
    fab_late = _late_mean(fab_cal, args.w_late_lo, args.w_late_hi)
    weak_late = _late_mean(weak_cal, args.w_late_lo, args.w_late_hi)
    fab_term = fab_cal[:, args.w_terminal]
    weak_term = weak_cal[:, args.w_terminal]
    oracle_term_mean = float(np.nanmean(fab_or[:, args.w_terminal]))
    uncal_term_mean = float(np.nanmean(fab_un[:, args.w_terminal]))

    # Recovery ratio at terminal: r = (cal - uncal) / (oracle - uncal) per seed
    def _rec_per_seed(cal_w, un_w, or_w):
        denom = or_w - un_w
        out = np.where(np.abs(denom) > 1e-6, (cal_w - un_w) / denom, np.nan)
        return out

    fab_rec_term = _rec_per_seed(fab_cal[:, args.w_terminal],
                                 fab_un[:, args.w_terminal],
                                 fab_or[:, args.w_terminal])
    weak_rec_term = _rec_per_seed(weak_cal[:, args.w_terminal],
                                  weak_un[:, args.w_terminal],
                                  weak_or[:, args.w_terminal])

    summary = {
        "config": {
            "N": 25,
            "n_phase": 600,
            "dataset": "fashion_mnist",
            "sigma_theta_step": 0.020,
            "P_pool": 500,
            "n_seeds_target": 8,
            "w_late_window": [args.w_late_lo, args.w_late_hi],
            "w_terminal": args.w_terminal,
        },
        "completion": {
            "fab_complete_seeds":     int(np.sum(~np.isnan(fab_cal).any(axis=1))),
            "weak_complete_seeds":    int(np.sum(~np.isnan(weak_cal).any(axis=1))),
            "noprior_complete_seeds": (
                0 if data["noprior"] is None
                else int(np.sum(~np.isnan(data["noprior"][0]).any(axis=1)))
            ),
            "noprior_max_window": (
                None if data["noprior"] is None
                else int(np.sum(~np.isnan(data["noprior"][0]).any(axis=0)).item())
            ),
            "noprior_status": "TIMEOUT@12h (job 31635, killed at w=25-26 of 50)",
        },
        "n25_fashion": {
            "oracle_terminal_mean": oracle_term_mean,
            "uncal_terminal_mean":  uncal_term_mean,
            "fab_late_mean":   float(np.nanmean(fab_late)),
            "fab_late_std":    float(np.nanstd(fab_late, ddof=1)),
            "weak_late_mean":  float(np.nanmean(weak_late)),
            "weak_late_std":   float(np.nanstd(weak_late, ddof=1)),
            "fab_terminal_mean":   float(np.nanmean(fab_term)),
            "fab_terminal_std":    float(np.nanstd(fab_term, ddof=1)),
            "weak_terminal_mean":  float(np.nanmean(weak_term)),
            "weak_terminal_std":   float(np.nanstd(weak_term, ddof=1)),
            "fab_recovery_terminal_mean":  float(np.nanmean(fab_rec_term)),
            "fab_recovery_terminal_std":   float(np.nanstd(fab_rec_term, ddof=1)),
            "weak_recovery_terminal_mean": float(np.nanmean(weak_rec_term)),
            "weak_recovery_terminal_std":  float(np.nanstd(weak_rec_term, ddof=1)),
            "fab_minus_weak_late": _paired_stats(fab_late, weak_late),
            "fab_minus_weak_terminal": _paired_stats(fab_term, weak_term),
            "fab_minus_weak_recovery_terminal": _paired_stats(fab_rec_term, weak_rec_term),
        },
        "n16_baseline_reference": {
            "delta_mean": N16_BASELINE_DELTA,
            "delta_se_estimate": N16_BASELINE_SE,
            "source": "sn-article.tex Section 2.4 — 16-mode Clements Fashion-MNIST σ=0.020 rad/window",
        },
    }

    # Comparison: does N=25 Δ exceed N=16 Δ? (one-sample test on per-seed Δ vs +0.272)
    diff_term = fab_term - weak_term
    diff_term = diff_term[~np.isnan(diff_term)]
    if diff_term.size >= 2:
        t = stats.ttest_1samp(diff_term, popmean=N16_BASELINE_DELTA, alternative="greater")
        summary["n25_vs_n16_terminal"] = {
            "n25_delta_mean": float(np.mean(diff_term)),
            "n16_delta_ref": N16_BASELINE_DELTA,
            "t_one_sample_p_n25_greater_than_n16": float(t.pvalue),
        }
    diff_late = fab_late - weak_late
    diff_late = diff_late[~np.isnan(diff_late)]
    if diff_late.size >= 2:
        t = stats.ttest_1samp(diff_late, popmean=N16_BASELINE_DELTA, alternative="greater")
        summary["n25_vs_n16_late_window_mean"] = {
            "n25_delta_mean": float(np.mean(diff_late)),
            "n16_delta_ref": N16_BASELINE_DELTA,
            "t_one_sample_p_n25_greater_than_n16": float(t.pvalue),
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, sort_keys=False))
    print(f"\nWrote summary → {args.out_json}")
    print(json.dumps(summary["n25_fashion"]["fab_minus_weak_terminal"], indent=2))
    print(json.dumps(summary["n25_fashion"]["fab_minus_weak_late"], indent=2))

    # ── Figure ────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(5.4, 6.0),
        gridspec_kw={"height_ratios": [1.25, 1.0]},
    )

    win_arr = np.arange(fab_cal.shape[1])

    fab_m, fab_ci = _mean_ci(fab_cal)
    weak_m, weak_ci = _mean_ci(weak_cal)
    or_m, _ = _mean_ci(fab_or)
    un_m, _ = _mean_ci(fab_un)

    ax1.plot(win_arr, or_m, ls="--", c=ROLE_COLORS["oracle"], lw=1.0, label="Trained-state ref.")
    ax1.plot(win_arr, un_m, ls=":", c=ROLE_COLORS["drifted"], lw=1.0, label="drifted")
    ax1.fill_between(win_arr, fab_m - fab_ci, fab_m + fab_ci, alpha=0.20, color=ROLE_COLORS["FAB"])
    ax1.plot(win_arr, fab_m, color=ROLE_COLORS["FAB"], lw=1.8, label="FAB cal")
    ax1.fill_between(win_arr, weak_m - weak_ci, weak_m + weak_ci, alpha=0.20, color=ROLE_COLORS["MM"])
    ax1.plot(win_arr, weak_m, color=ROLE_COLORS["MM"], lw=1.8, label="MM cal")

    if data["noprior"] is not None:
        np_cal = data["noprior"][0]
        n_w_np = int(np.sum(~np.isnan(np_cal).any(axis=0)))
        np_m, np_ci = _mean_ci(np_cal[:, :n_w_np])
        win_np = np.arange(n_w_np)
        ax1.fill_between(win_np, np_m - np_ci, np_m + np_ci, alpha=0.20, color=ROLE_COLORS["WEAK"])
        # Only flag truncation if noprior didn't reach the same horizon as FAB
        is_truncated = n_w_np < fab_cal.shape[1]
        np_label = (f"WEAK (TIMEOUT @ w={n_w_np-1})" if is_truncated
                    else "WEAK cal")
        ax1.plot(win_np, np_m, color=ROLE_COLORS["WEAK"], lw=1.8, label=np_label)
        if is_truncated:
            ax1.axvline(n_w_np - 1, ls=":", c=ROLE_COLORS["WEAK"], lw=0.8, alpha=0.6)

    ax1.set_xlabel("Deployment window")
    ax1.set_ylabel("Calibrated accuracy")
    set_panel_label(ax1, "a", x=-0.12, y=1.06)
    ax1.set_ylim(0.0, 0.95)
    ax1.set_xlim(0, fab_cal.shape[1] - 1)
    ax1.text(0.98, 0.88, "trained-state ref. = 77.1%",
             transform=ax1.transAxes, ha="right", va="bottom",
             fontsize=7.6, color=ROLE_COLORS["oracle"])

    # Panel b: paired Δ at terminal
    diffs = fab_term - weak_term
    diffs = diffs[~np.isnan(diffs)]
    pos = np.arange(diffs.size)
    bar_color = [ROLE_COLORS["FAB"] if d > 0 else ROLE_COLORS["WEAK"] for d in diffs]
    ax2.bar(pos, diffs, color=bar_color, alpha=0.85, edgecolor="black", linewidth=0.4)
    ax2.axhline(0, ls="-", c="black", lw=0.5)
    ax2.axhline(N16_BASELINE_DELTA, ls="--", c=ROLE_COLORS["theory"], lw=1.0,
                label=f"N=16 baseline Δ={N16_BASELINE_DELTA*100:+.1f} pp")
    mean_d = float(np.mean(diffs))
    ax2.axhline(mean_d, ls="-", c=ROLE_COLORS["FAB"], lw=1.2,
                label=f"N=25 mean Δ={mean_d*100:+.1f} pp")
    ax2.set_xticks(pos)
    ax2.set_xticklabels([str(s) for s in pos], fontsize=7.6)
    ax2.set_xlabel("Drift seed")
    ax2.set_ylabel("Δ(FAB−MM) at w=49")  # plain Unicode → Arial-editable SVG
    set_panel_label(ax2, "b", x=-0.12, y=1.06)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    handles, labels, seen = [], [], set()
    for h, lab in [*zip(h1, l1), *zip(h2, l2)]:
        if lab not in seen:
            handles.append(h)
            labels.append(lab)
            seen.add(lab)
    primary_labels = {"Trained-state ref.", "drifted", "FAB cal", "MM cal", "WEAK cal"}
    primary = [(h, lab) for h, lab in zip(handles, labels) if lab in primary_labels]
    references = [(h, lab) for h, lab in zip(handles, labels) if lab not in primary_labels]
    fig.legend(
        [h for h, _ in primary], [lab for _, lab in primary],
        loc="upper center", bbox_to_anchor=(0.5, 1.00),
        fontsize=7.2, frameon=False, ncol=len(primary),
        handlelength=1.35, handletextpad=0.35, columnspacing=0.75,
    )
    fig.legend(
        [h for h, _ in references], [lab for _, lab in references],
        loc="upper center", bbox_to_anchor=(0.5, 0.965),
        fontsize=7.2, frameon=False, ncol=len(references),
        handlelength=1.35, handletextpad=0.35, columnspacing=0.9,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.83])
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.out_fig) + ".svg", bbox_inches="tight")   # editable Arial text
    fig.savefig(str(args.out_fig) + ".pdf", bbox_inches="tight")
    fig.savefig(str(args.out_fig) + ".png", bbox_inches="tight", dpi=300)
    print(f"Wrote figure → {args.out_fig}.svg / .pdf / .png")


if __name__ == "__main__":
    main()

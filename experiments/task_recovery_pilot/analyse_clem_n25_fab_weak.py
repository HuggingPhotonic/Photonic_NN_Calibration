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
     (b) paired-seed FAB−Weak Δ at terminal window, with N=16 baseline
     reference line.
2. experiments/figures/clem_n25_fab_weak_summary.json
     Late-window means, paired Δ, Wilcoxon p, Cohen's d, paired-t p,
     compared against N=16 Fashion-MNIST baseline (+0.272).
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
PRIOR_LABEL = {"fab": "FAB", "weak": "MM", "noprior": "NO"}

# Reference: 16-mode Clements Fashion-MNIST FAB−Weak gap at σ=0.020.
N16_BASELINE_DELTA = 0.272
N16_BASELINE_SE    = 0.076


def _load_prior(root: Path, prior: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (acc_cal, acc_uncal, acc_oracle, recovery) of shape (n_seeds, n_w)."""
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
                   default=REPO_ROOT / "_remote_data" / "clem_n25_fashion_s23")
    p.add_argument("--out-fig", type=Path,
                   default=REPO_ROOT / "experiments" / "figures" / "clem_n25_fab_weak_acc_trajectory")
    p.add_argument("--out-json", type=Path,
                   default=REPO_ROOT / "experiments" / "figures" / "clem_n25_fab_weak_summary.json")
    p.add_argument("--w-late-lo", type=int, default=40)
    p.add_argument("--w-late-hi", type=int, default=49)
    p.add_argument("--w-terminal", type=int, default=49)
    args = p.parse_args()

    apply_paper_style()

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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.6, 1.0]})

    win_arr = np.arange(fab_cal.shape[1])

    fab_m, fab_ci = _mean_ci(fab_cal)
    weak_m, weak_ci = _mean_ci(weak_cal)
    or_m, _ = _mean_ci(fab_or)
    un_m, _ = _mean_ci(fab_un)

    ax1.plot(win_arr, or_m, ls="--", c=ROLE_COLORS["oracle"], lw=1.0, label="Trained-state ref.")
    ax1.plot(win_arr, un_m, ls=":", c=ROLE_COLORS["drifted"], lw=1.0, label="Uncal (drifted)")
    ax1.fill_between(win_arr, fab_m - fab_ci, fab_m + fab_ci, alpha=0.20, color=ROLE_COLORS["FAB"])
    ax1.plot(win_arr, fab_m, color=ROLE_COLORS["FAB"], lw=1.8, label="FAB cal")
    ax1.fill_between(win_arr, weak_m - weak_ci, weak_m + weak_ci, alpha=0.20, color=ROLE_COLORS["Weak"])
    ax1.plot(win_arr, weak_m, color=ROLE_COLORS["Weak"], lw=1.8, label="MM cal")

    if data["noprior"] is not None:
        np_cal = data["noprior"][0]
        n_w_np = int(np.sum(~np.isnan(np_cal).any(axis=0)))
        np_m, np_ci = _mean_ci(np_cal[:, :n_w_np])
        win_np = np.arange(n_w_np)
        ax1.fill_between(win_np, np_m - np_ci, np_m + np_ci, alpha=0.20, color=ROLE_COLORS["No prior"])
        # Only flag truncation if noprior didn't reach the same horizon as FAB
        is_truncated = n_w_np < fab_cal.shape[1]
        np_label = (f"NO (TIMEOUT @ w={n_w_np-1})" if is_truncated
                    else "No prior cal")
        ax1.plot(win_np, np_m, color=ROLE_COLORS["No prior"], lw=1.8, label=np_label)
        if is_truncated:
            ax1.axvline(n_w_np - 1, ls=":", c=ROLE_COLORS["No prior"], lw=0.8, alpha=0.6)

    ax1.set_xlabel("Deployment window")
    ax1.set_ylabel("Calibrated accuracy")
    set_panel_label(ax1, "a")
    # Move legend out of the data area to the top of the panel.
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
               fontsize=7.0, frameon=False, ncol=5,
               handlelength=1.4, handletextpad=0.4, columnspacing=0.9)
    ax1.set_ylim(0.0, 0.95)
    ax1.set_xlim(0, fab_cal.shape[1] - 1)
    ax1.text(0.5, 0.78, "Trained-state ref. = 77.1%", transform=ax1.get_yaxis_transform(),
             ha="left", va="bottom", fontsize=7.5, color=ROLE_COLORS["oracle"])

    # Panel b: paired Δ at terminal
    diffs = fab_term - weak_term
    diffs = diffs[~np.isnan(diffs)]
    pos = np.arange(diffs.size)
    bar_color = [ROLE_COLORS["FAB"] if d > 0 else ROLE_COLORS["No prior"] for d in diffs]
    ax2.bar(pos, diffs, color=bar_color, alpha=0.85, edgecolor="black", linewidth=0.4)
    ax2.axhline(0, ls="-", c="black", lw=0.5)
    ax2.axhline(N16_BASELINE_DELTA, ls="--", c=ROLE_COLORS["theory"], lw=1.0,
                label=f"N=16 baseline Δ={N16_BASELINE_DELTA*100:+.1f} pp")
    mean_d = float(np.mean(diffs))
    ax2.axhline(mean_d, ls="-", c=ROLE_COLORS["FAB"], lw=1.2,
                label=f"N=25 mean Δ={mean_d*100:+.1f} pp")
    ax2.set_xticks(pos)
    ax2.set_xticklabels([str(s) for s in pos], fontsize=7)
    ax2.set_xlabel("Drift seed")
    ax2.set_ylabel(r"$\Delta_{\mathrm{FAB-MM}}$ at $w=49$")
    set_panel_label(ax2, "b")
    # Move legend out of the bar/line area to the top of the panel.
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
               fontsize=7.0, frameon=False, ncol=2,
               handlelength=1.4, handletextpad=0.4, columnspacing=1.0)

    fig.tight_layout()
    args.out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(args.out_fig) + ".pdf", bbox_inches="tight")
    fig.savefig(str(args.out_fig) + ".png", bbox_inches="tight", dpi=300)
    print(f"Wrote figure → {args.out_fig}.pdf / .png")


if __name__ == "__main__":
    main()

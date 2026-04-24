"""Analysis for §11.8 v2 ladder.

Consumes `logs/pin_motion_pilot/stage1b_v2_action<A>_<stamp>.json` emitted
by `stage1b_v2_full_metrics.py` and applies the pre-registered statistics:

- Per ε and per metric (P2 pred_gain, P3 om_gain) across N seeds:
    * paired t-test (one-sided, H1: cal better than uncal)
    * Wilcoxon signed-rank (one-sided)
    * Cohen's d_paired = mean_diff / SD_diff
    * BCa bootstrap 95 % CI (5000 replicates over seed index)

- Holm-Bonferroni over the 6-member family {P2, P3} × {ε=1, 5, 20}.

- §11.8(e) outcome table: classifies the observed pattern into one of
  the three pre-committed narrative branches.

Usage:
    python experiments/pin_motion_pilot/analyse_v2_ladder.py \
        --ladder logs/pin_motion_pilot/stage1b_v2_action1_<stamp>.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats


def _paired_t_one_sided(diffs: np.ndarray) -> dict:
    """Paired t-test H0: mean(diff) ≤ 0 vs H1: > 0."""
    n = len(diffs)
    if n < 2:
        return {"t": None, "df": None, "p": None, "d_paired": None}
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    if sd == 0.0:
        return {"t": float("inf") if mean > 0 else 0.0,
                "df": n - 1, "p": 0.0 if mean > 0 else 1.0,
                "d_paired": float("inf") if mean > 0 else 0.0}
    t = mean / (sd / math.sqrt(n))
    p_two = float(stats.t.sf(abs(t), df=n - 1) * 2)
    p_one = p_two / 2 if t > 0 else 1 - p_two / 2
    return {
        "t": float(t),
        "df": n - 1,
        "p": float(p_one),
        "d_paired": float(mean / sd),
    }


def _wilcoxon_one_sided(diffs: np.ndarray) -> dict:
    n = len(diffs)
    if n < 3 or np.all(diffs == 0):
        return {"W": None, "p": None}
    try:
        res = stats.wilcoxon(diffs, alternative="greater", zero_method="wilcox")
        return {"W": float(res.statistic), "p": float(res.pvalue)}
    except ValueError:
        return {"W": None, "p": None}


def _bca_ci(diffs: np.ndarray, n_boot: int = 5000, alpha: float = 0.05,
            seed: int = 0) -> tuple[float, float]:
    """BCa bootstrap CI over seed index."""
    rng = np.random.default_rng(seed)
    n = len(diffs)
    if n < 3:
        return (float("nan"), float("nan"))
    boot_means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = diffs[idx].mean()
    theta = diffs.mean()
    # Bias correction.
    p0 = (boot_means < theta).sum() / n_boot
    p0 = np.clip(p0, 1e-6, 1 - 1e-6)
    z0 = stats.norm.ppf(p0)
    # Acceleration via jackknife.
    jack = np.array([np.delete(diffs, i).mean() for i in range(n)])
    jack_mean = jack.mean()
    num = ((jack_mean - jack) ** 3).sum()
    den = 6.0 * (((jack_mean - jack) ** 2).sum() ** 1.5)
    a = num / den if den > 0 else 0.0
    z_lo = stats.norm.ppf(alpha / 2)
    z_hi = stats.norm.ppf(1 - alpha / 2)
    adj_lo = stats.norm.cdf(z0 + (z0 + z_lo) / (1 - a * (z0 + z_lo)))
    adj_hi = stats.norm.cdf(z0 + (z0 + z_hi) / (1 - a * (z0 + z_hi)))
    lo = float(np.quantile(boot_means, adj_lo))
    hi = float(np.quantile(boot_means, adj_hi))
    return lo, hi


def _holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjustment for a family of size len(p_values)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.zeros(m)
    running_max = 0.0
    for k, idx in enumerate(order):
        raw = p_values[idx] * (m - k)
        running_max = max(running_max, min(raw, 1.0))
        adj[idx] = running_max
    return adj.tolist()


def _classify_outcome(pred_gain_by_eps: dict, om_gain_by_eps: dict,
                      p2_thresh: float = 0.30, om_thresh: float = 0.20) -> str:
    """Map observed pattern to one of the three §11.8(e) narratives."""
    def _pass(mean, thresh, p_raw):
        return mean is not None and mean > thresh and (p_raw is not None and p_raw < 0.05)

    p2_at_1 = _pass(pred_gain_by_eps.get(1.0, {}).get("mean"),  p2_thresh,
                    pred_gain_by_eps.get(1.0, {}).get("t_p"))
    p2_at_5 = _pass(pred_gain_by_eps.get(5.0, {}).get("mean"),  p2_thresh,
                    pred_gain_by_eps.get(5.0, {}).get("t_p"))
    p2_at_20 = _pass(pred_gain_by_eps.get(20.0, {}).get("mean"), p2_thresh,
                     pred_gain_by_eps.get(20.0, {}).get("t_p"))

    if p2_at_20 and p2_at_5:
        return "reference"
    if p2_at_20 and not p2_at_5 and not p2_at_1:
        return "deep_drift_only"
    if not (p2_at_1 or p2_at_5 or p2_at_20):
        return "calibrator_fails"
    return "mixed"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder", required=True, type=Path,
                    help="Path to the stage1b_v2_*.json ladder summary.")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None,
                    help="Where to write the analysis JSON (default: alongside ladder).")
    args = ap.parse_args()

    with open(args.ladder) as fh:
        ladder = json.load(fh)

    print(f"[analyse] ladder: {args.ladder}")
    print(f"[analyse] action: {ladder['action']}, seeds: {ladder['seeds']}")

    # Flatten per-seed records.
    results_per_eps: dict = {}
    for eps_block in ladder["ladder"]:
        eps = float(eps_block["eps_scale"])
        rows = []
        for r in eps_block["seed_results"]:
            rows.append({
                "seed": r["seed"],
                "pred_gain": float(r["prediction"]["gain"]),
                "pred_cal": float(r["prediction"]["mse_cal"]),
                "pred_uncal": float(r["prediction"]["mse_uncal"]),
                "om_gain": float(r["output_match"]["gain"]),
                "om_cal": float(r["output_match"]["mpjpe_cal_vs_oracle"]),
                "om_uncal": float(r["output_match"]["mpjpe_uncal_vs_oracle"]),
                "eta_mzi": float(r["recovery"]["eta_mzi"]),
                "eta_nl": float(r["recovery"]["eta_nl"]),
                "cos_mzi": float(r["recovery"]["cos_mzi"]),
                "cos_nl": float(r["recovery"]["cos_nl"]),
                "mpjpe_oracle_gt": float(r["oracle_vs_gt"]["mpjpe_vs_gt"]),
                "mpjpe_uncal_gt": float(r["uncal_vs_gt"]["mpjpe_vs_gt"]),
                "mpjpe_cal_gt": float(r["cal_vs_gt"]["mpjpe_vs_gt"]),
            })
        results_per_eps[eps] = rows

    # Apply tests per metric × ε.
    family = []       # (metric, eps, p_raw)
    summary_by_eps = {}
    for eps in sorted(results_per_eps.keys()):
        rows = results_per_eps[eps]
        cell = {"eps": eps, "n": len(rows), "per_seed": rows}

        for metric_key, label in [("pred_gain", "P2"), ("om_gain", "P3")]:
            vals = np.array([r[metric_key] for r in rows], dtype=np.float64)
            t = _paired_t_one_sided(vals)
            w = _wilcoxon_one_sided(vals)
            lo, hi = _bca_ci(vals, n_boot=args.n_boot, alpha=args.alpha,
                             seed=args.bootstrap_seed)
            cell[metric_key] = {
                "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "median": float(np.median(vals)),
                "min": float(vals.min()),
                "max": float(vals.max()),
                "t_p": t["p"], "t_stat": t["t"], "df": t["df"],
                "d_paired": t["d_paired"],
                "wilcoxon_p": w["p"], "wilcoxon_W": w["W"],
                "ci95_lo": lo, "ci95_hi": hi,
            }
            if t["p"] is not None:
                family.append((label, eps, t["p"]))

        # P1 recovery and P4 GT-reference — reported descriptively only.
        cell["P1_eta_mzi_mean"] = float(np.mean([r["eta_mzi"] for r in rows]))
        cell["P1_eta_nl_mean"] = float(np.mean([r["eta_nl"] for r in rows]))
        cell["P1_cos_mzi_mean"] = float(np.mean([r["cos_mzi"] for r in rows]))
        cell["P1_cos_nl_mean"] = float(np.mean([r["cos_nl"] for r in rows]))
        cell["P4_mpjpe_gt_mean"] = {
            "oracle": float(np.mean([r["mpjpe_oracle_gt"] for r in rows])),
            "uncal": float(np.mean([r["mpjpe_uncal_gt"] for r in rows])),
            "cal": float(np.mean([r["mpjpe_cal_gt"] for r in rows])),
        }
        summary_by_eps[eps] = cell

    # Holm-6.
    p_raw = [f[2] for f in family]
    p_adj = _holm(p_raw) if p_raw else []
    holm_table = []
    for (label, eps, p_r), p_a in zip(family, p_adj):
        holm_table.append({
            "metric": label, "eps": eps,
            "p_raw": float(p_r), "p_holm": float(p_a),
            "reject_raw_05": p_r < 0.05,
            "reject_holm_05": p_a < 0.05,
        })

    # Outcome classification on pred_gain only (P2 is primary).
    pg = {eps: summary_by_eps[eps]["pred_gain"] for eps in summary_by_eps}
    og = {eps: summary_by_eps[eps]["om_gain"] for eps in summary_by_eps}
    outcome = _classify_outcome(pg, og)

    out = {
        "ladder_source": str(args.ladder),
        "alpha": args.alpha,
        "n_boot": args.n_boot,
        "family_size": len(family),
        "summary_by_eps": summary_by_eps,
        "holm_table": holm_table,
        "outcome_branch": outcome,
        "outcome_description": {
            "reference": "P2 passes at ε=20 and ε=5. Regime-dependent recovery headline.",
            "deep_drift_only": "P2 passes only at ε=20. Reduced-scope headline.",
            "calibrator_fails": "P2 null everywhere. Negative-result headline.",
            "mixed": "Non-pre-committed pattern; requires post-hoc adjudication.",
        }[outcome],
    }

    out_path = args.out or args.ladder.with_suffix(".analysis.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)

    # Human-readable summary.
    print("\n[analyse] ===== per-ε summary =====")
    print(f"{'ε':>4} {'N':>3} "
          f"{'P1_η_mzi':>10} {'P2_pred_gain':>14} {'P2_p_raw':>10} {'P2_p_holm':>10} "
          f"{'P3_om_gain':>12} {'P3_p_raw':>10} {'P3_p_holm':>10} "
          f"{'P4_cal_gt':>10} {'P4_oracle_gt':>13}")
    for eps in sorted(summary_by_eps.keys()):
        cell = summary_by_eps[eps]
        pg2 = cell["pred_gain"]
        og2 = cell["om_gain"]
        # Lookup holm adjustments.
        p2_holm = next((h["p_holm"] for h in holm_table if h["metric"] == "P2" and h["eps"] == eps), None)
        p3_holm = next((h["p_holm"] for h in holm_table if h["metric"] == "P3" and h["eps"] == eps), None)
        print(
            f"{eps:>4.0f} {cell['n']:>3d} "
            f"{cell['P1_eta_mzi_mean']:>+10.3f} "
            f"{pg2['mean']:>+14.3f} "
            f"{(pg2['t_p'] or float('nan')):>10.4f} "
            f"{(p2_holm or float('nan')):>10.4f} "
            f"{og2['mean']:>+12.3f} "
            f"{(og2['t_p'] or float('nan')):>10.4f} "
            f"{(p3_holm or float('nan')):>10.4f} "
            f"{cell['P4_mpjpe_gt_mean']['cal']:>10.4f} "
            f"{cell['P4_mpjpe_gt_mean']['oracle']:>13.4f}"
        )
    print(f"\n[analyse] outcome branch: {outcome}")
    print(f"[analyse]   = {out['outcome_description']}")
    print(f"[analyse] report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

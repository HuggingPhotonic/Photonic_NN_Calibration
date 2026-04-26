"""§11.13 Yan-aligned analyzer — recovered_frac across ε ladder + per-action.

Reads merged JSON from `scripts/nandi/merge_pin_v2_kalman.py` (already handles
both legacy and Yan-aligned schemas via the `final` key payload). Computes:

  - per-(eps, W, action) mean/SD of pred_recovered_frac, mpjpe_recovered_frac
  - PASS_T1 (mpjpe_recovered_frac ≥ 0.30 at ε=1) per PREREG §11.13(d)
  - PASS_T2 (mpjpe_recovered_frac ≥ 0.20 at ε=5)
  - one-sample t-test against the PASS thresholds

Output:
  - JSON summary at <input>.analysis_yan.json
  - Pretty table to stdout
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats


def _extract(rows: list[dict], key: str) -> np.ndarray:
    return np.asarray([r["final"][key] for r in rows], dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True,
                    help="merged Nandi JSON (from merge_pin_v2_kalman.py)")
    ap.add_argument("--threshold-eps1", type=float, default=0.30,
                    help="PASS threshold for mpjpe_recovered_frac at ε=1")
    ap.add_argument("--threshold-eps5", type=float, default=0.20,
                    help="PASS threshold for mpjpe_recovered_frac at ε=5")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    in_path = Path(args.in_path)
    d = json.loads(in_path.read_text())
    ladder = d["ladder"]

    rows_by_cond: dict[tuple[float, int], list[dict]] = {}
    for row in ladder:
        eps = float(row["eps_scale"])
        W = int(row["W"])
        rows_by_cond[(eps, W)] = row["seed_results"]

    out: dict = {"by_condition": {}, "PASS_T1_eps1": None, "PASS_T2_eps5": None}

    print("=" * 100)
    print(f"§11.13 Yan-aligned analysis — {in_path.name}")
    print("=" * 100)
    print(f"{'eps':>4} {'W':>3} {'N':>3}  "
          f"{'pred_rec_frac':>22}  {'mpjpe_rec_frac':>22}  "
          f"{'shrink_w':>10}  {'PASS':>6}")
    print("-" * 100)

    for (eps, W), seed_results in sorted(rows_by_cond.items()):
        n = len(seed_results)
        if n == 0:
            continue
        prec = _extract(seed_results, "pred_recovered_frac")
        try:
            mrec = _extract(seed_results, "mpjpe_recovered_frac")
        except KeyError:
            mrec = np.full(n, np.nan)
        try:
            shrink = _extract(seed_results, "shrink_w_mean")
        except KeyError:
            shrink = np.full(n, np.nan)

        thresh = args.threshold_eps1 if abs(eps - 1.0) < 1e-9 else (
            args.threshold_eps5 if abs(eps - 5.0) < 1e-9 else None)
        if thresh is not None and n >= 2:
            t_stat, p = stats.ttest_1samp(mrec, thresh, alternative="greater")
            passes = bool(p < 0.05 and mrec.mean() >= thresh)
        else:
            t_stat, p, passes = None, None, None

        sd_p = prec.std(ddof=1) if n > 1 else 0.0
        sd_m = mrec.std(ddof=1) if n > 1 else 0.0
        sd_s = shrink.std(ddof=1) if n > 1 else 0.0

        flag = "PASS" if passes else ("FAIL" if passes is False else "—")
        print(f"{eps:>4.0f} {W:>3d} {n:>3d}  "
              f"{prec.mean():+7.3f} ± {sd_p:5.3f}    "
              f"{mrec.mean():+7.3f} ± {sd_m:5.3f}    "
              f"{shrink.mean():>5.3f}±{sd_s:.3f}  "
              f"{flag:>6}")

        cond_summary = {
            "eps": eps, "W": W, "n_seeds": n,
            "pred_rec_mean": float(prec.mean()),
            "pred_rec_sd": float(sd_p),
            "mpjpe_rec_mean": float(mrec.mean()),
            "mpjpe_rec_sd": float(sd_m),
            "shrink_w_mean": float(shrink.mean()),
        }
        if thresh is not None and n >= 2:
            cond_summary.update({
                "threshold": thresh,
                "t_stat": float(t_stat),
                "p_one_sided": float(p),
                "PASS": passes,
            })
        out["by_condition"][f"eps{eps:.0f}_W{W}"] = cond_summary

        if abs(eps - 1.0) < 1e-9 and W == 5:
            out["PASS_T1_eps1"] = passes
        if abs(eps - 5.0) < 1e-9 and W == 5:
            out["PASS_T2_eps5"] = passes

    print()
    print(f"§11.13(d) PASS criterion: T1 (mpjpe_rec ≥ {args.threshold_eps1} at ε=1) AND T2 (≥ {args.threshold_eps5} at ε=5)")
    print(f"  T1 PASS: {out['PASS_T1_eps1']}")
    print(f"  T2 PASS: {out['PASS_T2_eps5']}")
    overall_pass = bool(out["PASS_T1_eps1"]) and bool(out["PASS_T2_eps5"])
    print(f"  OVERALL: {'PASS' if overall_pass else 'partial/FAIL'}")
    out["overall_PASS"] = overall_pass

    out_path = Path(args.out) if args.out else in_path.with_suffix(".analysis_yan.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

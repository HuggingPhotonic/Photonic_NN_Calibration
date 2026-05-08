"""§11.9 analyzer — Holm on C1/C2 contrasts with BCa CI.

Reads the stage1b_v2_kalman_*.json ladder. For each eps ∈ {5, 20}:
  paired lift ΔPG := pred_gain(W=5) − pred_gain(W=1) across seeds.
Reports Cohen's d_paired, paired t-test, Wilcoxon signed-rank, 95% BCa
bootstrap CI (5000 replicates). Applies Holm-Bonferroni over the 2-member
family {C1=ΔPG@ε5, C2=ΔPG@ε20}.

Also reports P5 mechanism: paired lift Δd_eff_proxy := d_eff_proxy(W=5) −
d_eff_proxy(W=1). P5 is a sanity gate (if null, stop-the-line per
§11.9(e)), not part of the Holm family.

Usage:
    python experiments/pin_motion_pilot/analyse_v2_kalman.py \
        --in logs/pin_motion_pilot/stage1b_v2_kalman_action1_<stamp>.json \
        --single-window-ref logs/pin_motion_pilot/stage1b_v2_action1_20260424_052227.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

try:
    from scipy import stats  # type: ignore
except Exception:  # pragma: no cover
    stats = None


# ---------------------------------------------------------------------------
# Core stats
# ---------------------------------------------------------------------------


def _paired_t_two_sided(diffs: np.ndarray) -> tuple[float, float]:
    n = len(diffs)
    if n < 2:
        return (float("nan"), float("nan"))
    sd = float(diffs.std(ddof=1))
    if sd == 0.0:
        return (float("inf"), 0.0)
    t = float(diffs.mean()) / (sd / math.sqrt(n))
    if stats is None:
        # Normal-approx fallback.
        from math import erf
        p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(t) / math.sqrt(2.0))))
    else:
        p = float(2.0 * (1.0 - stats.t.cdf(abs(t), df=n - 1)))
    return (t, p)


def _cohens_d_paired(diffs: np.ndarray) -> float:
    if len(diffs) < 2:
        return float("nan")
    sd = float(diffs.std(ddof=1))
    if sd == 0.0:
        return float("inf") if diffs.mean() > 0 else (float("-inf") if diffs.mean() < 0 else 0.0)
    return float(diffs.mean() / sd)


def _wilcoxon_two_sided(diffs: np.ndarray) -> float:
    if stats is None or len(diffs) < 2:
        return float("nan")
    nonzero = diffs[diffs != 0]
    if len(nonzero) < 2:
        return float("nan")
    try:
        _, p = stats.wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
        return float(p)
    except Exception:
        return float("nan")


def _bca_ci(diffs: np.ndarray, n_boot: int = 5000, alpha: float = 0.05,
            seed: int = 0) -> tuple[float, float]:
    """BCa bootstrap 95% CI on the mean."""
    if len(diffs) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stat = float(diffs.mean())
    boot_stats = np.empty(n_boot, dtype=np.float64)
    n = len(diffs)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_stats[i] = diffs[idx].mean()

    # Bias correction z_0.
    frac_below = float((boot_stats < stat).mean())
    # Clamp to avoid inf from ppf at 0 or 1.
    frac_below = min(max(frac_below, 1.0 / (2 * n_boot)), 1.0 - 1.0 / (2 * n_boot))
    if stats is None:
        # Inverse Phi via Beasley-Springer/Moro approx too fussy; fall back
        # to percentile CI if scipy absent.
        q_lo = float(np.quantile(boot_stats, alpha / 2))
        q_hi = float(np.quantile(boot_stats, 1 - alpha / 2))
        return (q_lo, q_hi)
    z0 = float(stats.norm.ppf(frac_below))

    # Acceleration via jackknife.
    jack = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        jack[i] = diffs[mask].mean()
    jack_mean = jack.mean()
    num = ((jack_mean - jack) ** 3).sum()
    den = 6.0 * (((jack_mean - jack) ** 2).sum() ** 1.5)
    a = float(num / den) if den > 0 else 0.0

    z_lo = stats.norm.ppf(alpha / 2)
    z_hi = stats.norm.ppf(1 - alpha / 2)
    alpha_lo = float(stats.norm.cdf(z0 + (z0 + z_lo) / (1 - a * (z0 + z_lo))))
    alpha_hi = float(stats.norm.cdf(z0 + (z0 + z_hi) / (1 - a * (z0 + z_hi))))
    ci_lo = float(np.quantile(boot_stats, alpha_lo))
    ci_hi = float(np.quantile(boot_stats, alpha_hi))
    return (ci_lo, ci_hi)


def summarize_diffs(diffs: np.ndarray) -> dict:
    t, p_t = _paired_t_two_sided(diffs)
    d = _cohens_d_paired(diffs)
    p_w = _wilcoxon_two_sided(diffs)
    ci_lo, ci_hi = _bca_ci(diffs)
    return {
        "n": int(len(diffs)),
        "mean": float(diffs.mean()) if len(diffs) else float("nan"),
        "sd": float(diffs.std(ddof=1)) if len(diffs) > 1 else float("nan"),
        "cohens_d_paired": d,
        "t": t, "p_t_two_sided": p_t,
        "p_wilcoxon_two_sided": p_w,
        "bca_ci_95": [ci_lo, ci_hi],
        "diffs": diffs.tolist(),
    }


def holm_bonferroni(ps: list[float]) -> list[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * ps[i]
        val = min(val, 1.0)
        running_max = max(running_max, val)
        adj[i] = running_max
    return adj


# ---------------------------------------------------------------------------
# Ladder wrangling
# ---------------------------------------------------------------------------


def _index_ladder(ladder: list[dict]) -> dict[tuple[float, int], dict]:
    out: dict[tuple[float, int], dict] = {}
    for row in ladder:
        out[(float(row["eps_scale"]), int(row["W"]))] = row
    return out


def _extract_pred_gain(row: dict, seeds: list[int]) -> np.ndarray:
    by_seed = {r["seed"]: r["final"]["pred_gain"] for r in row["seed_results"]}
    return np.asarray([by_seed[s] for s in seeds], dtype=np.float64)


def _extract_d_eff_proxy(row: dict, seeds: list[int]) -> np.ndarray:
    by_seed = {r["seed"]: r["final"]["d_eff_proxy"] for r in row["seed_results"]}
    return np.asarray([by_seed[s] for s in seeds], dtype=np.float64)


def _extract_om_gain(row: dict, seeds: list[int]) -> np.ndarray | None:
    """om_gain may be missing in older ladder JSONs (pre-2026-04-25 driver)."""
    try:
        by_seed = {r["seed"]: r["final"]["om_gain"] for r in row["seed_results"]}
    except KeyError:
        return None
    return np.asarray([by_seed[s] for s in seeds], dtype=np.float64)


def _extract_single_window_om_gain(single_row: dict, seeds: list[int]) -> np.ndarray | None:
    """§11.8 v2 ladder om_gain at matching eps for the seeds."""
    try:
        by_seed = {r["seed"]: r["output_match"]["gain"] for r in single_row["seed_results"]}
    except KeyError:
        return None
    return np.asarray([by_seed[s] for s in seeds], dtype=np.float64)


def _extract_single_window_pg(single_row: dict, seeds: list[int]) -> np.ndarray:
    """§11.8 v2 ladder pred_gain at matching eps for the seeds."""
    by_seed = {r["seed"]: r["prediction"]["gain"] for r in single_row["seed_results"]}
    return np.asarray([by_seed[s] for s in seeds], dtype=np.float64)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True,
                    help="stage1b_v2_kalman_*.json path")
    ap.add_argument("--single-window-ref", dest="ref_path", default=None,
                    help="§11.8 v2 ladder JSON — if provided, use its pred_gain "
                         "values as W=1 reference instead of re-running W=1 "
                         "here. Per §11.9(c), W=1 is reused verbatim from §11.8.")
    ap.add_argument("--eps-c1", type=float, default=5.0)
    ap.add_argument("--eps-c2", type=float, default=20.0)
    ap.add_argument("--W-high", type=int, default=5)
    ap.add_argument("--W-low", type=int, default=1)
    ap.add_argument("--out", dest="out_path", default=None,
                    help="Output JSON path (default: <in>.analysis.json)")
    args = ap.parse_args()

    in_path = Path(args.in_path)
    ladder_data = json.loads(in_path.read_text())
    ladder = ladder_data["ladder"]
    seeds_all = list(ladder_data["seeds"])
    idx = _index_ladder(ladder)

    # W=1 pred_gain: prefer §11.8 v2 reference if provided.
    ref_data = None
    if args.ref_path:
        ref_data = json.loads(Path(args.ref_path).read_text())
        ref_ladder = ref_data["ladder"]

        def _ref_row(eps: float) -> dict | None:
            for row in ref_ladder:
                if abs(float(row["eps_scale"]) - eps) < 1e-9:
                    return row
            return None

        # Restrict the contrast to seeds present in BOTH the §11.9 ladder
        # AND the §11.8 reference (typically [10835..10839]).
        ref_seeds = set()
        for r in ref_ladder:
            for s in r["seed_results"]:
                ref_seeds.add(int(s["seed"]))
        seeds = [s for s in seeds_all if s in ref_seeds]
        if not seeds:
            raise ValueError("No seed overlap between §11.9 ladder and §11.8 reference.")
    else:
        seeds = seeds_all

    def _pg_W1(eps: float) -> np.ndarray:
        if ref_data is not None:
            row = _ref_row(eps)
            if row is None:
                raise KeyError(f"ε={eps} not in single-window reference ladder")
            return _extract_single_window_pg(row, seeds)
        row = idx.get((eps, args.W_low))
        if row is None:
            raise KeyError(f"(eps={eps}, W={args.W_low}) not in ladder")
        return _extract_pred_gain(row, seeds)

    def _pg_Wh(eps: float) -> np.ndarray:
        row = idx.get((eps, args.W_high))
        if row is None:
            raise KeyError(f"(eps={eps}, W={args.W_high}) not in ladder")
        return _extract_pred_gain(row, seeds)

    def _de_W(eps: float, W: int) -> np.ndarray:
        row = idx.get((eps, W))
        if row is None:
            raise KeyError(f"(eps={eps}, W={W}) not in ladder")
        return _extract_d_eff_proxy(row, seeds)

    # Contrasts.
    c1_high = _pg_Wh(args.eps_c1)
    c1_low = _pg_W1(args.eps_c1)
    c2_high = _pg_Wh(args.eps_c2)
    c2_low = _pg_W1(args.eps_c2)
    c1_diffs = c1_high - c1_low
    c2_diffs = c2_high - c2_low

    c1 = summarize_diffs(c1_diffs); c1["name"] = "C1_pred_gain_W5vsW1_eps5"
    c2 = summarize_diffs(c2_diffs); c2["name"] = "C2_pred_gain_W5vsW1_eps20"

    # Holm over 2-member family {C1, C2} on t-test p-values.
    adj = holm_bonferroni([c1["p_t_two_sided"], c2["p_t_two_sided"]])
    c1["p_t_holm"] = adj[0]
    c2["p_t_holm"] = adj[1]

    # Pass/inconclusive/fail decisions per §11.9(d).
    def _decision(c: dict) -> str:
        d = abs(c["cohens_d_paired"])
        p = c["p_t_holm"]
        if d >= 1.0 and p < 0.05:
            return "PASS"
        if d < 1.0:
            return "INCONCLUSIVE"
        if p >= 0.05 and d < 0.5:
            return "FAIL"
        return "AMBIGUOUS"
    c1["decision"] = _decision(c1)
    c2["decision"] = _decision(c2)

    # P5 mechanism gate (lift on d_eff_proxy). Reported per-eps; no Holm since
    # this is a mechanism sanity check, not a primary claim.
    p5 = {}
    for label, eps in [("eps5", args.eps_c1), ("eps20", args.eps_c2)]:
        # For P5 we always use the W=1 arm from THIS run (not from §11.8 v2,
        # since §11.8 didn't record d_eff_proxy).
        row_lo = idx.get((eps, args.W_low))
        row_hi = idx.get((eps, args.W_high))
        if row_lo is None or row_hi is None:
            p5[label] = {"error": f"W={args.W_low} or W={args.W_high} missing at eps={eps}"}
            continue
        hi = _extract_d_eff_proxy(row_hi, seeds)
        lo = _extract_d_eff_proxy(row_lo, seeds)
        diffs = hi - lo
        p5[label] = summarize_diffs(diffs)
        p5[label]["name"] = f"P5_d_eff_proxy_W{args.W_high}vsW{args.W_low}_{label}"

    # P3 om_gain auxiliary contrasts (uncorrected; PREREG limits Holm to
    # pred_gain). Reports W=W_high vs reference W=1 (from §11.8 if provided)
    # so we can directly answer "did multi-window pooling lift om_gain at ε=5?"
    om = {}
    for label, eps in [("eps5", args.eps_c1), ("eps20", args.eps_c2)]:
        row_hi = idx.get((eps, args.W_high))
        if row_hi is None:
            om[label] = {"error": f"W={args.W_high} missing at eps={eps}"}
            continue
        hi = _extract_om_gain(row_hi, seeds)
        if hi is None:
            om[label] = {"error": "om_gain not in §11.9 driver output (re-run with c8aa048+)"}
            continue
        if ref_data is not None:
            ref_row = _ref_row(eps)
            lo = _extract_single_window_om_gain(ref_row, seeds) if ref_row else None
        else:
            row_lo = idx.get((eps, args.W_low))
            lo = _extract_om_gain(row_lo, seeds) if row_lo else None
        if lo is None:
            om[label] = {"error": "single-window om_gain ref unavailable"}
            continue
        diffs = hi - lo
        s = summarize_diffs(diffs)
        s["name"] = f"om_gain_W{args.W_high}vsW1_{label}"
        s["mean_high"] = float(hi.mean())
        s["mean_low"] = float(lo.mean())
        om[label] = s

    out = {
        "ladder_json": str(in_path),
        "single_window_ref": args.ref_path,
        "seeds": seeds,
        "W_low": args.W_low, "W_high": args.W_high,
        "C1": c1, "C2": c2,
        "P5": p5,
        "om_gain_aux": om,
        "holm_family": ["C1", "C2"],
    }
    out_path = Path(args.out_path) if args.out_path else in_path.with_suffix(".analysis.json")
    out_path.write_text(json.dumps(out, indent=2))

    # Pretty table.
    def _row(c: dict) -> str:
        ci_lo, ci_hi = c["bca_ci_95"]
        return (
            f"{c['name']:<36} n={c['n']:<2} "
            f"mean={c['mean']:+.4f} "
            f"d={c['cohens_d_paired']:+.2f} "
            f"t={c['t']:+.2f} p_t={c['p_t_two_sided']:.4f} "
            f"p_holm={c['p_t_holm']:.4f} "
            f"BCa=[{ci_lo:+.4f},{ci_hi:+.4f}] "
            f"→ {c['decision']}"
        )

    print("===== §11.9 HOLM CONTRASTS (C1, C2) =====")
    print(_row(c1))
    print(_row(c2))
    print("\n===== §11.9 P5 MECHANISM (no Holm) =====")
    for label, p in p5.items():
        if "error" in p:
            print(f"{label}: {p['error']}")
            continue
        ci_lo, ci_hi = p["bca_ci_95"]
        print(
            f"{p['name']:<36} n={p['n']:<2} "
            f"mean={p['mean']:+.2f} "
            f"d={p['cohens_d_paired']:+.2f} "
            f"p_t={p['p_t_two_sided']:.4f} "
            f"BCa=[{ci_lo:+.2f},{ci_hi:+.2f}]"
        )
    print("\n===== §11.9 P3 om_gain (auxiliary, uncorrected) =====")
    for label, p in om.items():
        if "error" in p:
            print(f"{label}: {p['error']}")
            continue
        ci_lo, ci_hi = p["bca_ci_95"]
        print(
            f"{p['name']:<36} n={p['n']:<2} "
            f"hi={p['mean_high']:+.3f} lo={p['mean_low']:+.3f} "
            f"Δ={p['mean']:+.3f} d={p['cohens_d_paired']:+.2f} "
            f"p_t={p['p_t_two_sided']:.4f} "
            f"BCa=[{ci_lo:+.3f},{ci_hi:+.3f}]"
        )
    print(f"\n[analysis] wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

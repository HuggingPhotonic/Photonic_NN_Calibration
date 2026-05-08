"""Paired analysis for the Clements pilot — 3×3 factorial, A1-d spec.

Reads every seed_*.json in the output directory and runs the paired
comparison pipeline across the (prior_mode × transition_mode × snr)
factorial. Primary metric is `entropy_theta` (PREREG §1: posterior
entropy of θ_dyn residuals — the φ block has a non-informative
fabrication prior and would drown out the signal at 56 dims).

The analysis is structured around the four paper claims, under the
PREREG §9 A1-d 6-member confirmatory family:

  Claim A  (static prior effect, within FROZEN)
      A1: entropy_theta(FAB, FROZEN, hi_snr) < entropy_theta(WEAK, FROZEN, hi_snr)
      A2: entropy_theta(FAB, FROZEN, hi_snr) < entropy_theta(NO,   FROZEN, hi_snr)
      A3: entropy_theta(FAB, FROZEN, low_snr) < entropy_theta(WEAK, FROZEN, low_snr)

  Claim B  (transition physics effect, within FAB)
      B1: entropy_theta(FAB, PHYSICS_RELAY, hi) < entropy_theta(FAB, FROZEN, hi)
        — B1 confounds mean-propagation and σ-inflation.
      B2: entropy_theta(FAB, PHYSICS_RELAY, hi) < entropy_theta(FAB, POSTERIOR_RELAY, hi)
        — B2 isolates the σ-inflation mechanism: both carry μ forward,
          only PHYSICS_RELAY inflates σ via the AR(1) Kalman predict.
          Promoted to the confirmatory family at A1-d (2).

  Claim C  (interaction — does static × transition compose?)  [A1-d (3): two-sided]
      C1: ΔFAB_WEAK(PHYSICS_RELAY) − ΔFAB_WEAK(FROZEN) ≠ 0
        — Two-sided. Negative rejection ⇒ original C1 (static × dynamic
          physics multiply). Positive rejection ⇒ σ-homogenization under
          PHYSICS erodes static-prior advantage over long horizons.
          No rejection ⇒ no evidence of interaction beyond additive.

  Claim D  (chain of custody)
        not tested statistically; fab_std_provenance.json + run_provenance.json
        serve as the audit artifacts.

Multiple-comparison correction is Holm-Bonferroni across the 6-member
family {A1, A2, A3, B1, B2, C1}. Per A1-d (4) the results section also
MUST publish an entropy-gap decomposition table per (mode, transition,
snr) cell: mechanical (prior-already-below-data-floor) vs data-driven
contraction — this is a transparency mandate, not a Holm test.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import numpy as np

from src.stats.paired import holm_bonferroni, paired_comparison


# Prior θ-block width per mode, constant across θ dims. Matches the
# construction in src/priors/modes.py and experiments/clements_pilot/audit.py.
# Values are frozen alongside config.yaml (physics pushforward from the
# Lumerical LUT); any change to the config's `prior` block must mirror here
# or the decomposition ceases to reflect what ran.
THETA_DIM = 28
PHI_DIM = 28
_SIGMA_THETA_FAB = 0.0953
_SIGMA_PHI_FAB = 1.8138
_SIGMA_RMS = math.sqrt(
    (THETA_DIM * _SIGMA_THETA_FAB ** 2 + PHI_DIM * _SIGMA_PHI_FAB ** 2)
    / (THETA_DIM + PHI_DIM)
)
SIGMA_PRIOR_THETA = {
    "fabrication_scale": _SIGMA_THETA_FAB,
    "weak_gaussian": _SIGMA_RMS,
    "no_prior": 4.0 * _SIGMA_RMS,
}
SIGMA_PRIOR_PHI = {
    "fabrication_scale": _SIGMA_PHI_FAB,
    "weak_gaussian": _SIGMA_RMS,
    "no_prior": 4.0 * _SIGMA_RMS,
}


def _per_phase_prior_std(mode: str) -> np.ndarray:
    """56-dim per-phase prior std vector for a given mode.

    First THETA_DIM entries are θ-block, next PHI_DIM are φ-block.
    Matches the run-time `fab_std` construction in run.py:build_fab_std.
    """
    sig = np.empty(THETA_DIM + PHI_DIM, dtype=np.float64)
    sig[:THETA_DIM] = SIGMA_PRIOR_THETA[mode]
    sig[THETA_DIM:] = SIGMA_PRIOR_PHI[mode]
    return sig


def _sigma_post_from_H(H: float, dim: int = THETA_DIM) -> float:
    """Isotropic-equivalent posterior σ from a block entropy H.

    H = 0.5·d·log(2πe) + Σ log(σ_i)  →  σ_eq = exp((H − 0.5·d·log(2πe))/d)
    under isotropy. Posterior anisotropy (different identifiability per
    θ dim) is acknowledged as a limitation in PREREG §9 A1-d (4).
    """
    return math.exp((H - 0.5 * dim * math.log(2 * math.pi * math.e)) / dim)


def entropy_decomposition_table(records: list[dict]) -> list[dict]:
    """PREREG §9 A1-d (4) mandatory transparency panel.

    Per (mode, transition, snr) cell: decompose the total entropy gap on
    `entropy_theta` relative to NO_PRIOR (same transition, same snr) into
        mechanical  = d · max(0, log(σ_floor / σ_prior_mode))
        data_driven = total_gap − mechanical
    where σ_floor is the NO_PRIOR posterior isotropic-σ (data-only floor
    approximation) and σ_prior_mode is the θ-block prior width for `mode`.

    Interpretation:
    - mechanical ≫ data_driven ⇒ the mode's advantage is structural (prior
      is already tighter than the data can resolve), not information-gain.
    - data_driven dominates    ⇒ the mode's advantage is genuine posterior
      contraction by the data (prior helps, but data is doing the work).

    Returns one row per cell. NO_PRIOR rows have total_gap = 0 by
    construction and are kept as the reference baseline.
    """
    # Group entropy_theta per cell: list of per-seed means.
    buckets: dict[tuple[str, str, str], dict[int, list[float]]] = {}
    for r in records:
        if r.get("entropy_theta") is None:
            continue
        key = (r["mode"], r.get("transition", "frozen"), r["snr_condition"])
        by_seed = buckets.setdefault(key, {})
        by_seed.setdefault(r["seed"], []).append(float(r["entropy_theta"]))

    # Grand mean per cell (mean-of-per-seed-means).
    H_cell: dict[tuple[str, str, str], float] = {}
    for key, by_seed in buckets.items():
        seed_means = [float(np.mean(vs)) for vs in by_seed.values()]
        H_cell[key] = float(np.mean(seed_means))

    rows: list[dict] = []
    for (mode, trans, snr), H_mode in sorted(H_cell.items()):
        key_nopr = ("no_prior", trans, snr)
        if key_nopr not in H_cell:
            # Can't decompose without a NO_PRIOR reference; skip.
            continue
        H_nopr = H_cell[key_nopr]
        sigma_floor = _sigma_post_from_H(H_nopr)
        sigma_post = _sigma_post_from_H(H_mode)
        sigma_prior = SIGMA_PRIOR_THETA.get(mode, float("nan"))

        total_gap = H_nopr - H_mode
        if math.isfinite(sigma_prior) and sigma_floor > 0 and sigma_prior > 0:
            mechanical = THETA_DIM * max(0.0, math.log(sigma_floor / sigma_prior))
        else:
            mechanical = 0.0
        data_driven = total_gap - mechanical
        if abs(total_gap) < 1e-9:
            pct_mechanical = 0.0
        else:
            pct_mechanical = 100.0 * mechanical / abs(total_gap)

        rows.append({
            "mode": mode,
            "transition": trans,
            "snr_condition": snr,
            "H_theta": H_mode,
            "H_theta_no_prior": H_nopr,
            "sigma_post_equiv": sigma_post,
            "sigma_floor": sigma_floor,
            "sigma_prior_theta": sigma_prior,
            "total_gap_nats": total_gap,
            "mechanical_nats": mechanical,
            "data_driven_nats": data_driven,
            "pct_mechanical": pct_mechanical,
        })
    return rows


def prior_coverage_frozen_table(records: list[dict]) -> list[dict]:
    """PREREG §11.3 I-c FROZEN-only prior coverage.

    For FROZEN records (prior centred at z_ref), compute the fraction of
    phases with |z_true − z_ref| < 1.96·σ_prior[mode], reported separately
    for the 56-dim full vector, the θ-block, and the φ-block.

    Requires F1 instrumentation: each record must carry `z_ref` and `z_true`
    as 56-dim lists. Records missing these fields are silently skipped
    (backward-compat with pre-F1 runs).

    Returns one row per (mode, snr_condition) cell. WEAK / NO_PRIOR rows
    are reported for context per §11.3 but only FAB gates H-I / H-II
    interpretation.
    """
    buckets: dict[tuple[str, str], dict[str, list]] = {}
    for r in records:
        if r.get("transition", "frozen") != "frozen":
            continue
        if r.get("z_ref") is None or r.get("z_true") is None:
            continue
        key = (r["mode"], r["snr_condition"])
        acc = buckets.setdefault(key, {"theta_hits": [], "theta_n": [], "phi_hits": [], "phi_n": []})
        z_ref = np.asarray(r["z_ref"], dtype=np.float64)
        z_true = np.asarray(r["z_true"], dtype=np.float64)
        sig = _per_phase_prior_std(r["mode"])
        resid = np.abs(z_true - z_ref)
        hit = (resid < 1.96 * sig).astype(np.int64)
        acc["theta_hits"].append(int(hit[:THETA_DIM].sum()))
        acc["theta_n"].append(THETA_DIM)
        acc["phi_hits"].append(int(hit[THETA_DIM:].sum()))
        acc["phi_n"].append(PHI_DIM)

    rows: list[dict] = []
    for (mode, snr), acc in sorted(buckets.items()):
        t_h = sum(acc["theta_hits"]); t_n = sum(acc["theta_n"])
        p_h = sum(acc["phi_hits"]); p_n = sum(acc["phi_n"])
        tot_h = t_h + p_h; tot_n = t_n + p_n
        rows.append({
            "mode": mode,
            "snr_condition": snr,
            "sigma_prior_theta": SIGMA_PRIOR_THETA[mode],
            "sigma_prior_phi": SIGMA_PRIOR_PHI[mode],
            "coverage_theta": (t_h / t_n) if t_n else float("nan"),
            "coverage_phi": (p_h / p_n) if p_n else float("nan"),
            "coverage_full": (tot_h / tot_n) if tot_n else float("nan"),
            "n_records": len(acc["theta_hits"]),
        })
    return rows


def posterior_coverage_table(records: list[dict]) -> list[dict]:
    """PREREG §10.6 II-c posterior coverage.

    For every record with F1 fields, fraction of phases with
    |z_true − posterior_mean| < 1.96·posterior_std, reported per
    (mode, transition, snr) cell for both θ-block and φ-block.
    """
    buckets: dict[tuple[str, str, str], dict[str, list]] = {}
    for r in records:
        if r.get("z_true") is None or r.get("posterior_mean") is None or r.get("posterior_std") is None:
            continue
        key = (r["mode"], r.get("transition", "frozen"), r["snr_condition"])
        acc = buckets.setdefault(key, {"theta_hits": [], "theta_n": [], "phi_hits": [], "phi_n": []})
        z_true = np.asarray(r["z_true"], dtype=np.float64)
        mu = np.asarray(r["posterior_mean"], dtype=np.float64)
        sig = np.asarray(r["posterior_std"], dtype=np.float64)
        hit = (np.abs(z_true - mu) < 1.96 * sig).astype(np.int64)
        acc["theta_hits"].append(int(hit[:THETA_DIM].sum()))
        acc["theta_n"].append(THETA_DIM)
        acc["phi_hits"].append(int(hit[THETA_DIM:].sum()))
        acc["phi_n"].append(PHI_DIM)

    rows: list[dict] = []
    for (mode, trans, snr), acc in sorted(buckets.items()):
        t_h = sum(acc["theta_hits"]); t_n = sum(acc["theta_n"])
        p_h = sum(acc["phi_hits"]); p_n = sum(acc["phi_n"])
        tot_h = t_h + p_h; tot_n = t_n + p_n
        rows.append({
            "mode": mode,
            "transition": trans,
            "snr_condition": snr,
            "coverage_theta": (t_h / t_n) if t_n else float("nan"),
            "coverage_phi": (p_h / p_n) if p_n else float("nan"),
            "coverage_full": (tot_h / tot_n) if tot_n else float("nan"),
            "n_records": len(acc["theta_hits"]),
        })
    return rows


def longitudinal_trajectory_table(
    records: list[dict],
    *,
    metric: str,
) -> list[dict]:
    """PREREG §10.6 II-b longitudinal report.

    Per (mode, transition, snr_condition) cell, compute the window-indexed
    trajectory of `metric`: the seed-averaged mean and standard error across
    seeds, for each w = 0..W-1. Also report the OLS slope vs w (a single
    number per cell) — this is the 'stability' statistic: PHYSICS_RELAY
    under FAB should have a flat or decreasing curve (slope ≲ 0 on
    rms_residual_theta); FROZEN should have a non-decreasing curve.
    """
    # Bucket: (mode, transition, snr_condition) -> {window -> [per-seed mean]}
    cells: dict[tuple[str, str, str], dict[int, list[float]]] = {}
    for r in records:
        val = r.get(metric)
        if val is None:
            continue
        key = (r["mode"], r.get("transition", "frozen"), r["snr_condition"])
        by_w = cells.setdefault(key, {})
        by_w.setdefault(int(r["window"]), []).append(float(val))

    rows: list[dict] = []
    for (mode, trans, snr), by_w in sorted(cells.items()):
        ws = sorted(by_w.keys())
        means = np.array([float(np.mean(by_w[w])) for w in ws], dtype=np.float64)
        ses = np.array(
            [float(np.std(by_w[w], ddof=1) / math.sqrt(len(by_w[w])))
             if len(by_w[w]) > 1 else 0.0
             for w in ws],
            dtype=np.float64,
        )
        # OLS slope of means vs w (single trend per cell).
        if len(ws) >= 2:
            xs = np.array(ws, dtype=np.float64)
            slope = float(np.polyfit(xs, means, 1)[0])
            # Per-seed slopes for a cheap SE estimate.
            per_seed_slopes: list[float] = []
            seeds_present = sorted({s for w in ws for s in range(len(by_w[w]))})
            # Re-bucket per seed for slope stats.
            by_seed: dict[int, dict[int, float]] = {}
            for r in records:
                val = r.get(metric)
                if val is None:
                    continue
                if (r["mode"], r.get("transition", "frozen"), r["snr_condition"]) != (mode, trans, snr):
                    continue
                by_seed.setdefault(int(r["seed"]), {})[int(r["window"])] = float(val)
            for seed, wmap in by_seed.items():
                w_sorted = sorted(wmap.keys())
                if len(w_sorted) < 2:
                    continue
                x_s = np.array(w_sorted, dtype=np.float64)
                y_s = np.array([wmap[w] for w in w_sorted], dtype=np.float64)
                per_seed_slopes.append(float(np.polyfit(x_s, y_s, 1)[0]))
            if per_seed_slopes:
                slope_se = float(np.std(per_seed_slopes, ddof=1) / math.sqrt(len(per_seed_slopes))) \
                    if len(per_seed_slopes) > 1 else 0.0
            else:
                slope_se = 0.0
        else:
            slope, slope_se = float("nan"), float("nan")

        rows.append({
            "mode": mode,
            "transition": trans,
            "snr_condition": snr,
            "metric": metric,
            "windows": ws,
            "mean_per_window": means.tolist(),
            "se_per_window": ses.tolist(),
            "ols_slope_per_window": slope,
            "ols_slope_se": slope_se,
        })
    return rows


def build_confirmatory_family(
    records: list[dict],
    *,
    metric: str,
    has_low_snr: bool,
    has_physics_relay: bool,
    has_posterior_relay: bool,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """PREREG §9 A1-d 6-member confirmatory family, parameterised by metric.

    metric = "entropy_theta"       → primary H1 family (A1-d gate metric).
    metric = "rms_residual_theta"  → parallel I-b family (§10.6): necessary
                                     for the identifiability claim. Same
                                     structure, same directions, independent
                                     Holm correction.
    """
    A1_fab = per_seed_mean(records, mode="fabrication_scale", transition="frozen", snr_condition="hi_snr", metric=metric)
    A1_weak = per_seed_mean(records, mode="weak_gaussian",    transition="frozen", snr_condition="hi_snr", metric=metric)
    A2_none = per_seed_mean(records, mode="no_prior",         transition="frozen", snr_condition="hi_snr", metric=metric)

    fam: list[tuple[str, np.ndarray, np.ndarray]] = [
        (f"A1_fab_vs_weak_frozen_hi_{metric}", A1_fab, A1_weak),
        (f"A2_fab_vs_none_frozen_hi_{metric}", A1_fab, A2_none),
    ]
    if has_low_snr:
        A3_fab_lo = per_seed_mean(records, mode="fabrication_scale", transition="frozen", snr_condition="low_snr", metric=metric)
        A3_weak_lo = per_seed_mean(records, mode="weak_gaussian",    transition="frozen", snr_condition="low_snr", metric=metric)
        fam.append((f"A3_fab_vs_weak_frozen_lo_{metric}", A3_fab_lo, A3_weak_lo))
    if has_physics_relay:
        B1_fab_physics = per_seed_mean(records, mode="fabrication_scale", transition="physics_relay", snr_condition="hi_snr", metric=metric)
        fam.append((f"B1_fab_physics_vs_frozen_hi_{metric}", B1_fab_physics, A1_fab))
        if has_posterior_relay:
            B2_fab_posterior = per_seed_mean(records, mode="fabrication_scale", transition="posterior_relay", snr_condition="hi_snr", metric=metric)
            fam.append((f"B2_fab_physics_vs_posterior_hi_{metric}", B1_fab_physics, B2_fab_posterior))
        # C1 two-sided interaction.
        C_weak_physics = per_seed_mean(records, mode="weak_gaussian", transition="physics_relay", snr_condition="hi_snr", metric=metric)
        fab_diff = B1_fab_physics - A1_fab
        weak_diff = C_weak_physics - A1_weak
        fam.append((f"C1_interaction_two_sided_hi_{metric}", fab_diff, weak_diff))
    return fam


def load_seed_records(out_dir: Path) -> list[dict]:
    records: list[dict] = []
    for p in sorted(out_dir.glob("seed_*.json")):
        with open(p, "r", encoding="utf-8") as f:
            records.extend(json.load(f))
    if not records:
        raise FileNotFoundError(f"No seed_*.json in {out_dir}")
    return records


def per_seed_mean(
    records: list[dict],
    *,
    mode: str,
    transition: str,
    snr_condition: str,
    metric: str,
) -> np.ndarray:
    """Per-seed mean of `metric` over all windows within a
    (mode, transition, snr_condition) cell. Drops windows where the metric
    is NaN/None (shouldn't happen post-fit but belt-and-braces)."""
    by_seed: dict[int, list[float]] = {}
    for r in records:
        if (
            r["mode"] != mode
            or r.get("transition") != transition
            or r["snr_condition"] != snr_condition
        ):
            continue
        val = r.get(metric)
        if val is None:
            continue
        by_seed.setdefault(r["seed"], []).append(float(val))
    seeds = sorted(by_seed.keys())
    return np.array([np.mean(by_seed[s]) for s in seeds], dtype=np.float64)


def converged_fraction_table(records: list[dict]) -> list[dict]:
    """PREREG §9 A1-e convergence gate: for every (mode, transition, snr) cell,
    the fraction of window-level fits flagged `converged=True` must be ≥ 0.9.
    Any cell below the gate invalidates its row in the confirmatory analysis
    and triggers an audit (§6 per-cell stopping rule). The criterion itself
    changed at A1-e from MAX-pairwise-rel-change to OLS-slope-rel, but the
    0.9 threshold and per-cell gate structure are unchanged.

    Returns one row per cell with counts, fraction, and a boolean gate flag.
    """
    buckets: dict[tuple[str, str, str], list[bool]] = {}
    for r in records:
        key = (r["mode"], r.get("transition", "frozen"), r["snr_condition"])
        buckets.setdefault(key, []).append(bool(r.get("converged", False)))
    rows: list[dict] = []
    for (mode, trans, snr), flags in sorted(buckets.items()):
        n = len(flags)
        n_conv = int(sum(flags))
        frac = n_conv / n if n else 0.0
        rows.append({
            "mode": mode,
            "transition": trans,
            "snr_condition": snr,
            "n_windows": n,
            "n_converged": n_conv,
            "converged_fraction": frac,
            "gate_pass": frac >= 0.9,
        })
    return rows


def _align(
    x: np.ndarray,
    y: np.ndarray,
    names: tuple[str, str],
) -> tuple[np.ndarray, np.ndarray]:
    """Sanity: paired arrays must be 1-D, same length, non-empty."""
    if x.shape != y.shape or x.ndim != 1 or x.size == 0:
        raise ValueError(
            f"paired arrays {names} shape mismatch or empty: {x.shape} vs {y.shape}"
        )
    return x, y


def _print_row(name: str, res, p_raw: float, p_adj: float, reject: bool) -> None:
    print(
        f"{name:>32}  {res.test_used:>4}  {res.n_pairs:>4d}  "
        f"{res.statistic:>+8.3f}  {p_raw:>8.4f}  {p_adj:>8.4f}  "
        f"{str(reject):>6}  {res.effect_size:>+8.3f}  "
        f"[{res.ci_low:+.3f}, {res.ci_high:+.3f}]"
    )


def _run_tests(
    named_pairs: Iterable[tuple[str, np.ndarray, np.ndarray]],
    *,
    alpha: float,
    n_replicates: int,
    rng: np.random.Generator,
) -> list[tuple[str, "object"]]:
    """Run paired_comparison on each (name, x, y); return list of results."""
    out = []
    for name, x, y in named_pairs:
        _align(x, y, (name + "_x", name + "_y"))
        res = paired_comparison(x, y, alpha=alpha, n_replicates=n_replicates, rng=rng)
        out.append((name, res))
    return out


def mean_proximity_paired_table(records: list[dict]) -> list[dict]:
    """Anti-artifact supplement (Nature-reviewer pre-empt, FROZEN-only).

    Tests whether FAB's posterior MEAN is closer to z_true than WEAK's / NO_PRIOR's,
    paired per seed. If FAB's mean is systematically closer to truth — not only
    its posterior narrower — the entropy-gap advantage at low SNR (A1-d (4)
    decomposition showed 98% mechanical) cannot be dismissed as prior-width
    artefact: a narrow prior alone cannot move the mean toward truth.

    Per-seed unit of analysis (to respect independence): for each
    (mode, snr, seed), compute the mean of |μ - z_true| over windows × θ-block
    phases. Paired Wilcoxon signed-rank across seeds on (FAB - WEAK) and
    (FAB - NO_PRIOR). Negative differences = FAB closer to truth.
    """
    prox_raw: dict[tuple[str, str, int], list[float]] = {}
    for r in records:
        if r.get("z_true") is None or r.get("posterior_mean") is None:
            continue
        if r.get("transition", "frozen") != "frozen":
            continue
        mode = r["mode"]
        snr = r["snr_condition"]
        seed = int(r["seed"])
        z_true = np.asarray(r["z_true"], dtype=np.float64)[:THETA_DIM]
        mu = np.asarray(r["posterior_mean"], dtype=np.float64)[:THETA_DIM]
        delta = float(np.abs(mu - z_true).mean())
        prox_raw.setdefault((mode, snr, seed), []).append(delta)

    if not prox_raw:
        return []

    per_seed = {k: float(np.mean(v)) for k, v in prox_raw.items()}

    def _paired(pairs: list[tuple[float, float]]) -> dict | None:
        if not pairs:
            return None
        x = np.asarray([p[0] for p in pairs])
        y = np.asarray([p[1] for p in pairs])
        diff = x - y
        n = len(pairs)
        median_diff = float(np.median(diff))
        mean_diff = float(np.mean(diff))
        fab_wins = float(np.mean(diff < 0))
        p_val = float("nan")
        if n >= 6:
            try:
                from scipy.stats import wilcoxon
                if np.all(diff == 0):
                    p_val = 1.0
                else:
                    res = wilcoxon(x, y, alternative="less", zero_method="wilcox")
                    p_val = float(res.pvalue)
            except Exception:
                p_val = float("nan")
        return {
            "n_seeds": n,
            "mean_paired_diff": mean_diff,
            "median_paired_diff": median_diff,
            "fab_closer_fraction": fab_wins,
            "wilcoxon_one_sided_p_H1_fab_less": p_val,
        }

    snrs = sorted({s for (_, s, _) in per_seed.keys()})
    rows: list[dict] = []
    for snr in snrs:
        seeds = sorted({seed for (m, s, seed) in per_seed.keys() if s == snr})
        def _g(mode: str, s: int) -> float | None:
            return per_seed.get((mode, snr, s))
        pairs_fw = [(_g("fabrication_scale", s), _g("weak_gaussian", s)) for s in seeds]
        pairs_fn = [(_g("fabrication_scale", s), _g("no_prior", s))      for s in seeds]
        pairs_fw = [p for p in pairs_fw if p[0] is not None and p[1] is not None]
        pairs_fn = [p for p in pairs_fn if p[0] is not None and p[1] is not None]
        rows.append({
            "snr_condition": snr,
            "transition": "frozen",
            "unit": "mean_abs_posterior_mean_minus_z_true_over_windows_and_theta_phases",
            "fab_vs_weak": _paired(pairs_fw),
            "fab_vs_no_prior": _paired(pairs_fn),
        })
    return rows


def posterior_coverage_per_window_table(records: list[dict]) -> list[dict]:
    """II-c mechanism diagnostic: break posterior coverage down by window.

    For each (mode, transition, snr) cell, compute θ-block coverage per window
    index w = 0..W-1. A monotonic decrease with w = direct evidence that
    transition σ-inflation is needed (e.g. posterior_relay accumulates
    over-confidence whereas physics_relay adds (1-ρ²)σ_drift² back). This is
    the figure-worthy mechanism evidence for claim B2.
    """
    cells: dict[tuple[str, str, str], dict[int, dict]] = {}
    for r in records:
        if r.get("z_true") is None or r.get("posterior_mean") is None or r.get("posterior_std") is None:
            continue
        key = (r["mode"], r.get("transition", "frozen"), r["snr_condition"])
        w = int(r["window"])
        by_w = cells.setdefault(key, {})
        acc = by_w.setdefault(w, {"hits": 0, "n": 0})
        z_true = np.asarray(r["z_true"], dtype=np.float64)[:THETA_DIM]
        mu = np.asarray(r["posterior_mean"], dtype=np.float64)[:THETA_DIM]
        sig = np.asarray(r["posterior_std"], dtype=np.float64)[:THETA_DIM]
        hit = (np.abs(z_true - mu) < 1.96 * sig).astype(np.int64)
        acc["hits"] += int(hit.sum())
        acc["n"] += THETA_DIM

    rows: list[dict] = []
    for (mode, trans, snr), by_w in sorted(cells.items()):
        ws = sorted(by_w.keys())
        cov = [by_w[w]["hits"] / by_w[w]["n"] if by_w[w]["n"] else float("nan") for w in ws]
        slope, slope_se = float("nan"), float("nan")
        if len(ws) >= 3:
            wa = np.asarray(ws, dtype=np.float64)
            ya = np.asarray(cov, dtype=np.float64)
            mw, my = wa.mean(), ya.mean()
            den = float(((wa - mw) ** 2).sum())
            if den > 0:
                slope = float(((wa - mw) * (ya - my)).sum() / den)
                y_hat = my + slope * (wa - mw)
                ss_res = float(((ya - y_hat) ** 2).sum())
                df = max(1, len(ws) - 2)
                slope_se = float(np.sqrt((ss_res / df) / den))
        rows.append({
            "mode": mode,
            "transition": trans,
            "snr_condition": snr,
            "n_windows": len(ws),
            "coverage_theta_per_window": cov,
            "cov_w0": cov[0] if cov else float("nan"),
            "cov_wlast": cov[-1] if cov else float("nan"),
            "ols_slope_per_window": slope,
            "ols_slope_se": slope_se,
        })
    return rows


def wilcoxon_holm_sensitivity(
    named_pairs: list[tuple[str, np.ndarray, np.ndarray]],
    *,
    alpha: float,
) -> list[dict]:
    """Rank-based sensitivity alongside the t-test Holm-6 family.

    At n=2 the wilcoxon two-sided p-floor is 0.5 — structurally useless, so
    NaN is returned and the family is flagged as inconclusive. At n=10 the
    floor is 2/2^10 ≈ 2e-3 < α/6 ≈ 0.0083 — comfortably useful as a
    distribution-robustness check on the t-test Holm-6.
    """
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return []
    names = [n for n, _, _ in named_pairs]
    p_raws: list[float] = []
    for name, x, y in named_pairs:
        n = len(x)
        if n < 6:
            p_raws.append(float("nan"))
            continue
        diff = np.asarray(x) - np.asarray(y)
        if np.all(diff == 0):
            p_raws.append(1.0)
            continue
        try:
            res = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
            p_raws.append(float(res.pvalue))
        except Exception:
            p_raws.append(float("nan"))

    valid_idx = [i for i, p in enumerate(p_raws) if not (p != p)]  # not NaN
    valid_p = [p_raws[i] for i in valid_idx]
    valid_holm = holm_bonferroni(valid_p, alpha=alpha) if valid_p else []

    out: list[dict] = []
    for i, name in enumerate(names):
        if i in valid_idx:
            j = valid_idx.index(i)
            p_raw, p_adj, reject = valid_holm[j]
            out.append({"name": name, "p_raw": float(p_raw), "p_holm": float(p_adj), "reject_holm": bool(reject), "n_pairs": int(len(named_pairs[i][1]))})
        else:
            out.append({"name": name, "p_raw": float("nan"), "p_holm": float("nan"), "reject_holm": False, "n_pairs": int(len(named_pairs[i][1]))})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument(
        "--metric",
        type=str,
        default="entropy_theta",
        help="Primary metric (PREREG §1 is entropy_theta; others for sensitivity).",
    )
    args = parser.parse_args()

    records = load_seed_records(args.output_dir)

    # Detect which snr conditions and transitions are present. The hi_snr
    # cell MUST exist for Claim A/B; low_snr is optional (smoke configs may
    # skip it). Graceful degradation: if low_snr absent, A3 is dropped.
    snrs_present = sorted({r["snr_condition"] for r in records})
    trans_present = sorted({r.get("transition", "frozen") for r in records})
    has_low_snr = "low_snr" in snrs_present
    has_posterior_relay = "posterior_relay" in trans_present
    has_physics_relay = "physics_relay" in trans_present

    m = args.metric

    # ---- Claim A cells (all FROZEN, hi_snr baseline) ----
    A1_fab_hi = per_seed_mean(records, mode="fabrication_scale", transition="frozen", snr_condition="hi_snr", metric=m)
    A1_weak_hi = per_seed_mean(records, mode="weak_gaussian",    transition="frozen", snr_condition="hi_snr", metric=m)
    A2_fab_hi = A1_fab_hi
    A2_none_hi = per_seed_mean(records, mode="no_prior",         transition="frozen", snr_condition="hi_snr", metric=m)

    # ---- Claim B cells (all FAB, hi_snr) ----
    if has_physics_relay:
        B1_fab_physics = per_seed_mean(records, mode="fabrication_scale", transition="physics_relay", snr_condition="hi_snr", metric=m)
        B1_fab_frozen = A1_fab_hi  # same cell
    if has_physics_relay and has_posterior_relay:
        B2_fab_physics = B1_fab_physics if has_physics_relay else None
        B2_fab_posterior = per_seed_mean(records, mode="fabrication_scale", transition="posterior_relay", snr_condition="hi_snr", metric=m)

    # ---- Claim C (interaction 2×2: mode × transition, hi_snr) ----
    if has_physics_relay:
        C_weak_physics = per_seed_mean(records, mode="weak_gaussian", transition="physics_relay", snr_condition="hi_snr", metric=m)
        C_weak_frozen = A1_weak_hi
        # Per-seed difference-of-differences:
        #   d_seed = (FAB_physics - WEAK_physics) - (FAB_frozen - WEAK_frozen)
        # A negative d_seed says the static-prior advantage is LARGER under
        # physics_relay than under frozen (synergistic composition).
        # We package it as paired_comparison(x=fab_physics - fab_frozen,
        #                                     y=weak_physics - weak_frozen):
        # the mean of (x - y) is exactly the interaction term above.
        fab_diff = B1_fab_physics - B1_fab_frozen
        weak_diff = C_weak_physics - C_weak_frozen

    # ---- Optional low_snr (Claim A3) ----
    if has_low_snr:
        A3_fab_lo = per_seed_mean(records, mode="fabrication_scale", transition="frozen", snr_condition="low_snr", metric=m)
        A3_weak_lo = per_seed_mean(records, mode="weak_gaussian",    transition="frozen", snr_condition="low_snr", metric=m)

    # ---- Assemble the confirmatory family (PREREG §9 A1-d: 6 tests) ----
    # Order: A1, A2, A3 (optional), B1, B2 (added at A1-d), C1 (two-sided).
    # The two-sided-ness of C1 is in the interpretation, not the test;
    # `paired_comparison` already uses a two-sided p-value throughout. A1-d
    # (3) reformulated C1 to accept either sign of interaction, with qualitative
    # interpretation printed alongside the Holm decision (see main output).
    rng = np.random.default_rng(0xC1E)
    confirmatory: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("A1_fab_vs_weak_frozen_hi",  A1_fab_hi, A1_weak_hi),
        ("A2_fab_vs_none_frozen_hi",  A2_fab_hi, A2_none_hi),
    ]
    if has_low_snr:
        confirmatory.append(("A3_fab_vs_weak_frozen_lo", A3_fab_lo, A3_weak_lo))
    if has_physics_relay:
        confirmatory.append(("B1_fab_physics_vs_frozen_hi", B1_fab_physics, B1_fab_frozen))
    if has_physics_relay and has_posterior_relay:
        confirmatory.append(("B2_fab_physics_vs_posterior_hi", B2_fab_physics, B2_fab_posterior))
    if has_physics_relay:
        confirmatory.append(("C1_interaction_two_sided_hi", fab_diff, weak_diff))

    # No attribution-only tests under A1-d; B2 was promoted to confirmatory.
    # Kept as an explicit empty list so the output-section code paths still
    # run (the section is skipped when empty).
    attribution: list[tuple[str, np.ndarray, np.ndarray]] = []

    conf_results = _run_tests(confirmatory, alpha=args.alpha, n_replicates=args.n_bootstrap, rng=rng)
    attr_results = _run_tests(attribution,  alpha=args.alpha, n_replicates=args.n_bootstrap, rng=rng)

    # Holm correction across the confirmatory family.
    p_values = [r.p_value for _, r in conf_results]
    holm = holm_bonferroni(p_values, alpha=args.alpha)

    # PREREG §9 A1-e per-cell convergence gate (threshold ≥0.9, superseding
    # the A1-b formulation). Printed BEFORE the tests so the reader sees
    # failures before interpreting the rejections. A gate failure triggers a
    # non-zero exit after the summary is persisted — see end of main().
    conv_rows = converged_fraction_table(records)
    failed = [r for r in conv_rows if not r["gate_pass"]]

    print("=" * 106)
    print(f"metric: {m}     alpha={args.alpha}     n_bootstrap={args.n_bootstrap}")
    print(f"snr_conditions_present: {snrs_present}")
    print(f"transitions_present:    {trans_present}")
    print("-" * 106)
    print("convergence gate (PREREG §9 A1-e: require frac ≥ 0.90 per cell):")
    for row in conv_rows:
        flag = "OK " if row["gate_pass"] else "FAIL"
        print(
            f"  {flag}  {row['mode']:>18}  {row['transition']:>16}  {row['snr_condition']:>8}  "
            f"{row['n_converged']:>3}/{row['n_windows']:>3}  frac={row['converged_fraction']:.3f}"
        )
    if failed:
        print(
            f"  ! {len(failed)} cell(s) failed the gate; their rows in the confirmatory "
            "table must be treated as invalid pending audit."
        )
    print("-" * 106)
    print(f"confirmatory family (Holm-Bonferroni, N={len(conf_results)}, A1-d 6-item):")
    print(f"{'hypothesis':>32}  test  {'n':>4}  {'stat':>8}  {'p_raw':>8}  {'p_holm':>8}  reject  {'effect':>8}  CI")
    print("-" * 106)
    c1_result = None
    c1_reject = False
    for (name, res), (p_raw, p_adj, reject) in zip(conf_results, holm):
        _print_row(name, res, p_raw, p_adj, reject)
        if name.startswith("C1_"):
            c1_result = res
            c1_reject = reject
    # A1-d (3): qualitative C1 interpretation (two-sided test; both signs
    # are scientifically publishable with distinct meaning).
    if c1_result is not None:
        md = c1_result.mean_diff
        if not c1_reject:
            c1_verdict = "C1: no rejection — no evidence of interaction beyond additive."
        elif md < 0:
            c1_verdict = (
                "C1: negative & rejected — static × dynamic physics compose multiplicatively "
                "(FAB's static advantage is LARGER under PHYSICS_RELAY than FROZEN)."
            )
        else:
            c1_verdict = (
                "C1: positive & rejected — σ-homogenization under PHYSICS_RELAY erodes "
                "static-prior advantage over the deployment horizon (static priors dominate "
                "only in short-horizon / low-drift regimes)."
            )
        print(f"  {c1_verdict}")
    if attr_results:
        print("-" * 106)
        print("attribution-only (not in Holm family, p_adj = p_raw):")
        for name, res in attr_results:
            _print_row(name, res, res.p_value, res.p_value, res.p_value < args.alpha)
    print("-" * 106)

    # ---- PREREG §10.6 headline-claim supplementary panels ----
    # (I-b) Parallel Holm-6 on rms_residual_theta — necessary for the
    # identifiability claim. Same 6-member family, independent Holm correction;
    # rejection of entropy_theta alone only proves "posterior narrow",
    # rejection of rms_residual_theta closes "and centred near truth".
    parallel_results: list | None = None
    parallel_holm_list: list | None = None
    parallel_verdict_json: dict | None = None
    have_rms_theta = any(r.get("rms_residual_theta") is not None for r in records)
    if have_rms_theta:
        rng2 = np.random.default_rng(0xC1E + 1)
        parallel_fam = build_confirmatory_family(
            records,
            metric="rms_residual_theta",
            has_low_snr=has_low_snr,
            has_physics_relay=has_physics_relay,
            has_posterior_relay=has_posterior_relay,
        )
        parallel_results = _run_tests(parallel_fam, alpha=args.alpha, n_replicates=args.n_bootstrap, rng=rng2)
        parallel_p = [r.p_value for _, r in parallel_results]
        parallel_holm_list = holm_bonferroni(parallel_p, alpha=args.alpha)

        print(f"parallel Holm-6 on rms_residual_theta (PREREG §10.6 I-b identifiability):")
        print(f"{'hypothesis':>40}  test  {'n':>4}  {'stat':>8}  {'p_raw':>8}  {'p_holm':>8}  reject  {'effect':>8}  CI")
        print("-" * 106)
        for (pname, pres), (p_raw, p_adj, reject) in zip(parallel_results, parallel_holm_list):
            _print_row(pname, pres, p_raw, p_adj, reject)

        # H-I verdict: count rejects in FAB-better direction (two-sided for C1).
        def _fab_better(name: str, res) -> bool:
            if name.startswith("C1_"):
                return True  # two-sided; any rejection is scientifically meaningful per A1-d(3)
            return res.mean_diff < 0

        fam_n = len(conf_results)
        prim_ok = sum(
            1 for (nm, res), (_, _, rej) in zip(conf_results, holm)
            if rej and _fab_better(nm, res)
        )
        par_ok = sum(
            1 for (nm, res), (_, _, rej) in zip(parallel_results, parallel_holm_list)
            if rej and _fab_better(nm, res)
        )
        thresh = max(5, fam_n - 1)  # A1-d gate: ≥5/6, or ≥(n-1)/n if n≠6
        h_i_pass = (prim_ok >= thresh) and (par_ok >= thresh)
        parallel_verdict_json = {
            "primary_metric": "entropy_theta",
            "parallel_metric": "rms_residual_theta",
            "primary_reject_n": int(prim_ok),
            "parallel_reject_n": int(par_ok),
            "family_size": int(fam_n),
            "gate_threshold": int(thresh),
            "H_I_identifiability_pass": bool(h_i_pass),
        }
        print(
            f"  H-I identifiability (§10.6): "
            f"entropy-Holm {prim_ok}/{fam_n}, rms-Holm {par_ok}/{fam_n}, "
            f"threshold={thresh} → {'PASS' if h_i_pass else 'FAIL'}"
        )
        print("-" * 106)

    # (II-b) Longitudinal trajectory: per-cell OLS slope of metric vs window.
    # PHYSICS_RELAY under FAB should have flat/decreasing rms trajectory;
    # FROZEN non-decreasing. slope/SE is a z-like stability statistic.
    long_rows: list[dict] = []
    long_metrics = ["entropy_theta"] + (["rms_residual_theta"] if have_rms_theta else [])
    for lm in long_metrics:
        rows_lm = longitudinal_trajectory_table(records, metric=lm)
        long_rows.extend(rows_lm)
        print(f"longitudinal trajectory — {lm} (PREREG §10.6 II-b stability):")
        print(
            f"  {'mode':>18}  {'transition':>16}  {'snr':>8}  "
            f"{'slope/w':>10}  {'slope_SE':>10}  {'slope/SE':>9}"
        )
        for rr in rows_lm:
            sl, se = rr["ols_slope_per_window"], rr["ols_slope_se"]
            zsc = sl / se if se and se > 0 else float("nan")
            print(
                f"  {rr['mode']:>18}  {rr['transition']:>16}  {rr['snr_condition']:>8}  "
                f"{sl:>+10.4f}  {se:>+10.4f}  {zsc:>+9.2f}"
            )
        print("-" * 106)

    # PREREG §9 A1-d (4) mandatory entropy-gap decomposition table.
    decomp_rows = entropy_decomposition_table(records)
    print("entropy-gap decomposition (A1-d (4), isotropic-posterior approx):")
    print(
        f"  {'mode':>18}  {'transition':>16}  {'snr':>8}  "
        f"{'σ_prior':>8}  {'σ_floor':>8}  {'σ_post':>8}  "
        f"{'total':>8}  {'mech':>8}  {'data':>8}  {'%mech':>6}"
    )
    for row in decomp_rows:
        print(
            f"  {row['mode']:>18}  {row['transition']:>16}  {row['snr_condition']:>8}  "
            f"{row['sigma_prior_theta']:>8.4f}  {row['sigma_floor']:>8.4f}  "
            f"{row['sigma_post_equiv']:>8.4f}  "
            f"{row['total_gap_nats']:>+8.2f}  {row['mechanical_nats']:>+8.2f}  "
            f"{row['data_driven_nats']:>+8.2f}  {row['pct_mechanical']:>5.0f}%"
        )
    print("-" * 106)

    # PREREG §11.3 I-c FROZEN-only prior coverage; requires F1 instrumentation.
    prior_cov_rows = prior_coverage_frozen_table(records)
    if prior_cov_rows:
        print("prior coverage — FROZEN only (PREREG §11.3 I-c):")
        print(
            f"  {'mode':>18}  {'snr':>8}  {'σθ_prior':>8}  {'σφ_prior':>8}  "
            f"{'cov_θ':>7}  {'cov_φ':>7}  {'cov_full':>9}  {'n_rec':>6}"
        )
        for r in prior_cov_rows:
            print(
                f"  {r['mode']:>18}  {r['snr_condition']:>8}  "
                f"{r['sigma_prior_theta']:>8.4f}  {r['sigma_prior_phi']:>8.4f}  "
                f"{r['coverage_theta']:>7.3f}  {r['coverage_phi']:>7.3f}  "
                f"{r['coverage_full']:>9.3f}  {r['n_records']:>6d}"
            )
        # I-c gate on FAB θ-block coverage
        fab_theta_cov = [
            r["coverage_theta"] for r in prior_cov_rows if r["mode"] == "fabrication_scale"
        ]
        i_c_pass = all(0.90 <= c <= 0.98 for c in fab_theta_cov) if fab_theta_cov else False
        print(
            f"  I-c (§11.3): FAB θ-block coverage across {len(fab_theta_cov)} cell(s) "
            f"{'∈ [0.90, 0.98] → PASS' if i_c_pass else '∉ [0.90, 0.98] → FAIL (I-a/I-b conclusions downgraded)'}"
        )
        print("-" * 106)
    else:
        i_c_pass = None
        print("prior coverage — SKIPPED (records lack F1 instrumentation z_ref/z_true).")
        print("-" * 106)

    # PREREG §10.6 II-c posterior coverage; requires F1 instrumentation.
    post_cov_rows = posterior_coverage_table(records)
    if post_cov_rows:
        print("posterior coverage (PREREG §10.6 II-c):")
        print(
            f"  {'mode':>18}  {'transition':>16}  {'snr':>8}  "
            f"{'cov_θ':>7}  {'cov_φ':>7}  {'cov_full':>9}  {'n_rec':>6}"
        )
        for r in post_cov_rows:
            print(
                f"  {r['mode']:>18}  {r['transition']:>16}  {r['snr_condition']:>8}  "
                f"{r['coverage_theta']:>7.3f}  {r['coverage_phi']:>7.3f}  "
                f"{r['coverage_full']:>9.3f}  {r['n_records']:>6d}"
            )
        # II-c gate on FAB θ coverage across all transitions
        fab_post = [
            r["coverage_theta"] for r in post_cov_rows if r["mode"] == "fabrication_scale"
        ]
        ii_c_pass = all(0.85 <= c <= 0.95 for c in fab_post) if fab_post else False
        print(
            f"  II-c (§10.6): FAB θ posterior coverage across {len(fab_post)} cell(s) "
            f"{'∈ [0.85, 0.95] → PASS' if ii_c_pass else '∉ [0.85, 0.95] → FAIL (downgrade from calibrated to concentrated)'}"
        )
    else:
        ii_c_pass = None
        print("posterior coverage — SKIPPED (records lack F1 instrumentation).")
    print("=" * 106)

    # ---- Supplementary S1: anti-artifact (FROZEN-only posterior-mean proximity) ----
    # Pre-empts the Nature-reviewer challenge that FAB's entropy win is purely
    # prior-width mechanical: a narrow prior alone cannot move μ toward truth.
    # Paired per seed, one-sided Wilcoxon (H1: FAB mean closer). NaN if n<6.
    prox_rows = mean_proximity_paired_table(records)
    if prox_rows:
        print("anti-artifact — paired |μ_post - z_true| (FROZEN only; H1: FAB closer):")
        print(
            f"  {'snr':>8}  {'contrast':>20}  {'n':>3}  "
            f"{'mean_diff':>10}  {'median_diff':>11}  {'fab_win_frac':>12}  {'wilcoxon_p':>10}"
        )
        for row in prox_rows:
            for key in ("fab_vs_weak", "fab_vs_no_prior"):
                sub = row.get(key)
                if sub is None:
                    continue
                pv = sub["wilcoxon_one_sided_p_H1_fab_less"]
                pv_str = f"{pv:>10.4f}" if pv == pv else f"{'NaN':>10}"
                print(
                    f"  {row['snr_condition']:>8}  {key:>20}  {sub['n_seeds']:>3}  "
                    f"{sub['mean_paired_diff']:>+10.4f}  {sub['median_paired_diff']:>+11.4f}  "
                    f"{sub['fab_closer_fraction']:>12.2f}  {pv_str}"
                )
        print("-" * 106)
    else:
        print("anti-artifact — SKIPPED (no F1 instrumentation in records).")
        print("-" * 106)

    # ---- Supplementary S2: II-c per-window posterior coverage (mechanism) ----
    # Target: posterior_relay × hi_snr × FAB cov=0.683 in aggregate II-c.
    # A monotonic-decreasing slope with w is direct evidence that transition
    # σ-inflation is needed — posterior_relay carries μ but NOT (1-ρ²)σ_drift².
    post_cov_pw_rows = posterior_coverage_per_window_table(records)
    if post_cov_pw_rows:
        print("posterior coverage — per-window OLS (PREREG §10.6 II-c mechanism):")
        print(
            f"  {'mode':>18}  {'transition':>16}  {'snr':>8}  "
            f"{'cov_w0':>7}  {'cov_wL':>7}  {'slope/w':>10}  {'slope_SE':>10}  {'W':>3}"
        )
        for r in post_cov_pw_rows:
            sl = r["ols_slope_per_window"]
            se = r["ols_slope_se"]
            sl_str = f"{sl:>+10.4f}" if sl == sl else f"{'NaN':>10}"
            se_str = f"{se:>+10.4f}" if se == se else f"{'NaN':>10}"
            print(
                f"  {r['mode']:>18}  {r['transition']:>16}  {r['snr_condition']:>8}  "
                f"{r['cov_w0']:>7.3f}  {r['cov_wlast']:>7.3f}  {sl_str}  {se_str}  {r['n_windows']:>3}"
            )
        print("-" * 106)
    else:
        print("posterior coverage per-window — SKIPPED (no F1 instrumentation).")
        print("-" * 106)

    # ---- Supplementary S3: rank-based sensitivity on confirmatory Holm-6 ----
    # Two-sided Wilcoxon signed-rank parallel to the t-test Holm family.
    # n=2 structurally useless (p-floor 0.5); n=10 useful (p-floor ≈ 2e-3).
    # NaN rows are reported explicitly so the reader sees when the test is
    # under-powered rather than failing silently.
    wilcoxon_sens_rows = wilcoxon_holm_sensitivity(confirmatory, alpha=args.alpha)
    if wilcoxon_sens_rows:
        print("sensitivity — Wilcoxon signed-rank Holm-6 (distribution-robustness check):")
        print(f"  {'hypothesis':>32}  {'n':>3}  {'p_raw':>10}  {'p_holm':>10}  reject")
        for r in wilcoxon_sens_rows:
            pr = r["p_raw"]; ph = r["p_holm"]
            pr_str = f"{pr:>10.4f}" if pr == pr else f"{'NaN':>10}"
            ph_str = f"{ph:>10.4f}" if ph == ph else f"{'NaN':>10}"
            rej = "YES" if r["reject_holm"] else "no"
            print(f"  {r['name']:>32}  {r['n_pairs']:>3}  {pr_str}  {ph_str}  {rej:>6}")
        print("=" * 106)
    else:
        print("sensitivity — Wilcoxon Holm-6 SKIPPED (scipy unavailable).")
        print("=" * 106)

    # PREREG §11.2 pre-registered gate interpretation per ablation prediction.
    def _mode_fail_counts(rows):
        counts = {"fabrication_scale": 0, "weak_gaussian": 0, "no_prior": 0}
        for r in rows:
            if not r["gate_pass"]:
                counts[r["mode"]] = counts.get(r["mode"], 0) + 1
        return counts
    fail_counts = _mode_fail_counts(conv_rows)
    if fail_counts["fabrication_scale"] > 1:
        gate_decision = "null_fab_gate_failed"
    elif fail_counts["no_prior"] >= 3:
        gate_decision = "supports_h_i_no_prior_fails_as_predicted"
    else:
        gate_decision = "no_prior_prediction_falsified_report_both"
    print(
        f"gate decision (PREREG §11.2): fab_fail={fail_counts['fabrication_scale']} "
        f"weak_fail={fail_counts['weak_gaussian']} no_prior_fail={fail_counts['no_prior']} "
        f"→ {gate_decision}"
    )
    print("=" * 106)

    # Persist
    if c1_result is not None:
        c1_verdict_json = {
            "rejected": bool(c1_reject),
            "mean_diff": float(c1_result.mean_diff),
            "direction": (
                "no_rejection" if not c1_reject
                else ("negative_multiplicative" if c1_result.mean_diff < 0
                      else "positive_sigma_homogenization")
            ),
        }
    else:
        c1_verdict_json = None
    summary = {
        "metric": m,
        "alpha": args.alpha,
        "n_bootstrap": args.n_bootstrap,
        "snr_conditions_present": snrs_present,
        "transitions_present": trans_present,
        "convergence_gate": conv_rows,
        "convergence_gate_all_pass": all(r["gate_pass"] for r in conv_rows),
        "confirmatory": [
            {"name": name, **asdict(res), "p_holm": p_adj, "reject_holm": reject}
            for (name, res), (_, p_adj, reject) in zip(conf_results, holm)
        ],
        "attribution": [
            {"name": name, **asdict(res)} for name, res in attr_results
        ],
        "c1_interpretation": c1_verdict_json,
        "entropy_gap_decomposition": decomp_rows,
        "parallel_holm_rms_residual_theta": (
            [
                {"name": pname, **asdict(pres), "p_holm": p_adj, "reject_holm": rej}
                for (pname, pres), (_, p_adj, rej) in zip(parallel_results, parallel_holm_list)
            ]
            if (parallel_results is not None and parallel_holm_list is not None)
            else None
        ),
        "H_I_identifiability_verdict": parallel_verdict_json,
        "longitudinal_trajectory": long_rows,
        "prior_coverage_frozen": prior_cov_rows,
        "prior_coverage_I_c_pass": i_c_pass,
        "posterior_coverage": post_cov_rows,
        "posterior_coverage_II_c_pass": ii_c_pass,
        "gate_decision_amendment_11_2": {
            "fab_fail": fail_counts["fabrication_scale"],
            "weak_fail": fail_counts["weak_gaussian"],
            "no_prior_fail": fail_counts["no_prior"],
            "decision": gate_decision,
        },
        "mean_proximity_anti_artifact": prox_rows,
        "posterior_coverage_per_window": post_cov_pw_rows,
        "wilcoxon_holm_sensitivity": wilcoxon_sens_rows,
    }
    out_path = args.output_dir / "analysis_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {out_path}")

    # PREREG §11.2 amended gate enforcement: null only if FAB gate fails
    # > 1 cell. NO_PRIOR failure is registered as supporting H-I (see §11.2).
    # Pipeline exit code:
    #   0  → decision in {supports_h_i_no_prior_fails_as_predicted,
    #                     no_prior_prediction_falsified_report_both}
    #   1  → decision == "null_fab_gate_failed"
    if gate_decision == "null_fab_gate_failed":
        print(
            f"GATE FAIL (§11.2): FAB failed {fail_counts['fabrication_scale']} cell(s). "
            "Report null per §8 and audit; do not re-spec or extend seeds.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()

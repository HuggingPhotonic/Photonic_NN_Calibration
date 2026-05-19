#!/usr/bin/env python3
"""Regenerate cross-architecture recovery tables from raw experimental data.

Produces:
  z_paper_writing/tables/cross_arch_recovery.tex   (main paper)

The two tables share row data; the "full" table in _supp_body.tex
inlines the same rows. We emit only the standalone main table file and
print a parallel block of TeX rows suitable for paste-replacement of the
inlined supp-body table.

Per-cell recipe (Nature-rigour, matches PREREGISTRATION §4 conventions):

  1.  For each arm  a in {fab, weak, npr}, load every seed_*.json.
  2.  Per seed, extract terminal-window (w=49) recovery ratio
            r = (cal - drifted) / (ref - drifted)
      using the schema-specific keys for cal/drift/ref.
  3.  Build the 3-way intersection of seed indices common to all arms;
      summary mean ± 1 s.d. is computed on this paired-aligned set.
  4.  The "FAB-WEAK Bonf" column in the table compares FAB against the
      "WEAK weakly-informative" arm — which corresponds to the code
      identifier ``no_prior`` / ``npr`` (table convention: MM = code's
      ``weak`` = moment-matched; WEAK = code's ``no_prior``). The
      paired-t p-value is computed on per-seed TERMINAL ``acc_cal``
      (or ``psnr_cal`` for recon) values, matching the convention in
      docs/section23_bonferroni_significance.md ("paired two-sided
      t-test on terminal-window cal value across seeds"). Pairing is
      restricted to the FAB-vs-NPR common-seed subset.
  5.  The Bonferroni threshold is alpha = 0.05 / 48 = 1.0417e-3.
      A cell is starred if (FAB-vs-NPR paired-t p < threshold) AND the
      reference-vs-drifted gap is nontrivial (mean |ref - drift| > 5 pp
      on the FAB arm, the conservative gap-existence heuristic used in
      the original table).
"""
from __future__ import annotations
import json
import re
import sys
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OUT_TEX  = REPO / "z_paper_writing" / "tables" / "cross_arch_recovery.tex"
SUPP_TEX = REPO / "z_paper_writing" / "_supp_body.tex"

ARCH_ROW_LABEL = {
    "clem": "Clements 16-mode",
    "reck": "Reck 16-mode",
    "mrr":  "MRR crossbar",
    "pin":  "PIN 4-class hybrid",
}

# Row order in the main table (matches the existing layout)
ROW_ORDER = [
    ("clem", "class", "fashion"),
    ("reck", "class", "fashion"),
    ("clem", "class", "mnist"),
    ("reck", "class", "mnist"),
    ("clem", "recon", "fashion"),
    ("reck", "recon", "fashion"),
    ("clem", "recon", "mnist"),
    ("reck", "recon", "mnist"),
    ("mrr",  "class", "fashion"),
    ("mrr",  "class", "mnist"),
    ("mrr",  "recon", "fashion"),
    ("mrr",  "recon", "mnist"),
    ("pin",  "class", "fashion"),
    ("pin",  "class", "mnist"),
    ("pin",  "recon", "fashion"),
    ("pin",  "recon", "mnist"),
]

# Canonical data sources — copied from
# experiments/figures/section23_unified_recovery.py CONFIG dict so the
# numerical table and the corresponding figure remain in lock-step.
CONFIG: Dict[Tuple[str, str, str], dict] = {
    ("pin", "class", "fashion"): dict(
        schema="pin_class",
        fab="experiments/pin_pilot/artifacts/nandi_fashion_prior_abl_20260425_0036_n12/fab",
        weak="experiments/pin_pilot/artifacts/nandi_fashion_prior_abl_20260425_0036_n12/weak",
        npr="experiments/pin_pilot/artifacts/nandi_fashion_prior_abl_20260425_0036_n12/no_prior",
    ),
    ("pin", "class", "mnist"): dict(
        schema="pin_class",
        fab="experiments/pin_pilot/artifacts/nandi_prior_abl_20260424_1504/fab",
        weak="experiments/pin_pilot/artifacts/nandi_prior_abl_20260424_1504/weak",
        npr="experiments/pin_pilot/artifacts/nandi_prior_abl_20260424_1504/no_prior",
    ),
    ("pin", "recon", "fashion"): dict(
        schema="pin_recon",
        fab="experiments/pin_pilot/artifacts/nandi_fashion_recon_24_bugfix_20260426_0123/fab",
        weak="experiments/pin_pilot/artifacts/nandi_fashion_recon_24_bugfix_20260426_0123/weak",
        npr="experiments/pin_pilot/artifacts/nandi_fashion_recon_24_bugfix_20260426_0123/no_prior",
    ),
    ("pin", "recon", "mnist"): dict(
        schema="pin_recon",
        fab="experiments/pin_pilot/artifacts/nandi_mnist_recon_24_bugfix_20260426_0134/fab",
        weak="experiments/pin_pilot/artifacts/nandi_mnist_recon_24_bugfix_20260426_0134/weak",
        npr="experiments/pin_pilot/artifacts/nandi_mnist_recon_24_bugfix_20260426_0134/no_prior",
    ),
    ("clem", "class", "fashion"): dict(
        schema="list_acc",
        fab="outputs/task_recovery_s23sidecar_fashion_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        weak="outputs/task_recovery_s23sidecar_fashion_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        npr="outputs/task_recovery_s23sidecar_fashion_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ),
    ("clem", "class", "mnist"): dict(
        schema="list_acc",
        fab="outputs/task_recovery_s23sidecar_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        weak="outputs/task_recovery_s23sidecar_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        npr="outputs/task_recovery_s23sidecar_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ),
    ("clem", "recon", "fashion"): dict(
        schema="list_psnr",
        fab="outputs/task_recovery_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        weak="outputs/task_recovery_s23sidecar_fashion_recon_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        npr="outputs/task_recovery_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ),
    ("clem", "recon", "mnist"): dict(
        schema="list_psnr",
        fab="outputs/task_recovery_s23sidecar_mnist_recon_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        weak="outputs/task_recovery_s23sidecar_mnist_recon_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        npr="outputs/task_recovery_s23sidecar_mnist_recon_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
    ),
    ("reck", "class", "fashion"): dict(
        schema="list_acc",
        fab="outputs/task_recovery_reck_s23sidecar_fashion_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        weak="outputs/task_recovery_reck_s23sidecar_fashion_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        npr="outputs/task_recovery_reck_s23sidecar_fashion_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    ),
    ("reck", "class", "mnist"): dict(
        schema="list_acc",
        fab="outputs/task_recovery_reck_s23sidecar_mnist_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        weak="outputs/task_recovery_reck_s23sidecar_mnist_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        npr="outputs/task_recovery_reck_s23sidecar_mnist_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    ),
    ("reck", "recon", "fashion"): dict(
        schema="list_psnr",
        fab="outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        weak="outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        npr="outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    ),
    ("reck", "recon", "mnist"): dict(
        schema="list_psnr",
        fab="outputs/task_recovery_reck_s23sidecar_mnist_recon_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        weak="outputs/task_recovery_reck_s23sidecar_mnist_recon_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        npr="outputs/task_recovery_reck_s23sidecar_mnist_recon_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    ),
    ("mrr", "class", "fashion"): dict(
        schema="mrr_acc",
        fab=("outputs/mrr_nandi_abl_fashion_remote/F1_phy_w50_s030", "mode_fabrication_scale"),
        weak=("outputs/mrr_nandi_abl_fashion_remote/F1_phy_w50_s030", "mode_weak_gaussian"),
        npr=("outputs/mrr_nandi_abl_fashion_remote/F1_phy_w50_s030", "mode_no_prior"),
    ),
    ("mrr", "class", "mnist"): dict(
        schema="mrr_acc",
        fab=("outputs/mrr_nandi_abl_remote/D1_phy_w50_s030", "mode_fabrication_scale"),
        weak=("outputs/mrr_nandi_abl_remote/D1_phy_w50_s030", "mode_weak_gaussian"),
        npr=("outputs/mrr_nandi_abl_remote/D1_phy_w50_s030", "mode_no_prior"),
    ),
    ("mrr", "recon", "fashion"): dict(
        schema="mrr_recon",
        fab=("outputs/mrr_recon_abl_dual50w_remote/M1_fab_scale", "mode_fabrication_scale"),
        weak=("outputs/mrr_recon_abl_dual50w_remote/M2_weak_gaussian", "mode_weak_gaussian"),
        npr=("outputs/mrr_recon_abl_dual50w_remote/M3_no_prior", "mode_no_prior"),
    ),
    ("mrr", "recon", "mnist"): dict(
        schema="mrr_recon",
        fab=("outputs/mrr_recon_abl_dual50w_mnist_remote/M1_fab_scale", "mode_fabrication_scale"),
        weak=("outputs/mrr_recon_abl_dual50w_mnist_remote/M2_weak_gaussian", "mode_weak_gaussian"),
        npr=("outputs/mrr_recon_abl_dual50w_mnist_remote/M3_no_prior", "mode_no_prior"),
    ),
}

W_TERMINAL = 49
BONF_THRESHOLD = 0.05 / 48.0   # = 1.0417e-3
GAP_HEURISTIC_PP = 0.05        # 5 percentage points / 5 PSNR-dB analogue


# --------------------------------------------------------------------------
# Per-seed extractors. Each returns a dict {seed_idx: (cal, drift, ref)}.
# --------------------------------------------------------------------------

_SEED_RE = re.compile(r"seed_(\d+)")


def _load_list_recovery(root: Path, metric: str) -> Dict[int, Tuple[float, float, float]]:
    """Schema 'list_*': each seed_N.json is List[record], one per window.

    metric='acc'  → use acc_cal / acc_uncal / acc_oracle
    metric='psnr' → use psnr_cal / psnr_uncal / psnr_oracle
    """
    if metric == "acc":
        kc, ku, ko = "acc_cal", "acc_uncal", "acc_oracle"
    elif metric == "psnr":
        kc, ku, ko = "psnr_cal", "psnr_uncal", "psnr_oracle"
    else:
        raise ValueError(metric)
    out: Dict[int, Tuple[float, float, float]] = {}
    for f in sorted(root.glob("seed_*.json")):
        m = _SEED_RE.search(f.name)
        if not m:
            continue
        seed = int(m.group(1))
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        recs = [r for r in data if r.get("window") == W_TERMINAL]
        if not recs:
            continue
        r = recs[0]
        try:
            cal = float(r[kc]); drift = float(r[ku]); ref = float(r[ko])
        except (KeyError, TypeError):
            continue
        if any(map(lambda x: not math.isfinite(x), (cal, drift, ref))):
            continue
        out[seed] = (cal, drift, ref)
    return out


def _load_mrr_recovery(root: Path, mode_key: str, *, metric: str
                       ) -> Dict[int, Tuple[float, float, float]]:
    """Schema 'mrr_*': each seed_N.json is a dict with mode_<name>:[per-window]
    plus top-level acc_raw_per_window (uncalibrated) and oracle_acc.

    metric='acc' → numerator/denominator in raw accuracy.
    metric='neg_rmse' → cal/uncal/oracle are stored as -RMSE under acc_cal etc.;
                        recovery ratio is identical whether computed in -RMSE
                        or in PSNR (monotone linear at the unitary level — but
                        they differ off-linear). We compute the ratio in
                        -RMSE space because that is the metric of optimisation
                        and matches the figure pipeline.
    """
    out: Dict[int, Tuple[float, float, float]] = {}
    for f in sorted(root.glob("seed_*.json")):
        m = _SEED_RE.search(f.name)
        if not m:
            continue
        seed = int(m.group(1))
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        mode = data.get(mode_key)
        if not isinstance(mode, list) or len(mode) <= W_TERMINAL:
            continue
        wrec = mode[W_TERMINAL]
        try:
            cal = float(wrec["acc_cal"])
        except (KeyError, TypeError):
            continue
        # 'ref' from per-window oracle if present, else top-level oracle.
        if "acc_oracle" in wrec:
            ref = float(wrec["acc_oracle"])
        else:
            ref = float(data.get("oracle_acc"))
        # 'drift' from top-level raw-per-window (no Brownian, no win-cal).
        raw = data.get("acc_raw_per_window")
        if isinstance(raw, list) and len(raw) > W_TERMINAL:
            drift = float(raw[W_TERMINAL])
        elif "acc_true" in wrec:
            # Fallback (rare): acc_true is the post-Brownian baseline.
            drift = float(wrec["acc_true"])
        else:
            continue
        if any(map(lambda x: not math.isfinite(x), (cal, drift, ref))):
            continue
        out[seed] = (cal, drift, ref)
    return out


def _load_pin_class_recovery(root: Path) -> Dict[int, Tuple[float, float, float]]:
    """PIN class: seed_NNN/smoke_10w_cal.json with summary list + accuracy_oracle."""
    out: Dict[int, Tuple[float, float, float]] = {}
    for sd in sorted(root.glob("seed_*")):
        m = _SEED_RE.search(sd.name)
        if not m:
            continue
        seed = int(m.group(1))
        f = sd / "smoke_10w_cal.json"
        if not f.exists():
            continue
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        s = data.get("summary", [])
        recs = [r for r in s if r.get("window") == W_TERMINAL]
        if not recs:
            continue
        r = recs[0]
        try:
            cal = float(r["cal_mean"])
            drift = float(r["uncal_mean"])
            ref = float(data["accuracy_oracle"])
        except (KeyError, TypeError):
            continue
        if any(map(lambda x: not math.isfinite(x), (cal, drift, ref))):
            continue
        out[seed] = (cal, drift, ref)
    return out


def _load_pin_recon_recovery(root: Path) -> Dict[int, Tuple[float, float, float]]:
    """PIN recon: seed_NNN/smoke_10w_recon.json with summary list + psnr_oracle.

    PIN recon stores RMSE per window (cal_rmse_mean, uncal_rmse_mean). For
    consistency with Clem/Reck recon (which store PSNR=dB directly), we
    convert to PSNR: PSNR = -20·log10(max(RMSE, 1e-12)).
    Recovery ratio is computed in PSNR space, matching the figure pipeline.
    """
    out: Dict[int, Tuple[float, float, float]] = {}
    for sd in sorted(root.glob("seed_*")):
        m = _SEED_RE.search(sd.name)
        if not m:
            continue
        seed = int(m.group(1))
        f = sd / "smoke_10w_recon.json"
        if not f.exists():
            continue
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        s = data.get("summary", [])
        recs = [r for r in s if r.get("window") == W_TERMINAL]
        if not recs:
            continue
        r = recs[0]
        try:
            cal_r = float(r["cal_rmse_mean"]); drift_r = float(r["uncal_rmse_mean"])
            ref_psnr = float(data.get("psnr_oracle",
                                      -20.0 * math.log10(max(float(data["rmse_oracle"]), 1e-12))))
        except (KeyError, TypeError):
            continue
        to_psnr = lambda x: -20.0 * math.log10(max(x, 1e-12))
        cal = to_psnr(cal_r); drift = to_psnr(drift_r); ref = ref_psnr
        if any(map(lambda x: not math.isfinite(x), (cal, drift, ref))):
            continue
        out[seed] = (cal, drift, ref)
    return out


def _load_arm(spec, schema: str) -> Dict[int, Tuple[float, float, float]]:
    if schema == "list_acc":
        return _load_list_recovery(REPO / spec, "acc")
    if schema == "list_psnr":
        return _load_list_recovery(REPO / spec, "psnr")
    if schema == "mrr_acc":
        path, key = spec
        return _load_mrr_recovery(REPO / path, key, metric="acc")
    if schema == "mrr_recon":
        path, key = spec
        return _load_mrr_recovery(REPO / path, key, metric="neg_rmse")
    if schema == "pin_class":
        return _load_pin_class_recovery(REPO / spec)
    if schema == "pin_recon":
        return _load_pin_recon_recovery(REPO / spec)
    raise ValueError(schema)


# --------------------------------------------------------------------------
# Per-cell stats.
# --------------------------------------------------------------------------

def _rec_ratio(cal: float, drift: float, ref: float, eps: float = 1e-6) -> Optional[float]:
    denom = ref - drift
    if abs(denom) < eps:
        return None
    return (cal - drift) / denom


def compute_cell(cfg: dict) -> dict:
    arms = {arm: _load_arm(cfg[arm], cfg["schema"]) for arm in ("fab", "weak", "npr")}
    # Per-seed recovery ratio for each arm.
    rec = {arm: {s: _rec_ratio(*vals) for s, vals in arms[arm].items()
                 if _rec_ratio(*vals) is not None}
           for arm in arms}
    # Per-seed terminal cal value (the metric the bonferroni doc uses for its
    # paired t-test — corresponds to acc_cal or psnr_cal at w=49).
    cal = {arm: {s: vals[0] for s, vals in arms[arm].items()
                 if math.isfinite(vals[0])}
           for arm in arms}

    seeds_each = {a: set(rec[a]) for a in rec}
    seeds_triple = sorted(seeds_each["fab"] & seeds_each["weak"] & seeds_each["npr"])
    # The "FAB-vs-WEAK" comparison in the published table refers to the
    # rightmost numeric column ("WEAK, weakly informative") which is the
    # ``no_prior`` arm in code-internal naming.
    seeds_fnpr = sorted(seeds_each["fab"] & seeds_each["npr"])
    seeds_fweak = sorted(seeds_each["fab"] & seeds_each["weak"])

    summary = {}
    # Report per-arm summary statistics using ALL available seeds for that arm,
    # matching the figure ribbon (Fig 5 / Fig S6) which plots the per-window
    # mean across the maximum available seeds per arm. The 3-way intersection
    # is still used below for paired Bonferroni tests, but using it for summary
    # statistics under-represents arms with more seeds (most affected:
    # clem-class-MNIST where weak n=5 vs fab/npr n=12).
    for arm in ("fab", "weak", "npr"):
        vals = np.array(list(rec[arm].values()))
        if vals.size == 0:
            summary[arm] = (np.nan, np.nan, 0)
        else:
            mu = float(vals.mean())
            sd = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            summary[arm] = (mu, sd, vals.size)

    # Reference-drift gap on FAB arm.
    gap_pairs = [arms["fab"][s][2] - arms["fab"][s][1] for s in seeds_triple
                 if s in arms["fab"]]
    ref_drift_gap_mean = float(np.mean(gap_pairs)) if gap_pairs else 0.0

    # Paired-t on terminal cal values, FAB vs NPR (the table-WEAK column).
    p_fab_npr = float("nan")
    if len(seeds_fnpr) >= 2:
        a = np.array([cal["fab"][s] for s in seeds_fnpr])
        b = np.array([cal["npr"][s] for s in seeds_fnpr])
        try:
            _, p_fab_npr = stats.ttest_rel(a, b)
            p_fab_npr = float(p_fab_npr)
        except Exception:
            p_fab_npr = float("nan")
    # Also compute FAB-vs-WEAK (code WEAK = MM column) for reference / diagnostics.
    p_fab_mm = float("nan")
    if len(seeds_fweak) >= 2:
        a = np.array([cal["fab"][s]  for s in seeds_fweak])
        b = np.array([cal["weak"][s] for s in seeds_fweak])
        try:
            _, p_fab_mm = stats.ttest_rel(a, b)
            p_fab_mm = float(p_fab_mm)
        except Exception:
            p_fab_mm = float("nan")

    # Star: Bonferroni significance on FAB-vs-(table)WEAK + nontrivial gap.
    star = (math.isfinite(p_fab_npr)
            and p_fab_npr < BONF_THRESHOLD
            and ref_drift_gap_mean > GAP_HEURISTIC_PP)

    return dict(
        summary=summary,
        n_triple=len(seeds_triple),
        n_fnpr=len(seeds_fnpr),
        n_fweak=len(seeds_fweak),
        seeds_triple=seeds_triple,
        ref_drift_gap_mean=ref_drift_gap_mean,
        p_fab_npr=p_fab_npr,
        p_fab_mm=p_fab_mm,
        star=star,
    )


# --------------------------------------------------------------------------
# TeX emission.
# --------------------------------------------------------------------------

# Find the cell that holds the bolded "winner" (max FAB recovery, used in
# the original table for rowcolor + bold). Locked to ("reck","class","fashion")
# to preserve the existing typesetting choice unless the maxima moves.

def _row_fmt(label: str, td: str, cell: dict, *, bold: bool, rowcolor: bool) -> str:
    """Format a row matching the published main-table aesthetic.

    Style choices preserved from the previous table revision:
      - FAB column: no leading '+' sign for non-negative values
        (matches the original "0.92 ± 0.13" style).
      - MM and WEAK columns: explicit '+' for non-negative values
        (matches the original "+0.17 ± 0.21" style).
      - bolded + rowcolor on the max-FAB row.
    """
    fab, weak, npr = cell["summary"]["fab"], cell["summary"]["weak"], cell["summary"]["npr"]
    star = r"$\star$" if cell["star"] else "---"
    def fmt_signed(mu, sd):
        if not math.isfinite(mu): return "---"
        return f"${mu:+.2f} \\pm {sd:.2f}$"
    def fmt_unsigned(mu, sd):
        if not math.isfinite(mu): return "---"
        return f"${mu:.2f} \\pm {sd:.2f}$"
    fab_s = fmt_unsigned(fab[0], fab[1])
    if bold and math.isfinite(fab[0]):
        fab_s = f"$\\mathbf{{{fab[0]:.2f} \\pm {fab[1]:.2f}}}$"
    weak_s = fmt_signed(weak[0], weak[1])
    npr_s = fmt_signed(npr[0], npr[1])
    prefix = r"\rowcolor{winshade}" if rowcolor else ""
    return f"{prefix}{label} & {td} & {fab_s} & {weak_s} & {npr_s} & {star} \\\\"


def emit_table(rows_data: dict) -> str:
    # Identify the max FAB row.
    max_fab_key = max(ROW_ORDER,
                      key=lambda k: (rows_data[k]["summary"]["fab"][0]
                                     if math.isfinite(rows_data[k]["summary"]["fab"][0])
                                     else -1e9))

    header = (
        r"\begin{table}[!tbp]" + "\n"
        r"\centering" + "\n"
        r"\caption[Cross-architecture recovery under FAB ($w=49$).]"
        r"{Cross-architecture deployment recovery under the FAB prior at the "
        r"deepest deployment window ($w=49$). Per-configuration recovery ratio "
        r"$r=(\mathrm{cal}-\mathrm{drifted})/(\mathrm{ref}-\mathrm{drifted})$ "
        r"at the deepest deployment window; $r=1$ is full recovery. Values are "
        r"mean~$\pm$~1\,s.d.\ over the seeds available in each arm, matching the "
        r"figure-ribbon convention of Fig.~\ref{fig:cross_arch} and Extended Data "
        r"Fig.~\ref{fig:cross_arch_mnist}. Bonferroni-corrected paired $t$-test "
        r"$p$-values are reported for FAB versus WEAK at family-wise "
        r"$\alpha=0.05$ over 48 cell-by-pair comparisons (threshold "
        r"$p<1.04\times 10^{-3}$); paired tests use the two-way FAB$\cap$WEAK seed "
        r"intersection. Configurations with non-trivial reference--drifted gap are "
        r"marked $\star$ when FAB-vs-WEAK survives Bonferroni correction. "
        r"Abbreviations: FAB, fabrication-scale prior; "
        r"MM, moment-matched isotropic prior; WEAK, weakly informative isotropic prior.}" + "\n"
        r"\label{tab:cross_arch_recovery}" + "\n"
        r"\begin{tabular}{@{}llrrrr@{}}" + "\n"
        r"\toprule" + "\n"
        r"Architecture & Task / Dataset & FAB $r$ & MM $r$ & WEAK $r$ & FAB-WEAK Bonf \\" + "\n"
        r"\midrule" + "\n"
    )
    body = []
    for key in ROW_ORDER:
        arch, task, dataset = key
        ds_name = "Fashion" if dataset == "fashion" else "MNIST"
        # Pad MNIST/dataset width like the existing layout: "class / MNIST  "
        td_pad = "MNIST " if dataset == "mnist" else "Fashion"
        td = f"{task} / {td_pad}"
        bold = (key == max_fab_key)
        rowcolor = (key == max_fab_key)
        body.append(_row_fmt(ARCH_ROW_LABEL[arch], td, rows_data[key],
                             bold=bold, rowcolor=rowcolor))
    footer = (
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
        r"\end{table}" + "\n"
    )
    return header + "\n".join(body) + "\n" + footer


def emit_supp_rows(rows_data: dict) -> str:
    """TeX rows formatted for paste-replacement of the inlined supp table."""
    # NOTE the supp inline uses a slightly different per-row layout style
    # ("Clements 16-mode & class / Fashion & $+0.92 \\pm 0.13$ & ..." — pluses
    # explicit, no bold/rowcolor). We reproduce that style.
    lines = []
    for key in ROW_ORDER:
        arch, task, dataset = key
        ds_name = "Fashion" if dataset == "fashion" else "MNIST"
        # Match the supp's aesthetic: "class / Fashion " with trailing pad
        td = f"{task} / {ds_name}" + (" " if ds_name == "MNIST" else "")
        cell = rows_data[key]
        fab, weak, npr = cell["summary"]["fab"], cell["summary"]["weak"], cell["summary"]["npr"]
        def fmt(mu, sd):
            if not math.isfinite(mu): return "---"
            return f"${mu:+.2f} \\pm {sd:.2f}$"
        star = r"$\star$" if cell["star"] else "---"
        arch_label = ARCH_ROW_LABEL[arch]
        # 'PIN 4-class hybrid' is the row label in the main table, but the
        # supp uses 'PIN 4-class' (without 'hybrid'). Match supp style.
        if arch == "pin":
            arch_label = "PIN 4-class     "
        lines.append(f"{arch_label:18s}& {td:18s}& {fmt(fab[0],fab[1])} & "
                     f"{fmt(weak[0],weak[1])} & {fmt(npr[0],npr[1])} & {star} \\\\")
    return "\n".join(lines)


def _read_old_rows(path: Path) -> Dict[Tuple[str, str, str], dict]:
    """Parse the existing TeX table to grab (mu, sd) for the diff print."""
    pat = re.compile(r"^\s*(?:\\rowcolor\{[^}]+\})?(.+?)&\s*(.+?)&\s*(.+?)&\s*(.+?)&\s*(.+?)&\s*(.+?)\s*\\\\\s*$")
    val_re = re.compile(r"([+\-]?\d*\.?\d+)\s*\\?pm\s*([+\-]?\d*\.?\d+)")

    def parse_val(s: str) -> tuple[float, float]:
        s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
        s = s.replace("$", "").strip()
        m = val_re.search(s)
        if not m:
            return (float("nan"), float("nan"))
        return (float(m.group(1)), float(m.group(2)))

    name_to_arch = {
        "Clements 16-mode": "clem",
        "Reck 16-mode": "reck",
        "MRR crossbar": "mrr",
        "PIN 4-class hybrid": "pin",
        "PIN 4-class": "pin",
    }
    out = {}
    for line in path.read_text().splitlines():
        m = pat.match(line)
        if not m:
            continue
        arch_lbl = re.sub(r"\\rowcolor\{[^}]+\}", "", m.group(1)).strip()
        if arch_lbl not in name_to_arch:
            continue
        td = m.group(2).strip()
        # td of form "class / Fashion" or "class / MNIST"
        try:
            task, dataset = [x.strip() for x in td.split("/")]
        except ValueError:
            continue
        ds = "fashion" if dataset.lower().startswith("f") else "mnist"
        key = (name_to_arch[arch_lbl], task.strip(), ds)
        fab = parse_val(m.group(3)); weak = parse_val(m.group(4)); npr = parse_val(m.group(5))
        star = r"\star" in m.group(6)
        out[key] = dict(fab=fab, weak=weak, npr=npr, star=star)
    return out


# --------------------------------------------------------------------------
# Main.
# --------------------------------------------------------------------------

def main() -> None:
    rows_data: Dict[Tuple[str, str, str], dict] = {}
    for key in ROW_ORDER:
        cfg = CONFIG[key]
        rows_data[key] = compute_cell(cfg)

    tex = emit_table(rows_data)
    OUT_TEX.write_text(tex)
    print(f"Wrote {OUT_TEX}\n")

    # NOTE: tab:cross_arch_full was deleted from _supp_body.tex on 2026-05-16
    # as a duplicate of Table~\ref{tab:cross_arch_recovery}; the supp block
    # write-back is intentionally disabled. Single source of truth is now the
    # main-text table only.
    print()

    # Show OLD-vs-NEW diff vs the existing main table.
    old_rows = _read_old_rows(OUT_TEX)   # the file we just rewrote (no good for diff)
    # Re-read from git HEAD instead.
    import subprocess
    try:
        git_old = subprocess.check_output(
            ["git", "-C", str(REPO), "show", f"HEAD:z_paper_writing/tables/cross_arch_recovery.tex"],
            stderr=subprocess.DEVNULL,
        ).decode()
        old_path = REPO / ".__old_cross_arch_tmp.tex"
        old_path.write_text(git_old)
        old_rows = _read_old_rows(old_path)
        old_path.unlink()
    except Exception as e:
        print(f"(git show failed: {e}; OLD diff column unavailable)\n")
        old_rows = {}

    print("OLD-vs-NEW diff (FAB col first, then WEAK, NPR, star):\n")
    header = (f"  {'cell':38s} | {'OLD FAB':>16s} -> {'NEW FAB':>16s} | "
              f"{'OLD WEAK':>16s} -> {'NEW WEAK':>16s} | "
              f"{'OLD NPR':>16s} -> {'NEW NPR':>16s} | star")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for key in ROW_ORDER:
        new = rows_data[key]["summary"]
        old = old_rows.get(key, {"fab":(float("nan"),float("nan")),
                                  "weak":(float("nan"),float("nan")),
                                  "npr":(float("nan"),float("nan")),
                                  "star":False})
        def s(t): return f"{t[0]:+.2f} ± {t[1]:.2f}" if math.isfinite(t[0]) else "—"
        sn = rows_data[key]["star"]
        ss = "★→★" if (old.get("star") and sn) else ("→★" if sn else ("★→" if old.get("star") else "—"))
        cellname = f"{key[0]}/{key[1]}/{key[2]}"
        print(f"  {cellname:38s} | {s(old['fab']):>16s} -> {s(new['fab']):>16s} | "
              f"{s(old['weak']):>16s} -> {s(new['weak']):>16s} | "
              f"{s(old['npr']):>16s} -> {s(new['npr']):>16s} | {ss}")
    print()
    print(f"Bonferroni p-values (paired-t on terminal cal value, threshold {BONF_THRESHOLD:.2e}):")
    print(f"  {'cell':32s}  n_FN  p(FAB vs WEAK=npr)   n_FM  p(FAB vs MM=weak)   gap     star")
    for key in ROW_ORDER:
        cd = rows_data[key]
        print(f"  {key[0]}/{key[1]}/{key[2]:7s}            {cd['n_fnpr']:3d}   {cd['p_fab_npr']:.3e}            "
              f"{cd['n_fweak']:3d}   {cd['p_fab_mm']:.3e}         {cd['ref_drift_gap_mean']:+.3f}  "
              f"{'★' if cd['star'] else ''}")

    # Emit supp rows for paste-replacement guidance.
    print("\n---- Replacement rows for _supp_body.tex (lines 987-1002) ----")
    print(emit_supp_rows(rows_data))


if __name__ == "__main__":
    main()

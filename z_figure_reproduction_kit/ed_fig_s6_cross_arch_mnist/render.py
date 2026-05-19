#!/usr/bin/env python3
"""§2.3 unified Nature-style cross-architecture deployment-recovery figure.

Renders task recovery across architectures and task types in ONE coherent
panel system. Best-result configs only (skips intermediate / process
validation / smoke runs).

Naming convention (uniform across panels):
  - "FAB" (blue):   physics-informed prior   (FAB / PHY / fab_scale arms)
  - "WEAK (weakly informative)" (red): unstructured baseline   (NO_PRIOR / FROZ / no_prior)
  - "Oracle" (black dashed): task at z_ref (counterfactual pristine state)
  - "Drifted" (gray dotted): task at z_uncal (no calibration)

Output:
  experiments/figures/section23_unified_recovery_fashion.png   (3×2 main)
  experiments/figures/section23_unified_recovery_mnist.png     (companion)
  experiments/figures/section23_unified_recovery_recovery_bars.png  (terminal Δ)
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
from typing import Any
import numpy as np
import matplotlib.pyplot as plt

# ── Import paper-wide unified style ──────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from _paper_style import (
    apply_paper_style, PALETTE, ROLE_COLORS, FIG_SIZES,
    set_panel_label, standard_legend, save_figure,
)
apply_paper_style(font_size=9)

# --------------------------------------------------------------------------
# Paths to the canonical "best result" directory per (arch, task, dataset).
# Schema A: list-of-records with acc_cal/acc_uncal/acc_oracle (Clem/Reck class)
# Schema B: list-of-records with rmse_cal/psnr_cal etc. (Clem/Reck recon)
# Schema C: dict with mode_<name> sub-list (MRR)
# --------------------------------------------------------------------------

CONFIG = {
    # PIN (hybrid photonic integrated network) — full 3-arm ablation: fab/weak/no_prior
    ("pin", "class", "fashion"): {
        # Updated to n=12 from JOB 30571 (was n=5 from 0036 run).
        "schema": "pin_class",
        "fab":    "experiments/pin_pilot/artifacts/nandi_fashion_prior_abl_20260425_0036_n12/fab",
        "weak":   "experiments/pin_pilot/artifacts/nandi_fashion_prior_abl_20260425_0036_n12/weak",
        "npr":    "experiments/pin_pilot/artifacts/nandi_fashion_prior_abl_20260425_0036_n12/no_prior",
        "metric": "acc",
    },
    ("pin", "class", "mnist"): {
        "schema": "pin_class",
        "fab":    "experiments/pin_pilot/artifacts/nandi_prior_abl_20260424_1504/fab",
        "weak":   "experiments/pin_pilot/artifacts/nandi_prior_abl_20260424_1504/weak",
        "npr":    "experiments/pin_pilot/artifacts/nandi_prior_abl_20260424_1504/no_prior",
        "metric": "acc",
    },
    ("pin", "recon", "fashion"): {
        # Bugfix run — original 20260425_1425 had degenerate prior switch (3 arms identical).
        "schema": "pin_recon",
        "fab":    "experiments/pin_pilot/artifacts/nandi_fashion_recon_24_bugfix_20260426_0123/fab",
        "weak":   "experiments/pin_pilot/artifacts/nandi_fashion_recon_24_bugfix_20260426_0123/weak",
        "npr":    "experiments/pin_pilot/artifacts/nandi_fashion_recon_24_bugfix_20260426_0123/no_prior",
        "metric": "psnr",
    },
    ("pin", "recon", "mnist"): {
        "schema": "pin_recon",
        "fab":    "experiments/pin_pilot/artifacts/nandi_mnist_recon_24_bugfix_20260426_0134/fab",
        "weak":   "experiments/pin_pilot/artifacts/nandi_mnist_recon_24_bugfix_20260426_0134/weak",
        "npr":    "experiments/pin_pilot/artifacts/nandi_mnist_recon_24_bugfix_20260426_0134/no_prior",
        "metric": "psnr",
    },
    # Classification — Fashion-MNIST
    ("clem", "class", "fashion"): {
        "schema": "list",
        "fab":    "outputs/task_recovery_s23sidecar_fashion_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "weak":   "outputs/task_recovery_s23sidecar_fashion_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "npr":    "outputs/task_recovery_s23sidecar_fashion_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "metric": "acc",  # higher better, ∈ [0,1]
    },
    ("reck", "class", "fashion"): {
        "schema": "list",
        "fab":    "outputs/task_recovery_reck_s23sidecar_fashion_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "weak":   "outputs/task_recovery_reck_s23sidecar_fashion_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "npr":    "outputs/task_recovery_reck_s23sidecar_fashion_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "metric": "acc",
    },
    ("mrr", "class", "fashion"): {
        # F1_phy_w50_s030 contains all 3 prior modes baked into the same
        # seed JSONs (mode_fabrication_scale / mode_weak_gaussian / mode_no_prior).
        "schema": "mrr",
        "fab":    ("outputs/mrr_nandi_abl_fashion_remote/F1_phy_w50_s030", "mode_fabrication_scale"),
        "weak":   ("outputs/mrr_nandi_abl_fashion_remote/F1_phy_w50_s030", "mode_weak_gaussian"),
        "npr":    ("outputs/mrr_nandi_abl_fashion_remote/F1_phy_w50_s030", "mode_no_prior"),
        "metric": "acc",
    },
    # Reconstruction — Fashion-MNIST
    ("clem", "recon", "fashion"): {
        "schema": "list",
        "fab":    "outputs/task_recovery_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "weak":   "outputs/task_recovery_s23sidecar_fashion_recon_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "npr":    "outputs/task_recovery_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "metric": "psnr",  # higher better, dB
    },
    ("reck", "recon", "fashion"): {
        "schema": "list",
        "fab":    "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "weak":   "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "npr":    "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "metric": "psnr",
    },
    ("mrr", "recon", "fashion"): {
        # Upgraded dual50w run (n_windows=50, supersedes pixproj w=10).
        "schema": "mrr",
        "fab":    ("outputs/mrr_recon_abl_dual50w_remote/M1_fab_scale",     "mode_fabrication_scale"),
        "weak":   ("outputs/mrr_recon_abl_dual50w_remote/M2_weak_gaussian", "mode_weak_gaussian"),
        "npr":    ("outputs/mrr_recon_abl_dual50w_remote/M3_no_prior",      "mode_no_prior"),
        "metric": "neg_rmse",  # MRR recon stores -RMSE under acc_cal/acc_oracle/acc_true
    },
    # Classification — MNIST (companion)
    ("clem", "class", "mnist"): {
        "schema": "list",
        "fab":    "outputs/task_recovery_s23sidecar_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "weak":   "outputs/task_recovery_s23sidecar_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "npr":    "outputs/task_recovery_s23sidecar_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "metric": "acc",
    },
    ("reck", "class", "mnist"): {
        "schema": "list",
        "fab":    "outputs/task_recovery_reck_s23sidecar_mnist_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "weak":   "outputs/task_recovery_reck_s23sidecar_mnist_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "npr":    "outputs/task_recovery_reck_s23sidecar_mnist_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "metric": "acc",
    },
    ("mrr", "class", "mnist"): {
        # D1_phy_w50_s030 contains all 3 prior modes; matches the Fashion w=50 σ=0.030 config.
        "schema": "mrr",
        "fab":    ("outputs/mrr_nandi_abl_remote/D1_phy_w50_s030", "mode_fabrication_scale"),
        "weak":   ("outputs/mrr_nandi_abl_remote/D1_phy_w50_s030", "mode_weak_gaussian"),
        "npr":    ("outputs/mrr_nandi_abl_remote/D1_phy_w50_s030", "mode_no_prior"),
        "metric": "acc",
    },
    # Reconstruction — MNIST (companion)
    ("clem", "recon", "mnist"): {
        "schema": "list",
        "fab":    "outputs/task_recovery_s23sidecar_mnist_recon_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "weak":   "outputs/task_recovery_s23sidecar_mnist_recon_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "npr":    "outputs/task_recovery_s23sidecar_mnist_recon_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "metric": "psnr",
    },
    ("reck", "recon", "mnist"): {
        "schema": "list",
        "fab":    "outputs/task_recovery_reck_s23sidecar_mnist_recon_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "weak":   "outputs/task_recovery_reck_s23sidecar_mnist_recon_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "npr":    "outputs/task_recovery_reck_s23sidecar_mnist_recon_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "metric": "psnr",
    },
    ("mrr", "recon", "mnist"): {
        "schema": "mrr",
        "fab":    ("outputs/mrr_recon_abl_dual50w_mnist_remote/M1_fab_scale",     "mode_fabrication_scale"),
        "weak":   ("outputs/mrr_recon_abl_dual50w_mnist_remote/M2_weak_gaussian", "mode_weak_gaussian"),
        "npr":    ("outputs/mrr_recon_abl_dual50w_mnist_remote/M3_no_prior",      "mode_no_prior"),
        "metric": "neg_rmse",
    },
}

# --------------------------------------------------------------------------
# Loaders.
# --------------------------------------------------------------------------

def _list_load(path: str, metric: str) -> dict[str, np.ndarray]:
    """Schema A/B: each seed_NNN.json is a list[record]."""
    p = Path(path)
    cal_t, unc_t, ora_t = [], [], []
    for f in sorted(p.glob("seed_*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(d, list) or not d:
            continue
        if metric == "acc":
            kc, ku, ko = "acc_cal", "acc_uncal", "acc_oracle"
        elif metric == "psnr":
            kc, ku, ko = "psnr_cal", "psnr_uncal", "psnr_oracle"
        elif metric == "neg_rmse":
            kc, ku, ko = "neg_rmse_cal", "neg_rmse_uncal", "neg_rmse_oracle"
        else:
            raise ValueError(metric)
        if kc not in d[0]:
            continue
        cal_t.append([float(r[kc]) for r in d])
        unc_t.append([float(r[ku]) for r in d])
        ora_t.append([float(r[ko]) for r in d])
    if not cal_t:
        return {}
    # Pad ragged trajectories to common length (drop-shorter-than-max strategy).
    L = max(len(t) for t in cal_t)
    def _stack(traj):
        keep = [t for t in traj if len(t) >= L]
        return np.asarray(keep) if keep else np.empty((0, L))
    return dict(cal=_stack(cal_t), unc=_stack(unc_t), ora=_stack(ora_t))


def _mrr_load(spec: tuple[str, str], metric: str) -> dict[str, np.ndarray]:
    """Schema C: dict with mode_<name> sub-list and acc_raw_per_window for uncal.

    IMPORTANT MRR semantics: each seed JSON has THREE data layers
      • acc_raw_per_window   — raw drift, NO Brownian commit, NO win-cal
      • mode_*[w].acc_true   — drift + Brownian commit (PHY pooling already applied)
      • mode_*[w].acc_cal    — drift + Brownian commit + win-cal (full calibration)
    For cross-architecture comparison the "drifted" baseline must mirror
    Clem/Reck z_uncal (no calibration of any kind), so we use
    acc_raw_per_window. Using acc_true would silently fold the PHY-pool
    benefit into the drifted curve and shrink the apparent FAB-vs-NPR gap.
    """
    path, mode_key = spec
    p = Path(path)
    cal_t, unc_t, ora_t = [], [], []
    for f in sorted(p.glob("seed_*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(d, dict) or mode_key not in d:
            avail = [k for k in d if k.startswith("mode_")]
            if not avail:
                continue
            mode_key_use = avail[0]
        else:
            mode_key_use = mode_key
        m = d[mode_key_use]
        if not isinstance(m, list) or not m:
            continue
        cal_t.append([float(r["acc_cal"]) for r in m])
        # Uncal = acc_raw_per_window (true no-calibration baseline).
        if "acc_raw_per_window" in d and len(d["acc_raw_per_window"]) >= len(m):
            unc_t.append([float(x) for x in d["acc_raw_per_window"][:len(m)]])
        elif "acc_true" in m[0]:
            # Fallback: only some older runs lack acc_raw_per_window.
            unc_t.append([float(r["acc_true"]) for r in m])
        else:
            unc_t.append([float(r["acc_oracle"]) for r in m])
        # Oracle: per-window or top-level scalar.
        if "acc_oracle" in m[0]:
            ora_t.append([float(r["acc_oracle"]) for r in m])
        else:
            ora_v = float(d.get("oracle_acc", 0.0))
            ora_t.append([ora_v] * len(m))
    if not cal_t:
        return {}
    L = max(len(t) for t in cal_t)
    def _stack(traj):
        keep = [t for t in traj if len(t) >= L]
        return np.asarray(keep) if keep else np.empty((0, L))
    return dict(cal=_stack(cal_t), unc=_stack(unc_t), ora=_stack(ora_t))


def _pin_class_load(path: str) -> dict[str, np.ndarray]:
    """PIN class schema: each seed_NNN/smoke_10w_cal.json is a dict
    with per-window summary list and top-level accuracy_oracle."""
    p = Path(path)
    cal_t, unc_t, ora_t = [], [], []
    for sd in sorted(p.glob("seed_*")):
        f = sd / "smoke_10w_cal.json"
        if not f.exists():
            continue
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        s = d.get("summary", [])
        if not s:
            continue
        cal_t.append([float(r["cal_mean"])   for r in s])
        unc_t.append([float(r["uncal_mean"]) for r in s])
        ora_t.append([float(d["accuracy_oracle"])] * len(s))
    if not cal_t:
        return {}
    L = max(len(t) for t in cal_t)
    def _stack(traj):
        keep = [t for t in traj if len(t) >= L]
        return np.asarray(keep) if keep else np.empty((0, L))
    return dict(cal=_stack(cal_t), unc=_stack(unc_t), ora=_stack(ora_t))


def _pin_recon_load(path: str) -> dict[str, np.ndarray]:
    """PIN recon schema: same shape as PIN class but stores cal_rmse_mean
    and rmse_oracle. We convert to PSNR for visual consistency with
    Clem/Reck recon panels: psnr = -20·log10(rmse) for normalised pixel range."""
    p = Path(path)
    cal_t, unc_t, ora_t = [], [], []
    for sd in sorted(p.glob("seed_*")):
        f = sd / "smoke_10w_recon.json"
        if not f.exists():
            continue
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        s = d.get("summary", [])
        if not s:
            continue
        psnr_oracle = float(d.get("psnr_oracle",
                            -20.0 * math.log10(max(float(d["rmse_oracle"]), 1e-12))))
        def _to_psnr(x):
            return -20.0 * math.log10(max(float(x), 1e-12))
        cal_t.append([_to_psnr(r["cal_rmse_mean"])   for r in s])
        unc_t.append([_to_psnr(r["uncal_rmse_mean"]) for r in s])
        ora_t.append([psnr_oracle] * len(s))
    if not cal_t:
        return {}
    L = max(len(t) for t in cal_t)
    def _stack(traj):
        keep = [t for t in traj if len(t) >= L]
        return np.asarray(keep) if keep else np.empty((0, L))
    return dict(cal=_stack(cal_t), unc=_stack(unc_t), ora=_stack(ora_t))


def _neg_rmse_to_psnr(arr: np.ndarray) -> np.ndarray:
    """Convert MRR-recon −RMSE arrays into PSNR (dB) for visual parity
    with Clem/Reck/PIN recon panels. PSNR = −20·log10(RMSE) for [0,1] images."""
    if arr.size == 0:
        return arr
    rmse = np.maximum(-arr, 1.0e-12)
    return -20.0 * np.log10(rmse)


def _load_arm(cfg_arm, metric: str, schema: str = "list") -> dict[str, np.ndarray]:
    if schema == "pin_class":
        return _pin_class_load(cfg_arm)
    if schema == "pin_recon":
        return _pin_recon_load(cfg_arm)
    if isinstance(cfg_arm, tuple):
        d = _mrr_load(cfg_arm, metric)
        if metric == "neg_rmse" and d:
            for k in ("cal", "unc", "ora"):
                if k in d:
                    d[k] = _neg_rmse_to_psnr(d[k])
        return d
    return _list_load(cfg_arm, metric)


# --------------------------------------------------------------------------
# Plotting helpers.
# --------------------------------------------------------------------------

COL_FAB  = PALETTE['blue']           # physics-informed (hero) — Wong blue
COL_WEAK = PALETTE['orange']         # moment-matched isotropic — Wong orange
COL_NPR  = PALETTE['vermilion']      # WEAK weakly-informative prior — Wong vermilion
COL_UNC  = PALETTE['grey']           # drifted (uncalibrated)
COL_ORA  = PALETTE['black']          # oracle

ARCH_TITLES = {
    "clem": "Clements MZI mesh (16-mode)",
    "reck": "Reck MZI mesh (16-mode)",
    "mrr":  "MRR microring crossbar",
    "pin":  "PIN hybrid (MZI+MRR, 4-class / 24×24)",
}

TASK_TITLES = {
    "class": "Classification",
    "recon": "Reconstruction",
}

METRIC_YLABEL = {
    "acc":      "accuracy",
    "psnr":     "PSNR (dB)",
    "neg_rmse": "PSNR (dB)",   # MRR-recon −RMSE values are converted post-load
}


def _mean_ci(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if a.size == 0:
        return np.array([]), np.array([])
    m = a.mean(axis=0)
    s = a.std(axis=0, ddof=1) if a.shape[0] > 1 else np.zeros(a.shape[1])
    ci = 1.96 * s / np.sqrt(max(a.shape[0], 1))
    return m, ci


def _draw_panel(ax, fab, weak, npr, metric: str, *, show_legend: bool = False):
    arms = [d for d in (fab, weak, npr) if d]
    if not arms:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, fontsize=10, color="0.5")
        ax.set_xticks([]); ax.set_yticks([])
        return

    L = max(d["cal"].shape[1] for d in arms)
    x = np.arange(L)

    m_ora, _ = _mean_ci(arms[0]["ora"])
    if m_ora.size:
        ax.plot(x[:len(m_ora)], m_ora, color=COL_ORA, ls="--", lw=1.2,
                label="trained-state ref.")

    unc_all = np.vstack([d["unc"] for d in arms])
    if unc_all.size:
        m_unc, ci_unc = _mean_ci(unc_all)
        ax.plot(x[:len(m_unc)], m_unc, color=COL_UNC, ls=":", lw=1.4,
                label="drifted (uncalibrated)")
        ax.fill_between(x[:len(m_unc)], m_unc - ci_unc, m_unc + ci_unc,
                        color=COL_UNC, alpha=0.10, linewidth=0)

    for arm, color, label in (
        (fab,  COL_FAB,  "FAB"),
        (weak, COL_WEAK, "MM (moment-matched isotropic)"),
        (npr,  COL_NPR,  "WEAK (weakly informative)"),
    ):
        if not arm:
            continue
        m, ci = _mean_ci(arm["cal"])
        ax.plot(x[:len(m)], m, color=color, lw=2.0, label=label)
        ax.fill_between(x[:len(m)], m - ci, m + ci,
                        color=color, alpha=0.18, linewidth=0)

    ax.set_xlabel("deployment window  $w$")
    ax.set_ylabel(METRIC_YLABEL[metric])
    ax.set_xlim(0, L - 1)
    ax.grid(True, alpha=0.25)
    if show_legend:
        ax.legend(loc="best", fontsize=8, framealpha=0.92)


def _compute_recovery(fab, weak, npr, metric: str) -> dict[str, float]:
    """Terminal-window recovery — AGGREGATE form.

    point estimate:  r = (mean(cal) − mean(unc)) / (mean(ora) − mean(unc))
    95% CI:          1.96 × σ(cal − unc) / (√n × mean_gap)

    This averages the numerator and denominator FIRST and only then takes
    the ratio (matches the trajectory plot's visual mean). Avoids the
    per-seed-paired-ratio formulation, which artificially explodes when
    one seed has gap → 0 (ratio noise dominates) or cal < unc (recovery
    goes negative on a single seed and pulls the mean far below the
    typical-seed value). Pairing across arms still uses minimum n.
    """
    arms = [(label, arm) for label, arm in (("fab", fab), ("weak", weak), ("npr", npr)) if arm]
    if not arms:
        return {}
    n_pair = min(arm["cal"].shape[0] for _, arm in arms)
    if n_pair == 0:
        return {}
    out = {"n": int(n_pair)}
    for label, arm in arms:
        cal = arm["cal"][:n_pair, -1]
        unc = arm["unc"][:n_pair, -1]
        ora = arm["ora"][:n_pair, -1]
        mean_gap = ora.mean() - unc.mean()
        if abs(mean_gap) < 1e-6:
            out[f"{label}_rec_mean"] = float("nan")
            out[f"{label}_rec_ci"]   = 0.0
            continue
        out[f"{label}_rec_mean"] = float((cal.mean() - unc.mean()) / mean_gap)
        # CI from per-seed (cal-unc) variability, divided by constant gap.
        out[f"{label}_rec_ci"] = float(
            1.96 * (cal - unc).std(ddof=1) / (math.sqrt(n_pair) * abs(mean_gap))
        ) if n_pair > 1 else 0.0
    return out


# --------------------------------------------------------------------------
# Render.
# --------------------------------------------------------------------------

def render_grid(dataset: str, archs: tuple[str, ...], out_png: Path):
    fig, axes = plt.subplots(len(archs), 2,
                             figsize=(11.0, 3.0 * len(archs) + 1.2),
                             constrained_layout=False)
    if len(archs) == 1:
        axes = np.array([axes])

    first_handles, first_labels = None, None
    summary = []
    for row, arch in enumerate(archs):
        for col, task in enumerate(("class", "recon")):
            cfg = CONFIG.get((arch, task, dataset))
            ax = axes[row, col]
            if cfg is None:
                ax.text(0.5, 0.5, "—", ha="center", va="center",
                        transform=ax.transAxes, fontsize=18, color="0.7")
                ax.set_xticks([]); ax.set_yticks([])
                # Per-panel header retained as a small inset label so the reader
                # can still identify the (architecture, task) cell when scanning
                # the multi-panel grid; this is panel metadata, not the figure
                # title (which is provided by the LaTeX caption).
                ax.text(0.5, 1.02, f"{ARCH_TITLES[arch]} · {TASK_TITLES[task]}",
                        transform=ax.transAxes, fontsize=9, ha="center", va="bottom")
                continue
            schema = cfg.get("schema", "list")
            fab  = _load_arm(cfg["fab"],  cfg["metric"], schema)
            weak = _load_arm(cfg["weak"], cfg["metric"], schema) if "weak" in cfg else {}
            npr  = _load_arm(cfg["npr"],  cfg["metric"], schema)
            _draw_panel(ax, fab, weak, npr, cfg["metric"], show_legend=False)
            if first_handles is None:
                h, l = ax.get_legend_handles_labels()
                if h:
                    first_handles, first_labels = h, l
            # Per-panel cell label sits as a small inset above each axes (not
            # ax.set_title), so the figure caption remains the only formal title.
            ax.text(0.5, 1.02, f"{ARCH_TITLES[arch]} · {TASK_TITLES[task]}",
                    transform=ax.transAxes, fontsize=9, ha="center", va="bottom")
            rec = _compute_recovery(fab, weak, npr, cfg["metric"])
            if rec:
                # Per nature-figure SKILL.md "no occlusion" rule: per-panel
                # recovery numbers are reported in Table 2 (cross_arch_recovery)
                # rather than as in-axes text boxes that overlap descending
                # No-prior / drifted curves. Removed to keep panels clean.
                summary.append((arch, task, dataset, rec))

    # Single shared legend just under the suptitle, horizontally arranged.
    if first_handles:
        # Fixed semantic order: reference, uncalibrated baseline, then priors.
        order = []
        labels_lower = [l.lower() for l in first_labels]
        legend_keys = (
            ("trained-state", "oracle"),
            ("drifted", "uncalibrated"),
            ("fab",),
            ("mm", "moment-matched"),
            ("weak", "weakly informative"),
        )
        for keys in legend_keys:
            for i, l in enumerate(labels_lower):
                if any(key in l for key in keys) and i not in order:
                    order.append(i); break
        # Append any leftover that didn't match.
        for i in range(len(first_labels)):
            if i not in order:
                order.append(i)
        ordered_h = [first_handles[i] for i in order]
        ordered_l = [first_labels[i]  for i in order]
        fig.legend(
            ordered_h, ordered_l,
            loc="upper center", bbox_to_anchor=(0.5, 0.985),
            ncol=len(ordered_h), fontsize=9, frameon=False,
        )
        top_rect = 0.95
    else:
        top_rect = 0.99

    plt.tight_layout(rect=[0, 0, 1, top_rect])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_svg = out_png.with_suffix('.svg')
    plt.savefig(out_svg, bbox_inches="tight")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"saved {out_svg}")
    print(f"saved {out_png}")
    plt.close(fig)
    return summary


def render_recovery_bars(summaries: list, out_png: Path):
    """Companion: terminal-window recovery_ratio bars across cells, 3 arms."""
    rows = []
    for arch, task, dataset, rec in summaries:
        rows.append((
            f"{arch.upper()} · {task} · {dataset}",
            rec.get("fab_rec_mean",  np.nan), rec.get("fab_rec_ci",  0.0),
            rec.get("weak_rec_mean", np.nan), rec.get("weak_rec_ci", 0.0),
            rec.get("npr_rec_mean",  np.nan), rec.get("npr_rec_ci",  0.0),
            rec.get("n", 0),
        ))
    if not rows:
        return
    # Rank by FAB recovery (NaNs last).
    rows.sort(key=lambda r: (-r[1] if not math.isnan(r[1]) else 1e9))

    fig, ax = plt.subplots(figsize=(10.0, 0.62 * len(rows) + 1.2))
    y = np.arange(len(rows))
    fab_m  = np.array([r[1] for r in rows]);  fab_e  = np.array([r[2] for r in rows])
    weak_m = np.array([r[3] for r in rows]);  weak_e = np.array([r[4] for r in rows])
    npr_m  = np.array([r[5] for r in rows]);  npr_e  = np.array([r[6] for r in rows])

    bw = 0.27
    ax.barh(y - bw, fab_m, height=bw, color=COL_FAB, alpha=0.92,
            xerr=fab_e, capsize=3, label="FAB")
    ax.barh(y,     weak_m, height=bw, color=COL_WEAK, alpha=0.92,
            xerr=weak_e, capsize=3, label="MM (moment-matched isotropic)")
    ax.barh(y + bw, npr_m, height=bw, color=COL_NPR, alpha=0.92,
            xerr=npr_e, capsize=3, label="WEAK (weakly informative)")

    ax.axvline(1.0, color="k", ls="--", lw=0.8, alpha=0.6)
    ax.axvline(0.0, color="k", ls="-",  lw=0.6, alpha=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("terminal-window recovery ratio  $r = (\\text{cal}-\\text{drifted})/(\\text{oracle}-\\text{drifted})$")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_svg = out_png.with_suffix('.svg')
    plt.savefig(out_svg, bbox_inches="tight")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"saved {out_svg}")
    print(f"saved {out_png}")
    plt.close(fig)


def main() -> None:
    base = Path("experiments/figures")
    sums = []
    sums += render_grid("fashion", ("clem", "reck", "mrr", "pin"),
                        base / "section23_unified_recovery_fashion.png")
    sums += render_grid("mnist",   ("clem", "reck", "mrr", "pin"),
                        base / "section23_unified_recovery_mnist.png")
    render_recovery_bars(sums, base / "section23_unified_recovery_bars.png")

    # Numerical summary (3-arm where available)
    print("\n=== Cross-cell terminal-window recovery summary ===")
    print(f"{'cell':>30s}  {'FAB ±CI':>14s}  {'Weak ±CI':>14s}  {'No-prior ±CI':>14s}  {'n':>3s}")
    for arch, task, dataset, rec in sums:
        cell = f"{arch.upper()} · {task} · {dataset}"
        def _fmt(label):
            if f"{label}_rec_mean" in rec:
                return f"{rec[f'{label}_rec_mean']:+.3f} ±{rec[f'{label}_rec_ci']:.3f}"
            return f"{'—':>13s}"
        print(f"{cell:>30s}  {_fmt('fab'):>14s}  {_fmt('weak'):>14s}  "
              f"{_fmt('npr'):>14s}  {rec.get('n',0):>3d}")


if __name__ == "__main__":
    main()

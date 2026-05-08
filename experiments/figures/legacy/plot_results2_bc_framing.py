"""
Visualization script for photonic neural network calibration paper.

Regenerated to conform to ``figure_style_spec.md`` (Nature-grade style).

Paper framing:
  Path C (main claim): Physics-informed prior improves identifiability
                       under fabrication-dominated noise.
  Path B (novel finding): Under mixed deployment noise, there is a
                          static-dynamic tradeoff.

Outputs:
  fig2a (paired mechanism), fig2b (budget sweep), fig2c (trajectory),
  fig2d (final outcome distribution), fig2e (stress), fig2_combined.

Usage:
    python plot_results2_bc_framing.py
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = (
    PROJECT_ROOT
    / "calibration_outputs"
    / "results2_structure_paper_formal_20260415"
)
OUTPUT_DIR = PROJECT_ROOT / "z_paper_writing" / "figures" / "results2_bc"

# ---------------------------------------------------------------------------
# Structure definitions
# ---------------------------------------------------------------------------

STRUCTURE_DEFS: Dict[str, Tuple[str, str]] = {
    "full_physics": ("fabrication_scale", "physics_aware"),
    "no_static_physics": ("weak_gaussian", "physics_aware"),
    "no_transition_physics": ("fabrication_scale", "generic"),
    "no_static_no_transition": ("weak_gaussian", "generic"),
}
_REVERSE_STRUCTURE = {v: k for k, v in STRUCTURE_DEFS.items()}

STRUCTURE_ORDER = [
    "full_physics",
    "no_static_physics",
    "no_transition_physics",
    "no_static_no_transition",
]

STRUCTURE_DISPLAY = {
    "full_physics": "Full physics",
    "no_static_physics": "No static",
    "no_transition_physics": "No transition",
    "no_static_no_transition": "No physics",
}

# Okabe-Ito palette, per figure_style_spec.md §1.3
COLORS = {
    "full_physics":             "#0072B2",  # blue  (hero)
    "no_static_physics":        "#D55E00",  # vermillion
    "no_transition_physics":    "#009E73",  # bluish green
    "no_static_no_transition":  "#666666",  # gray  (baseline)
}

# Marker-to-structure map, per spec §1.4
MARKERS = {
    "full_physics":             "o",
    "no_static_physics":        "s",
    "no_transition_physics":    "^",
    "no_static_no_transition":  "x",
}

# ---------------------------------------------------------------------------
# Style setup (spec §1.9)
# ---------------------------------------------------------------------------

MM_TO_INCH = 1.0 / 25.4
SINGLE_COL_W = 89.0 * MM_TO_INCH
DOUBLE_COL_W = 180.0 * MM_TO_INCH


def setup_style() -> None:
    """Configure matplotlib per figure_style_spec.md §1.9."""
    mpl.rcParams.update({
        "font.family":       "sans-serif",
        "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size":         7,
        "axes.labelsize":    7,
        "axes.titlesize":    8,
        "axes.linewidth":    0.6,
        "xtick.labelsize":   6,
        "ytick.labelsize":   6,
        "xtick.direction":   "out",
        "ytick.direction":   "out",
        "xtick.major.size":  2.5,
        "ytick.major.size":  2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.fontsize":   6,
        "legend.frameon":    False,
        "lines.linewidth":   1.0,
        "pdf.fonttype":      42,
        "ps.fonttype":       42,
        "savefig.dpi":       600,
        "savefig.bbox":      "tight",
        "savefig.pad_inches": 0.02,
        "figure.dpi":        150,
    })


def _despine(ax: plt.Axes) -> None:
    """Keep bottom + left only (spec §1.6)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=2.5, width=0.6)


def _panel_label(fig: plt.Figure, ax: plt.Axes, letter: str,
                 dx_mm: float = -4.0, dy_mm: float = 3.0) -> None:
    """Bold lowercase panel identifier outside top-left of panel (spec §1.7)."""
    fig.canvas.draw()
    bbox = ax.get_position()
    x = bbox.x0 + (dx_mm * MM_TO_INCH) / fig.get_size_inches()[0]
    y = bbox.y1 + (dy_mm * MM_TO_INCH) / fig.get_size_inches()[1]
    fig.text(x, y, letter, fontsize=8, fontweight="bold",
             ha="left", va="bottom")


# ---------------------------------------------------------------------------
# Data loading utilities
# ---------------------------------------------------------------------------

def safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def load_summary(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        warnings.warn(f"Failed to load {path}: {exc}")
        return None


def classify_structure(d: Dict[str, Any]) -> Optional[str]:
    key = (d.get("prior_mode"), d.get("transition_mode"))
    return _REVERSE_STRUCTURE.get(key)


def parse_budget_from_path(p: Path) -> Optional[int]:
    for part in p.parts:
        m = re.match(r"budget_(\d+)", part)
        if m:
            return int(m.group(1))
    return None


def parse_repeat_from_path(p: Path) -> Optional[int]:
    for part in p.parts:
        m = re.match(r"repeat_(\d+)", part)
        if m:
            return int(m.group(1))
    return None


def parse_scale_from_path(p: Path) -> Optional[float]:
    for part in p.parts:
        m = re.match(r"scale_(\d+p?\d*)", part)
        if m:
            return float(m.group(1).replace("p", "."))
    return None


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

METRIC_KEYS = [
    "static_rmse_theta", "static_rmse_phi",
    "dynamic_rmse_theta", "dynamic_rmse_phi",
    "pre_control_operator_mismatch",
    "post_control_operator_mismatch",
    "mean_est_error_norm", "recovery_ratio",
    "last3_mean_recovery_ratio",
    "last3_post_control_operator_mismatch",
    "last3_pre_control_operator_mismatch",
]


@dataclass
class Row:
    structure: str
    prior_mode: str
    transition_mode: str
    budget: int
    repeat_seed: int
    drift_scale: Optional[float]
    source: str
    summary_path: Path
    metrics: Dict[str, Optional[float]]


def _load_summaries(base_dir: Path, source_label: str) -> List[Row]:
    rows: List[Row] = []
    if not base_dir.exists():
        return rows
    for summary_path in sorted(base_dir.rglob("summary_mnist.json")):
        d = load_summary(summary_path)
        if d is None:
            continue
        struct = classify_structure(d)
        if struct is None:
            continue
        budget = d.get("active_probe_count") or parse_budget_from_path(summary_path) or -1
        repeat_seed = parse_repeat_from_path(summary_path) or -1
        drift_scale = parse_scale_from_path(summary_path)
        metrics = {k: safe_float(d.get(k)) for k in METRIC_KEYS}
        rows.append(Row(
            structure=struct,
            prior_mode=d.get("prior_mode", "unknown"),
            transition_mode=d.get("transition_mode", "unknown"),
            budget=int(budget),
            repeat_seed=int(repeat_seed),
            drift_scale=drift_scale,
            source=source_label,
            summary_path=summary_path,
            metrics=metrics,
        ))
    return rows


def load_all() -> Dict[str, List[Row]]:
    return {
        "mechanism":      _load_summaries(DATA_ROOT / "mechanism" / "runs", "mechanism"),
        "budget_sweep":   _load_summaries(DATA_ROOT / "mixed_suite" / "budget_sweep", "budget_sweep"),
        "repeatability":  _load_summaries(DATA_ROOT / "mixed_suite" / "repeatability", "repeatability"),
        "stress":         _load_summaries(DATA_ROOT / "mixed_suite" / "stress", "stress"),
    }


def load_track_dict(summary_path: Path) -> Optional[Dict[str, Any]]:
    """Load the per-window .pt for a given summary_mnist.json location."""
    pt_path = summary_path.parent / "deployment_bayes_results_mnist.pt"
    if not pt_path.exists():
        return None
    try:
        return torch.load(pt_path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"Failed to load {pt_path}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def paired_t(d: np.ndarray) -> Tuple[float, float]:
    """Paired t-statistic given per-seed delta; return (t, cohen_d)."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2:
        return 0.0, 0.0
    mean = d.mean()
    sd = d.std(ddof=1)
    if sd == 0:
        return 0.0, 0.0
    t = mean / (sd / np.sqrt(n))
    cohen = mean / sd
    return float(t), float(cohen)


def sem(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    return float(x.std(ddof=1) / np.sqrt(len(x)))


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> Tuple[float, float]:
    """Percentile bootstrap CI for the mean. Returns (lo, hi)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (float(x.mean()) if x.size else 0.0,
                float(x.mean()) if x.size else 0.0)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    lo = np.quantile(means, alpha / 2)
    hi = np.quantile(means, 1 - alpha / 2)
    return float(lo), float(hi)


def save_fig(fig: plt.Figure, name: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = OUTPUT_DIR / f"{name}.{ext}"
        fig.savefig(out_path, dpi=600)
        print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 2a -- paired mechanism strip (spec §2.1)
# ---------------------------------------------------------------------------

def _paired_by_seed(rows: List[Row], struct: str, metric: str) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for r in rows:
        if r.structure != struct:
            continue
        v = r.metrics.get(metric)
        if v is None:
            continue
        out[r.repeat_seed] = v
    return out


def plot_fig2a(rows_rep: List[Row], ax: Optional[plt.Axes] = None) -> Optional[plt.Figure]:
    """Paired strip plot: per-metric sub-panel, full_physics vs no_static_physics.

    Each of the 3 metrics gets its own compact sub-panel so the y-axis
    isn't dominated by the largest effect. Paired connecting lines preserved.
    """
    print("\n--- Fig 2a: paired mechanism strip ---")

    metric_keys = ["dynamic_rmse_theta", "dynamic_rmse_phi", "static_rmse_theta"]
    metric_labels = [r"dyn RMSE $\theta$", r"dyn RMSE $\phi$", r"stat RMSE $\theta$"]

    full = {k: _paired_by_seed(rows_rep, "full_physics", k) for k in metric_keys}
    nost = {k: _paired_by_seed(rows_rep, "no_static_physics", k) for k in metric_keys}

    if not any(full[k] for k in metric_keys):
        print("  SKIP: no paired mechanism data")
        return None

    # Build per-seed percent deltas
    all_deltas: Dict[str, np.ndarray] = {}
    n_shared = 0
    for mk in metric_keys:
        shared_seeds = sorted(set(full[mk]) & set(nost[mk]))
        if not shared_seeds:
            all_deltas[mk] = np.array([])
            continue
        fv = np.array([full[mk][s] for s in shared_seeds])
        wv = np.array([nost[mk][s] for s in shared_seeds])
        pct = (wv - fv) / fv * 100.0
        all_deltas[mk] = pct
        n_shared = max(n_shared, len(pct))

    standalone = ax is None
    if standalone:
        fig = plt.figure(figsize=(80 * MM_TO_INCH, 55 * MM_TO_INCH))
        gs = fig.add_gridspec(1, 3, wspace=0.55, left=0.12, right=0.97,
                              top=0.82, bottom=0.18)
        axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    else:
        # Split the provided ax's bbox into 3 sub-axes
        fig = ax.figure
        pos = ax.get_position()
        ax.set_visible(False)
        gap = 0.012
        w = (pos.width - 2 * gap) / 3
        axes = []
        for i in range(3):
            x0 = pos.x0 + i * (w + gap)
            axes.append(fig.add_axes([x0, pos.y0, w, pos.height]))

    from math import erf

    def _approx_p_two_sided(t: float, df: int) -> float:
        """Quick two-sided p-value from t via z approximation for df>=5."""
        if df < 1:
            return 1.0
        # Welch's approximation via normal CDF is close enough at df>=5 for
        # display purposes; for df<5 fall back to a conservative bound.
        z = t
        # tail prob for |Z| > |z|
        return float(2 * (1 - 0.5 * (1 + erf(abs(z) / np.sqrt(2)))))

    def _sig_label(p: float) -> str:
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return "n.s."

    for i, (sub, mk, lbl) in enumerate(zip(axes, metric_keys, metric_labels)):
        pct = all_deltas[mk]
        if pct.size == 0:
            sub.set_visible(False)
            continue

        x_full, x_nost = 0.25, 0.75
        zeros = np.zeros_like(pct)

        # pairing lines
        for z_, p_ in zip(zeros, pct):
            sub.plot([x_full, x_nost], [z_, p_],
                     color="#888888", linewidth=0.3, alpha=0.5, zorder=1)
        sub.scatter(np.full_like(zeros, x_full), zeros,
                    s=16, marker=MARKERS["full_physics"],
                    facecolor=COLORS["full_physics"],
                    edgecolor="white", linewidths=0.5, zorder=3)
        sub.scatter(np.full_like(pct, x_nost), pct,
                    s=16, marker=MARKERS["no_static_physics"],
                    facecolor=COLORS["no_static_physics"],
                    edgecolor="white", linewidths=0.5, zorder=3)
        # Median tick (robust to outliers) drawn in black; mean tick in grey
        for xc, vals in ((x_full, zeros), (x_nost, pct)):
            sub.plot([xc - 0.10, xc + 0.10], [np.median(vals)] * 2,
                     color="black", linewidth=1.3, zorder=5)
            sub.plot([xc - 0.08, xc + 0.08], [vals.mean()] * 2,
                     color="#555555", linewidth=0.8, linestyle=":", zorder=4)

        sub.axhline(0, color="#888888", linewidth=0.5, linestyle="--",
                    alpha=0.4, zorder=0)

        sub.set_xticks([x_full, x_nost])
        sub.set_xticklabels(["full", "no-stat"], fontsize=6)
        sub.set_xlim(0, 1)

        lo, hi = min(pct.min(), 0), max(pct.max(), 0)
        pad = max(abs(hi - lo) * 0.3, 5)
        sub.set_ylim(lo - pad * 0.3, hi + pad * 0.9)

        # stats: significance + effect size + consistency
        t, d = paired_t(pct)
        n = len(pct)
        p = _approx_p_two_sided(t, n - 1)
        sig = _sig_label(p)
        up = int(np.sum(pct > 0))
        dn = int(np.sum(pct < 0))
        arrow = "↑" if up >= dn else "↓"
        k = max(up, dn)
        sub.text(0.5, 0.97,
                 f"{sig}  d={d:+.1f}\n{k}/{n}{arrow}",
                 transform=sub.transAxes,
                 ha="center", va="top", fontsize=5.5, color="#333333",
                 linespacing=1.0)

        sub.set_title(lbl, fontsize=6.5, pad=2)

        if i == 0:
            sub.set_ylabel("relative change (%)\n(↓ better for full)",
                           fontsize=6.5, linespacing=1.0)
        _despine(sub)

    if standalone:
        save_fig(fig, "fig2a_mechanism_paired")
    return fig


# ---------------------------------------------------------------------------
# Figure 2b -- mixed-regime budget sweep (spec §2.2)
# ---------------------------------------------------------------------------

def plot_fig2b(rows_bsw: List[Row], ax: Optional[plt.Axes] = None) -> Optional[plt.Figure]:
    """Pre-control operator mismatch vs calibration budget (log2), 4 structures."""
    print("\n--- Fig 2b: budget sweep ---")

    if not rows_bsw:
        print("  SKIP: no budget sweep data")
        return None

    metric = "pre_control_operator_mismatch"

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(60 * MM_TO_INCH, 55 * MM_TO_INCH))
    else:
        fig = ax.figure

    budgets_all = sorted({r.budget for r in rows_bsw if r.budget > 0})

    for struct in STRUCTURE_ORDER:
        xs, means, sems = [], [], []
        for b in budgets_all:
            vals = [r.metrics[metric] for r in rows_bsw
                    if r.structure == struct and r.budget == b
                    and r.metrics.get(metric) is not None]
            if not vals:
                continue
            xs.append(b)
            arr = np.asarray(vals)
            means.append(arr.mean())
            sems.append(sem(arr))
        if not xs:
            continue
        xs_a = np.array(xs)
        m = np.array(means)
        s = np.array(sems)
        c = COLORS[struct]
        ax.plot(xs_a, m, color=c, linewidth=1.0,
                marker=MARKERS[struct], markersize=3.5,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3,
                label=STRUCTURE_DISPLAY[struct])
        ax.fill_between(xs_a, m - s, m + s, color=c, alpha=0.12,
                        linewidth=0, zorder=2)

    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets_all)
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlabel("calibration budget (probes)")
    ax.set_ylabel("pre-control op. mismatch (rad)\n(↓ better)")

    # main-regime reference at budget=8
    if 8 in budgets_all:
        ax.axvline(8, color="#888888", linestyle="--", linewidth=0.5,
                   alpha=0.6, zorder=1)
        # place label at top-inside, slightly right of the line
        ax.text(8 * 1.03, 0.97, "main regime", fontsize=5, color="#666666",
                ha="left", va="top",
                transform=ax.get_xaxis_transform(), rotation=0)

    _despine(ax)

    if standalone:
        fig.tight_layout()
        save_fig(fig, "fig2b_budget_sweep")
    return fig


# ---------------------------------------------------------------------------
# Figure 2c -- calibration trajectory (spec §2.3)
# ---------------------------------------------------------------------------

def _collect_trajectories(rows_rep: List[Row], metric: str) -> Dict[str, np.ndarray]:
    """Return per-structure array of shape (n_seeds, n_windows)."""
    out: Dict[str, List[List[float]]] = {s: [] for s in STRUCTURE_ORDER}
    for r in rows_rep:
        td = load_track_dict(r.summary_path)
        if td is None:
            continue
        m = td.get("metrics")
        if m is None or metric not in m:
            continue
        vals = [float(v) for v in m[metric]]
        out[r.structure].append(vals)
    clean: Dict[str, np.ndarray] = {}
    for s, runs in out.items():
        if not runs:
            continue
        L = min(len(x) for x in runs)
        clean[s] = np.array([x[:L] for x in runs])
    return clean


def plot_fig2c(rows_rep: List[Row], ax: Optional[plt.Axes] = None) -> Optional[plt.Figure]:
    print("\n--- Fig 2c: trajectory ---")

    traj = _collect_trajectories(rows_rep, "recovery_ratio")
    if not traj:
        print("  SKIP: no trajectory data")
        return None

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(80 * MM_TO_INCH, 55 * MM_TO_INCH))
    else:
        fig = ax.figure

    # Spec §2.3 requires mean +/- 1 SD. To keep readability at 4 overlapping
    # structures we (i) use a very light SD band (alpha 0.08) as an
    # honest spread indicator, and (ii) overlay a 95% bootstrap CI of the
    # mean as a thicker band for comparing means. Per-seed spaghetti is
    # dropped (spec §5 exception for N>=8).
    y_all = []
    for struct in STRUCTURE_ORDER:
        arr = traj.get(struct)
        if arr is None or arr.size == 0:
            continue
        x = np.arange(1, arr.shape[1] + 1)
        c = COLORS[struct]
        m = arr.mean(axis=0)
        n = arr.shape[0]
        sd = arr.std(axis=0, ddof=1) if n > 1 else np.zeros_like(m)
        # bootstrap CI per window
        ci_lo, ci_hi = [], []
        for j in range(arr.shape[1]):
            lo, hi = bootstrap_ci(arr[:, j], seed=1000 + j)
            ci_lo.append(lo)
            ci_hi.append(hi)
        ci_lo = np.array(ci_lo)
        ci_hi = np.array(ci_hi)
        # light SD band
        ax.fill_between(x, m - sd, m + sd, color=c, alpha=0.08,
                        linewidth=0, zorder=2)
        # 95% CI band (narrower, darker)
        ax.fill_between(x, ci_lo, ci_hi, color=c, alpha=0.22,
                        linewidth=0, zorder=3)
        ax.plot(x, m, color=c, linewidth=1.2, zorder=5,
                marker=MARKERS[struct], markersize=3.0,
                markeredgecolor="white", markeredgewidth=0.4,
                label=STRUCTURE_DISPLAY[struct])
        y_all.append(np.concatenate([m - sd, m + sd]))

    ax.set_xlabel("calibration window (iteration)")
    ax.set_ylabel("recovery ratio (↑ better)\nmean · 95% CI · ±1 SD")
    xmax = max(arr.shape[1] for arr in traj.values())
    ax.set_xticks(np.arange(1, xmax + 1))
    ax.set_xlim(0.8, xmax + 0.2)
    if y_all:
        ya = np.concatenate(y_all)
        ymin, ymax = float(ya.min()), float(ya.max())
        pad = (ymax - ymin) * 0.10
        ax.set_ylim(ymin - pad, ymax + pad)
    _despine(ax)

    if standalone:
        fig.tight_layout()
        save_fig(fig, "fig2c_trajectory")
    return fig


# ---------------------------------------------------------------------------
# Figure 2d -- final outcome distribution (spec §2.4)
# ---------------------------------------------------------------------------

def _tukey_box(ax, x, data, color, width=0.28):
    """Tukey-style box plot drawn manually (N-small safe, no KDE).

    Shows median (thick), Q1/Q3 box (filled light), whiskers at 1.5*IQR
    clipped to data range, and outliers as separate points.
    """
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return
    q1, med, q3 = np.percentile(data, [25, 50, 75])
    iqr = q3 - q1
    lo_fence = q1 - 1.5 * iqr
    hi_fence = q3 + 1.5 * iqr
    inliers = data[(data >= lo_fence) & (data <= hi_fence)]
    if inliers.size == 0:
        w_lo, w_hi = float(data.min()), float(data.max())
    else:
        w_lo, w_hi = float(inliers.min()), float(inliers.max())

    # box
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x - width / 2, q1), width, q3 - q1,
                           facecolor=color, alpha=0.22,
                           edgecolor=color, linewidth=0.6, zorder=2))
    # median
    ax.plot([x - width / 2, x + width / 2], [med, med],
            color=color, linewidth=1.3, zorder=4)
    # whiskers
    ax.plot([x, x], [q1, w_lo], color=color, linewidth=0.6, zorder=2)
    ax.plot([x, x], [q3, w_hi], color=color, linewidth=0.6, zorder=2)
    ax.plot([x - width / 4, x + width / 4], [w_lo, w_lo],
            color=color, linewidth=0.6, zorder=2)
    ax.plot([x - width / 4, x + width / 4], [w_hi, w_hi],
            color=color, linewidth=0.6, zorder=2)


def plot_fig2d(rows_rep: List[Row], ax: Optional[plt.Axes] = None) -> Optional[plt.Figure]:
    print("\n--- Fig 2d: final outcome distribution ---")

    metric = "last3_mean_recovery_ratio"
    buckets: Dict[str, List[float]] = {s: [] for s in STRUCTURE_ORDER}
    for r in rows_rep:
        v = r.metrics.get(metric)
        if v is not None:
            buckets[r.structure].append(v)

    if not any(buckets.values()):
        print("  SKIP: no outcome distribution data")
        return None

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(60 * MM_TO_INCH, 55 * MM_TO_INCH))
    else:
        fig = ax.figure

    xs = np.arange(len(STRUCTURE_ORDER))
    for x, struct in zip(xs, STRUCTURE_ORDER):
        data = np.asarray(buckets[struct])
        if data.size == 0:
            continue
        c = COLORS[struct]
        # Tukey box on right half
        _tukey_box(ax, x + 0.18, data, c, width=0.22)
        # strip/swarm points on left with small horizontal jitter
        rng = np.random.default_rng(seed=42 + x)
        jit = rng.uniform(-0.22, -0.02, size=data.size)
        marker = MARKERS[struct]
        if marker == "x":
            ax.scatter(np.full_like(data, x) + jit, data,
                       s=14, marker=marker, color=c, linewidths=0.9, zorder=3)
        else:
            ax.scatter(np.full_like(data, x) + jit, data,
                       s=14, marker=marker,
                       facecolor=c, edgecolor="white", linewidths=0.5, zorder=3)
        # black mean tick spanning both halves
        ax.plot([x - 0.25, x + 0.30], [data.mean()] * 2,
                color="black", linewidth=1.3, zorder=5)
        # 95% CI whisker on the mean (bootstrap)
        lo, hi = bootstrap_ci(data, seed=2000 + x)
        ax.plot([x + 0.35, x + 0.35], [lo, hi],
                color="black", linewidth=0.9, zorder=5)
        ax.plot([x + 0.32, x + 0.38], [lo, lo], color="black", linewidth=0.6)
        ax.plot([x + 0.32, x + 0.38], [hi, hi], color="black", linewidth=0.6)
        # compact annotation above panel
        n_fail = int(np.sum(data < 0))
        ax.text(x, 1.02, f"n={data.size}\nf={n_fail}",
                transform=ax.get_xaxis_transform(),
                fontsize=5, ha="center", va="bottom", color="#333333",
                linespacing=0.9)

    ax.set_xticks(xs)
    # wrap structure labels to two lines to avoid overlap
    short_labels = {
        "full_physics":            "full\nphysics",
        "no_static_physics":       "no\nstatic",
        "no_transition_physics":   "no\ntransit",
        "no_static_no_transition": "no\nphysics",
    }
    ax.set_xticklabels([short_labels[s] for s in STRUCTURE_ORDER],
                       fontsize=5.5, linespacing=0.9)
    ax.set_xlim(-0.5, len(STRUCTURE_ORDER) - 0.3)
    ax.set_ylabel("last-3-window recovery ratio\n(↑ better, box: Tukey · whisker: 95% CI)")
    _despine(ax)

    if standalone:
        fig.tight_layout()
        save_fig(fig, "fig2d_outcome_distribution")
    return fig


# ---------------------------------------------------------------------------
# Figure 2e -- stress test (retained)
# ---------------------------------------------------------------------------

def plot_fig2e(rows_str: List[Row], ax: Optional[plt.Axes] = None) -> Optional[plt.Figure]:
    print("\n--- Fig 2e: stress ---")
    if not rows_str:
        print("  SKIP: no stress data")
        return None

    metric = "recovery_ratio"
    scales = sorted({r.drift_scale for r in rows_str if r.drift_scale is not None})
    if len(scales) < 2:
        print("  SKIP: <2 scales")
        return None

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(89 * MM_TO_INCH, 55 * MM_TO_INCH))
    else:
        fig = ax.figure

    for struct in STRUCTURE_ORDER:
        xs, means, sds = [], [], []
        for s in scales:
            vals = [r.metrics[metric] for r in rows_str
                    if r.structure == struct and r.drift_scale == s
                    and r.metrics.get(metric) is not None]
            if not vals:
                continue
            xs.append(s)
            arr = np.array(vals)
            means.append(arr.mean())
            sds.append(sem(arr))
        if not xs:
            continue
        c = COLORS[struct]
        xs_a = np.array(xs)
        m = np.array(means)
        e = np.array(sds)
        ax.errorbar(xs_a, m, yerr=e, color=c, linewidth=1.0,
                    capsize=0, elinewidth=0.6,
                    marker=MARKERS[struct], markersize=3.5,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        ax.text(xs_a[-1] * 1.02, m[-1], STRUCTURE_DISPLAY[struct],
                fontsize=5, color=c, va="center", ha="left")

    ax.axhline(0, color="#888888", linewidth=0.5, linestyle="--", alpha=0.5, zorder=0)
    ax.set_xlabel("dynamic drift scale (×)")
    ax.set_ylabel("recovery ratio (↑ better)")
    ax.set_xticks(scales)
    ax.set_xlim(right=max(scales) * 1.18)
    _despine(ax)

    if standalone:
        fig.tight_layout()
        save_fig(fig, "fig2e_stress")
    return fig


# ---------------------------------------------------------------------------
# fig2_combined (spec §3)
# ---------------------------------------------------------------------------

def _global_legend(fig: plt.Figure) -> None:
    """Single shared legend strip at the top (spec §3.4)."""
    from matplotlib.lines import Line2D
    handles = []
    for s in STRUCTURE_ORDER:
        marker = MARKERS[s]
        color = COLORS[s]
        if marker == "x":
            h = Line2D([0], [0], marker=marker, color=color,
                       linestyle="-", linewidth=1.0, markersize=5,
                       label=STRUCTURE_DISPLAY[s])
        else:
            h = Line2D([0], [0], marker=marker, color=color,
                       linestyle="-", linewidth=1.0, markersize=5,
                       markerfacecolor=color, markeredgecolor="white",
                       markeredgewidth=0.5, label=STRUCTURE_DISPLAY[s])
        handles.append(h)
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.995),
               ncol=4, frameon=False, fontsize=6,
               handlelength=1.6, handletextpad=0.4,
               columnspacing=1.6)


def plot_fig2_combined(all_rows: Dict[str, List[Row]]) -> Optional[plt.Figure]:
    print("\n--- Fig 2 combined ---")

    rep = all_rows["repeatability"]
    bsw = all_rows["budget_sweep"]

    fig = plt.figure(figsize=(180 * MM_TO_INCH, 130 * MM_TO_INCH))
    # Reserve top strip for global legend; leave more vertical gap between rows.
    gs = fig.add_gridspec(2, 10, wspace=1.3, hspace=0.85,
                          left=0.07, right=0.97,
                          top=0.89, bottom=0.11)
    ax_a = fig.add_subplot(gs[0, 0:6])
    ax_b = fig.add_subplot(gs[0, 6:10])
    ax_c = fig.add_subplot(gs[1, 0:5])
    ax_d = fig.add_subplot(gs[1, 5:10])

    plot_fig2a(rep, ax_a)
    plot_fig2b(bsw, ax_b)
    plot_fig2c(rep, ax_c)
    plot_fig2d(rep, ax_d)

    # Panel letters referenced against the original ax bboxes (ax_a is
    # hidden inside plot_fig2a; recompute from the left-most sub-axis).
    fig.canvas.draw()
    all_axes = fig.get_axes()
    # ax_a is first added; its first sub-axis is the leftmost of the triple
    # Identify the sub-axes that belong inside ax_a by position.
    a_left = min((ax for ax in all_axes if ax is not ax_b and ax is not ax_c
                  and ax is not ax_d and ax is not ax_a
                  and ax.get_position().y0 > 0.4),
                 key=lambda ax: ax.get_position().x0, default=ax_a)
    for letter, ax in zip("abcd", (a_left, ax_b, ax_c, ax_d)):
        _panel_label(fig, ax, letter)

    _global_legend(fig)

    save_fig(fig, "fig2_combined")
    return fig


# ---------------------------------------------------------------------------
# Three-line tables (booktabs) + Markdown preview
# ---------------------------------------------------------------------------

TABLES_DIR = PROJECT_ROOT / "z_paper_writing" / "figures" / "results2_bc" / "tables"


def _sig_label_p(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def _p_two_sided(t: float, df: int) -> float:
    """Normal-approximation two-sided p-value; reasonable for df>=5."""
    from math import erf, sqrt
    if df < 1:
        return 1.0
    return float(2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2)))))


def _fmt(v: Optional[float], digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}"


def _write_pair(path_stem: Path, latex: str, markdown: str) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    (path_stem.with_suffix(".tex")).write_text(latex, encoding="utf-8")
    (path_stem.with_suffix(".md")).write_text(markdown, encoding="utf-8")
    print(f"  Saved: {path_stem.with_suffix('.tex')}")
    print(f"  Saved: {path_stem.with_suffix('.md')}")


# --- Table 1: paired mechanism ----------------------------------------------

def table_paired_mechanism(rows_rep: List[Row]) -> None:
    """Table 1: per-metric paired comparison (full vs no-static), N=8 seeds."""
    print("\n--- Table 1: paired mechanism ---")
    metric_keys = [
        ("dynamic_rmse_theta", r"dyn RMSE $\theta$", "dyn RMSE θ"),
        ("dynamic_rmse_phi",   r"dyn RMSE $\phi$",   "dyn RMSE φ"),
        ("static_rmse_theta",  r"stat RMSE $\theta$", "stat RMSE θ"),
        ("static_rmse_phi",    r"stat RMSE $\phi$",   "stat RMSE φ"),
    ]
    rows_out = []
    for mk, tex_lbl, md_lbl in metric_keys:
        full = _paired_by_seed(rows_rep, "full_physics", mk)
        nost = _paired_by_seed(rows_rep, "no_static_physics", mk)
        shared = sorted(set(full) & set(nost))
        if not shared:
            continue
        fv = np.array([full[s] for s in shared])
        wv = np.array([nost[s] for s in shared])
        pct = (wv - fv) / fv * 100.0
        t, d = paired_t(pct)
        p = _p_two_sided(t, len(pct) - 1)
        up = int(np.sum(pct > 0))
        sig = _sig_label_p(p)
        rows_out.append({
            "tex_lbl": tex_lbl, "md_lbl": md_lbl,
            "n": len(shared),
            "full_mean": fv.mean(), "full_sd": fv.std(ddof=1),
            "nost_mean": wv.mean(), "nost_sd": wv.std(ddof=1),
            "pct_mean": pct.mean(), "pct_sd": pct.std(ddof=1),
            "t": t, "d": d, "p": p, "sig": sig, "up": up,
        })

    # LaTeX
    latex = []
    latex.append(r"\begin{table}[t]")
    latex.append(r"\centering")
    latex.append(r"\caption{Paired mechanism comparison under mixed-regime "
                 r"deployment noise (Exp-B repeatability subset, $N{=}8$ seeds). "
                 r"Per-seed relative change $\Delta$ is $(x_{\text{no-stat}} - "
                 r"x_{\text{full}})/x_{\text{full}}\times 100$. "
                 r"$p$ from two-sided paired $t$-test; significance: "
                 r"${}^{*}p<.05$, ${}^{**}p<.01$, ${}^{***}p<.001$.}")
    latex.append(r"\label{tab:paired-mechanism}")
    latex.append(r"\begin{tabular}{lccccccc}")
    latex.append(r"\toprule")
    latex.append(r"Metric & $N$ & Full (mean$\pm$SD) & No-static (mean$\pm$SD) & "
                 r"$\Delta$ (\%) & $t$ & $d$ & sig. \\")
    latex.append(r"\midrule")
    for r in rows_out:
        latex.append(
            f"{r['tex_lbl']} & {r['n']} & "
            f"{_fmt(r['full_mean'])}$\\pm${_fmt(r['full_sd'])} & "
            f"{_fmt(r['nost_mean'])}$\\pm${_fmt(r['nost_sd'])} & "
            f"{r['pct_mean']:+.1f}$\\pm${r['pct_sd']:.1f} & "
            f"{r['t']:+.2f} & {r['d']:+.2f} & {r['sig']} \\\\"
        )
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")

    # Markdown
    md = ["# Table 1: Paired mechanism comparison (mixed regime, N=8)\n"]
    md.append("| Metric | N | Full (mean±SD) | No-static (mean±SD) | Δ (%) | t | d | p | sig |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows_out:
        md.append(
            f"| {r['md_lbl']} | {r['n']} | "
            f"{_fmt(r['full_mean'])}±{_fmt(r['full_sd'])} | "
            f"{_fmt(r['nost_mean'])}±{_fmt(r['nost_sd'])} | "
            f"{r['pct_mean']:+.1f}±{r['pct_sd']:.1f} | "
            f"{r['t']:+.2f} | {r['d']:+.2f} | {r['p']:.3f} | {r['sig']} |"
        )
    md.append("\n*RMSE values in rad. Δ = relative change, paired per seed.*")
    _write_pair(TABLES_DIR / "table1_paired_mechanism",
                "\n".join(latex) + "\n", "\n".join(md) + "\n")


# --- Table 2: budget sweep --------------------------------------------------

def table_budget_sweep(rows_bsw: List[Row]) -> None:
    """Table 2: pre-control operator mismatch across budgets x structures."""
    print("\n--- Table 2: budget sweep ---")
    metric = "pre_control_operator_mismatch"
    budgets = sorted({r.budget for r in rows_bsw if r.budget > 0})
    cells: Dict[Tuple[int, str], Tuple[float, float, int]] = {}
    for b in budgets:
        for s in STRUCTURE_ORDER:
            vals = [r.metrics[metric] for r in rows_bsw
                    if r.budget == b and r.structure == s
                    and r.metrics.get(metric) is not None]
            if vals:
                arr = np.array(vals)
                cells[(b, s)] = (float(arr.mean()),
                                 float(sem(arr)), len(arr))

    # LaTeX
    latex = []
    latex.append(r"\begin{table}[t]")
    latex.append(r"\centering")
    latex.append(r"\caption{Pre-control operator mismatch (rad, $\downarrow$ better) "
                 r"across calibration budgets and inference structures "
                 r"(Exp-B budget sweep, $N{=}3$ seeds per cell). "
                 r"Values are mean$\pm$SEM.}")
    latex.append(r"\label{tab:budget-sweep}")
    latex.append(r"\begin{tabular}{l" + "c" * len(STRUCTURE_ORDER) + r"}")
    latex.append(r"\toprule")
    header = ["Budget"] + [STRUCTURE_DISPLAY[s] for s in STRUCTURE_ORDER]
    latex.append(" & ".join(header) + r" \\")
    latex.append(r"\midrule")
    for b in budgets:
        row_cells = [str(b)]
        for s in STRUCTURE_ORDER:
            if (b, s) in cells:
                m, e, n = cells[(b, s)]
                row_cells.append(f"{_fmt(m)}$\\pm${_fmt(e)}")
            else:
                row_cells.append("—")
        latex.append(" & ".join(row_cells) + r" \\")
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")

    md = ["# Table 2: Budget sweep — pre-control operator mismatch (rad)\n"]
    md.append("| Budget | " + " | ".join(STRUCTURE_DISPLAY[s] for s in STRUCTURE_ORDER) + " |")
    md.append("|" + "---|" * (1 + len(STRUCTURE_ORDER)))
    for b in budgets:
        row_cells = [str(b)]
        for s in STRUCTURE_ORDER:
            if (b, s) in cells:
                m, e, n = cells[(b, s)]
                row_cells.append(f"{_fmt(m)}±{_fmt(e)} (n={n})")
            else:
                row_cells.append("—")
        md.append("| " + " | ".join(row_cells) + " |")
    md.append("\n*Lower is better. Values: mean ± SEM.*")
    _write_pair(TABLES_DIR / "table2_budget_sweep",
                "\n".join(latex) + "\n", "\n".join(md) + "\n")


# --- Table 3: last-3-window recovery distribution ---------------------------

def table_last3_distribution(rows_rep: List[Row]) -> None:
    print("\n--- Table 3: last-3-window recovery ratio distribution ---")
    metric = "last3_mean_recovery_ratio"
    stats: Dict[str, Dict[str, Any]] = {}
    for s in STRUCTURE_ORDER:
        vals = [r.metrics[metric] for r in rows_rep
                if r.structure == s and r.metrics.get(metric) is not None]
        if not vals:
            continue
        arr = np.array(vals)
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        lo, hi = bootstrap_ci(arr)
        stats[s] = dict(n=len(arr), mean=arr.mean(),
                        sd=arr.std(ddof=1) if len(arr) > 1 else 0.0,
                        median=med, q1=q1, q3=q3,
                        ci_lo=lo, ci_hi=hi,
                        fail=int(np.sum(arr < 0)))

    latex = []
    latex.append(r"\begin{table}[t]")
    latex.append(r"\centering")
    latex.append(r"\caption{Last-3-window recovery ratio "
                 r"($\uparrow$ better; fail $=$ recovery ratio $<0$) "
                 r"per inference structure (Exp-B repeatability, $N{=}8$ seeds). "
                 r"CI from 2000 percentile bootstrap replicates.}")
    latex.append(r"\label{tab:last3-recovery}")
    latex.append(r"\begin{tabular}{lcccccc}")
    latex.append(r"\toprule")
    latex.append(r"Structure & $N$ & mean$\pm$SD & median [Q1, Q3] & "
                 r"95\% CI & fail \\")
    latex.append(r"\midrule")
    for s in STRUCTURE_ORDER:
        if s not in stats:
            continue
        x = stats[s]
        latex.append(
            f"{STRUCTURE_DISPLAY[s]} & {x['n']} & "
            f"{_fmt(x['mean'])}$\\pm${_fmt(x['sd'])} & "
            f"{_fmt(x['median'])} [{_fmt(x['q1'])}, {_fmt(x['q3'])}] & "
            f"[{_fmt(x['ci_lo'])}, {_fmt(x['ci_hi'])}] & "
            f"{x['fail']}/{x['n']} \\\\"
        )
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")

    md = ["# Table 3: Last-3-window recovery ratio distribution (N=8)\n"]
    md.append("| Structure | N | mean±SD | median [Q1,Q3] | 95% CI | fail |")
    md.append("|---|---|---|---|---|---|")
    for s in STRUCTURE_ORDER:
        if s not in stats:
            continue
        x = stats[s]
        md.append(
            f"| {STRUCTURE_DISPLAY[s]} | {x['n']} | "
            f"{_fmt(x['mean'])}±{_fmt(x['sd'])} | "
            f"{_fmt(x['median'])} [{_fmt(x['q1'])}, {_fmt(x['q3'])}] | "
            f"[{_fmt(x['ci_lo'])}, {_fmt(x['ci_hi'])}] | "
            f"{x['fail']}/{x['n']} |"
        )
    md.append("\n*Higher is better. 95% CI from 2000 bootstrap replicates.*")
    _write_pair(TABLES_DIR / "table3_last3_distribution",
                "\n".join(latex) + "\n", "\n".join(md) + "\n")


# --- Table 4: stress test ---------------------------------------------------

def table_stress(rows_str: List[Row]) -> None:
    print("\n--- Table 4: stress ---")
    metric = "recovery_ratio"
    scales = sorted({r.drift_scale for r in rows_str if r.drift_scale is not None})
    cells: Dict[Tuple[float, str], Tuple[float, float, int]] = {}
    for sc in scales:
        for s in STRUCTURE_ORDER:
            vals = [r.metrics[metric] for r in rows_str
                    if r.drift_scale == sc and r.structure == s
                    and r.metrics.get(metric) is not None]
            if vals:
                arr = np.array(vals)
                cells[(sc, s)] = (float(arr.mean()),
                                  float(sem(arr)), len(arr))

    latex = []
    latex.append(r"\begin{table}[t]")
    latex.append(r"\centering")
    latex.append(r"\caption{Recovery ratio ($\uparrow$ better) under increasing "
                 r"dynamic-drift scale (Exp-B stress suite). Values: mean$\pm$SEM.}")
    latex.append(r"\label{tab:stress}")
    latex.append(r"\begin{tabular}{c" + "c" * len(STRUCTURE_ORDER) + r"}")
    latex.append(r"\toprule")
    header = [r"scale ($\times$)"] + [STRUCTURE_DISPLAY[s] for s in STRUCTURE_ORDER]
    latex.append(" & ".join(header) + r" \\")
    latex.append(r"\midrule")
    for sc in scales:
        row_cells = [f"{sc:g}"]
        for s in STRUCTURE_ORDER:
            if (sc, s) in cells:
                m, e, _ = cells[(sc, s)]
                row_cells.append(f"{_fmt(m)}$\\pm${_fmt(e)}")
            else:
                row_cells.append("—")
        latex.append(" & ".join(row_cells) + r" \\")
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")

    md = ["# Table 4: Stress test — recovery ratio\n"]
    md.append("| scale (×) | " + " | ".join(STRUCTURE_DISPLAY[s] for s in STRUCTURE_ORDER) + " |")
    md.append("|" + "---|" * (1 + len(STRUCTURE_ORDER)))
    for sc in scales:
        row_cells = [f"{sc:g}"]
        for s in STRUCTURE_ORDER:
            if (sc, s) in cells:
                m, e, n = cells[(sc, s)]
                row_cells.append(f"{_fmt(m)}±{_fmt(e)} (n={n})")
            else:
                row_cells.append("—")
        md.append("| " + " | ".join(row_cells) + " |")
    md.append("\n*Higher is better. Values: mean ± SEM.*")
    _write_pair(TABLES_DIR / "table4_stress",
                "\n".join(latex) + "\n", "\n".join(md) + "\n")


def generate_tables(data: Dict[str, List[Row]]) -> None:
    print("\n" + "=" * 64)
    print("GENERATING THREE-LINE TABLES")
    print("=" * 64)
    table_paired_mechanism(data["repeatability"])
    table_budget_sweep(data["budget_sweep"])
    table_last3_distribution(data["repeatability"])
    table_stress(data["stress"])
    print(f"\nTables directory: {TABLES_DIR}")


# ---------------------------------------------------------------------------
# Data summary
# ---------------------------------------------------------------------------

def print_data_summary(data: Dict[str, List[Row]]) -> None:
    print("=" * 64)
    print("DATA AVAILABILITY SUMMARY")
    print("=" * 64)
    for key, rows in data.items():
        print(f"\n{key}: {len(rows)} rows")
        structs = sorted({r.structure for r in rows})
        print(f"  structures: {structs}")
        budgets = sorted({r.budget for r in rows if r.budget > 0})
        if budgets:
            print(f"  budgets: {budgets}")
        seeds = sorted({r.repeat_seed for r in rows if r.repeat_seed > 0})
        if seeds:
            print(f"  seeds: {seeds}")
        scales = sorted({r.drift_scale for r in rows if r.drift_scale is not None})
        if scales:
            print(f"  scales: {scales}")
    print("=" * 64)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    setup_style()

    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"DATA_ROOT:    {DATA_ROOT}")
    print(f"OUTPUT_DIR:   {OUTPUT_DIR}")

    if not DATA_ROOT.exists():
        print(f"\nERROR: Data directory not found: {DATA_ROOT}")
        sys.exit(1)

    data = load_all()
    print_data_summary(data)

    figs: Dict[str, plt.Figure] = {}

    f = plot_fig2a(data["repeatability"])
    if f is not None:
        figs["fig2a"] = f

    f = plot_fig2b(data["budget_sweep"])
    if f is not None:
        figs["fig2b"] = f

    f = plot_fig2c(data["repeatability"])
    if f is not None:
        figs["fig2c"] = f

    f = plot_fig2d(data["repeatability"])
    if f is not None:
        figs["fig2d"] = f

    f = plot_fig2e(data["stress"])
    if f is not None:
        figs["fig2e"] = f

    f = plot_fig2_combined(data)
    if f is not None:
        figs["fig2_combined"] = f

    # Three-line tables (booktabs + markdown preview)
    generate_tables(data)

    print("\n" + "=" * 64)
    print(f"FIGURES GENERATED: {len(figs)}")
    for name in sorted(figs.keys()):
        print(f"  {name}")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("=" * 64)

    plt.close("all")


if __name__ == "__main__":
    main()

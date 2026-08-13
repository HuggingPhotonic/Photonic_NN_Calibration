#!/usr/bin/env python3
"""§2.4 composite stability figure — 3 panels:
  (a) σ_step regime sweep (inverted-U)
  (b) probe-pool sweep (protocol-robust)
  (c) drift trace overlay vs published silicon-photonic data

All on Clements 16-mode Fashion-MNIST classifier.

Retrofitted to Nature-figure style: see
  ~/.claude/worktrees/clean-methodology/.claude/skills/nature-figure/
for the rcParams + PALETTE + retrofit-guide rationale.
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# ── Import paper-wide unified style (single source of truth) ─────────────
sys.path.insert(0, str(Path(__file__).parent))
from _paper_style import (
    apply_paper_style, PALETTE, ROLE_COLORS, FIG_SIZES,
    set_panel_label, standard_legend, save_figure,
)
apply_paper_style(font_size=13.5)  # on-page ~7.5 bp at f=0.559
# Math ($…$) uses matplotlib's default math font, which renders σ_θ and √w with
# a proper subscript and a proper radical (the original, correct look). Body
# text is Arial; pairing Arial body with a math font is the standard convention.

# ---------- panel data loaders ----------
SIGMAS = [(0.005, "sig005"), (0.010, "sig010"), (0.020, "sig020"),
          (0.040, "sig040"), (0.080, "sig080")]
PROBES = [50, 100, 250, 500, 1000]
PRIORS = ["fab", "weak", "noprior"]
LABEL  = {"fab": "FAB", "weak": "MM", "noprior": "WEAK"}

SIGMA_BASE = Path("outputs/clem_sigma_sweep_remote")
PROBE_BASE = Path("outputs/clem_probe_sweep_fashion_remote")
AR1_BASE   = Path("outputs/clem_drift_kernel_ar1_remote")
N25_BASE   = Path("outputs/clem_n25_fashion_s23_remote")
S23_GLOB   = "gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
REPO = Path(__file__).resolve().parents[2]
SOURCE = np.load(REPO / "source_data" / "section23_stability_seedwise.npz")


def load_terminal(base: Path, prior: str, sub: str, glob_path: str) -> np.ndarray:
    if base == AR1_BASE:
        return SOURCE[f"ar1_{prior}"]
    if base == N25_BASE:
        return SOURCE[f"n25_{prior}"]
    raise KeyError(f"unsupported compact source-data group: {base}")


def load_sigma(prior: str, tag: str) -> np.ndarray:
    return SOURCE[f"sigma_{tag}_{prior}"]


def load_probe(prior: str, P: int) -> np.ndarray:
    return SOURCE[f"probe_{P}_{prior}"]


def two_category_panel(ax, x_seedsets, x_const, tick_labels, ylabel, annotation):
    """Render a 2-category point-with-errorbar + per-seed swarm panel matching
    the visual style of panel a. ``x_seedsets`` is a dict {x_pos: per-seed gap
    array} drawn as swarm+errorbar; ``x_const`` is an optional
    {x_pos: (mean, ci, color)} reference point drawn as a lone errorbar.
    Returns dict of {x_pos: (mean, n)} for reporting."""
    rng = np.random.default_rng(7)
    info = {}
    for xp, gaps in sorted(x_seedsets.items()):
        gaps = np.asarray(gaps)
        n = gaps.size
        if n == 0:
            info[xp] = (np.nan, 0)
            continue
        jx = rng.uniform(-0.08, 0.08, size=n)
        ax.scatter(xp + jx, gaps, marker='o', s=14, color=PALETTE['blue'],
                   alpha=0.30, edgecolors='none', zorder=1.5)
        mean = gaps.mean()
        ci = 1.96 * gaps.std(ddof=1) / math.sqrt(n) if n >= 2 else 0.0
        ax.errorbar([xp], [mean], yerr=[ci], marker='s', capsize=3, ms=6,
                    color=PALETTE['blue'], lw=1.8,
                    mfc='white', mec=PALETTE['blue'], mew=1.3,
                    ecolor=PALETTE['blue'],
                    elinewidth=1.2, capthick=1.2, zorder=4)
        info[xp] = (mean, n)
    if x_const:
        for xp, (mean, ci, color) in x_const.items():
            ax.errorbar([xp], [mean], yerr=[ci], marker='D', capsize=3, ms=6,
                        color=color, lw=1.8,
                        mfc='white', mec=color, mew=1.3,
                        ecolor=color, elinewidth=1.2, capthick=1.2, zorder=4)
            info[xp] = (mean, None)
    ax.axhline(0, color='k', lw=0.8, alpha=0.6)
    ax.set_xticks(list(range(len(tick_labels))))
    ax.set_xticklabels(tick_labels)
    ax.set_xlim(-0.5, len(tick_labels) - 0.5)
    ax.set_ylabel(ylabel)
    return info


# ---------- compose figure (3×2 GridSpec: a/b, c spanning, d/e) ----------
fig = plt.figure(figsize=(7.2, 10.0))
# Row 1 is a dedicated spacer band for panel c's legend, so the a/b row and
# panel c get a clear gap instead of the legend being crammed between them.
gs = fig.add_gridspec(4, 2, height_ratios=[1.0, 0.12, 1.0, 1.0],
                      hspace=0.6, wspace=0.34)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[2, :])
ax_d = fig.add_subplot(gs[3, 0])
ax_e = fig.add_subplot(gs[3, 1])

# ── Panel a: σ_step inverted-U ────────────────────────────────────────────
ax = ax_a
sig_vals = [s for s, _ in SIGMAS]
deltas, ci_d, p_vals = [], [], []
per_seed_a = []  # per-σ list of per-seed FAB-MM gaps for bee-swarm overlay
for sig, tag in SIGMAS:
    a = load_sigma("fab", tag)
    b = load_sigma("weak", tag)
    n = min(len(a), len(b))
    if n >= 2:
        d = a[:n] - b[:n]
        deltas.append(d.mean())
        ci_d.append(1.96 * d.std(ddof=1) / math.sqrt(n))
        _, p = stats.ttest_rel(a[:n], b[:n])
        p_vals.append(float(p))
        per_seed_a.append(d)
    else:
        deltas.append(np.nan); ci_d.append(0); p_vals.append(np.nan)
        per_seed_a.append(np.array([]))
deltas = np.array(deltas); ci_d = np.array(ci_d)

# Bee-swarm overlay: per-seed gaps with horizontal log-jitter so seeds at
# σ=0.005 don't bleed into σ=0.010.
_rng_a = np.random.default_rng(0)
for sv, ds in zip(sig_vals, per_seed_a):
    if ds.size == 0:
        continue
    jx = _rng_a.uniform(-0.05, 0.05, size=ds.size)
    xs = np.exp(np.log(sv) + jx)
    ax.scatter(xs, ds, marker='o', s=14, color=PALETTE['blue'],
               alpha=0.30, edgecolors='none', zorder=1.5)

ax.errorbar(sig_vals, deltas, yerr=ci_d, marker='s', capsize=3, ms=5,
            color=PALETTE['blue'], lw=1.8,
            mfc='white', mec=PALETTE['blue'], mew=1.3,
            ecolor=PALETTE['blue'],
            elinewidth=1.2, capthick=1.2, zorder=4)
ax.axhline(0, color='k', lw=0.8, alpha=0.6)
ax.axvline(0.020, color=PALETTE['neutral_mid'], ls=':', lw=0.8, alpha=0.7)
ax.set_xscale('log')
ax.set_xlabel(r'drift step $\sigma_\theta$ (rad/window)')
ax.set_ylabel('FAB−MM gap')
ax.set_xticks(sig_vals)
ax.set_xticklabels([f"{s:.3f}" for s in sig_vals], fontsize=12)

# Tighten y-limits to data, including the per-seed swarm so no seed dot is
# silently clipped (caption states n=12 per condition).
seed_lo_a = min((float(d.min()) for d in per_seed_a if d.size), default=0.0)
seed_hi_a = max((float(d.max()) for d in per_seed_a if d.size), default=0.0)
y_lo = min(deltas.min() - max(ci_d) - 0.02, seed_lo_a - 0.01, -0.02)
y_hi = max(deltas.max() + max(ci_d) + 0.02, seed_hi_a + 0.01, 0.05)
ax.set_ylim(y_lo, y_hi)

# Peak marker — value-only label at upper-LEFT of panel a, where the
# inverted-U is far below (σ=0.005, Δ≈0). Per nature-figure SKILL.md
# Rule 1: no statistical results (p-values, σ-conditions) inside the
# data envelope; those live in the LaTeX caption. We keep the single
# Δ peak number, attached to the peak with a leader line.
i_peak = int(np.nanargmax(deltas))
# Two-line label parked in the top-RIGHT corner (clear of the centred peak and
# above the descending right arm), with a short leader to the peak marker — the
# previous top-left single line overlapped the peak. Plain Arial (no mathtext).
ax.annotate(f'peak\n$\\Delta = +{deltas[i_peak]:.2f}$',
            xy=(sig_vals[i_peak], deltas[i_peak]),
            xytext=(0.98, 0.97), textcoords='axes fraction',
            fontsize=plt.rcParams['font.size'] - 0.5, ha='right', va='top',
            ma='center', color=PALETTE['neutral_dark'],
            arrowprops=dict(arrowstyle='-', color=PALETTE['neutral_mid'], lw=0.7))

# ── Panel b: probe-pool flat ─────────────────────────────────────────────
ax = ax_b
deltas_b, ci_b, p_b = [], [], []
per_seed_b = []
for P in PROBES:
    a = load_probe("fab", P)
    b = load_probe("weak", P)
    n = min(len(a), len(b))
    if n >= 2:
        d = a[:n] - b[:n]
        deltas_b.append(d.mean())
        ci_b.append(1.96 * d.std(ddof=1) / math.sqrt(n))
        _, p = stats.ttest_rel(a[:n], b[:n])
        p_b.append(float(p))
        per_seed_b.append(d)
    else:
        deltas_b.append(np.nan); ci_b.append(0); p_b.append(np.nan)
        per_seed_b.append(np.array([]))
deltas_b = np.array(deltas_b); ci_b = np.array(ci_b)

_rng_b = np.random.default_rng(1)
for pv, ds in zip(PROBES, per_seed_b):
    if ds.size == 0:
        continue
    jx = _rng_b.uniform(-0.05, 0.05, size=ds.size)
    xs = np.exp(np.log(pv) + jx)
    ax.scatter(xs, ds, marker='o', s=14, color=PALETTE['blue'],
               alpha=0.30, edgecolors='none', zorder=1.5)

ax.errorbar(PROBES, deltas_b, yerr=ci_b, marker='s', capsize=3, ms=5,
            color=PALETTE['blue'], lw=1.8,
            mfc='white', mec=PALETTE['blue'], mew=1.3,
            ecolor=PALETTE['blue'],
            elinewidth=1.2, capthick=1.2, zorder=4)
ax.axhline(0, color='k', lw=0.8, alpha=0.6)
ax.set_xscale('log')
ax.set_xlabel(r'probe-pool size $P$')
ax.set_ylabel('FAB−MM gap')
ax.set_xticks(PROBES)
ax.set_xticklabels([str(p) for p in PROBES], fontsize=12)
# Include the full seed swarm in the y-range (no silent clipping; n=12/condition).
seed_lo_b = min((float(d.min()) for d in per_seed_b if d.size), default=0.0)
seed_hi_b = max((float(d.max()) for d in per_seed_b if d.size), default=0.0)
ax.set_ylim(min(-0.02, seed_lo_b - 0.01), max(0.40, seed_hi_b + 0.01))
# Per Rule 1: statistical summary moved to LaTeX caption.
# Panel reads cleanly with only the data, error bars and per-seed swarm.

# ── Panel c: drift trace overlay ──────────────────────────────────────────
ax = ax_c
SIGMA_THETA = 0.02
N_W = 50
N_S = 12
RNG = np.random.default_rng(seed=42)
eps = RNG.standard_normal((N_S, N_W))
theta_traj = np.cumsum(eps, axis=1) * SIGMA_THETA
windows = np.arange(N_W)
theta_rms = np.sqrt((theta_traj ** 2).mean(axis=0))

# Per-seed trajectories (light alpha)
for s in range(N_S):
    ax.plot(windows, np.abs(theta_traj[s]),
            color=PALETTE['skyblue'], alpha=0.18, lw=0.6)

# RMS envelope (hero line)
ax.plot(windows, theta_rms, color=PALETTE['blue'], lw=2.0,
        label=r'simulated Brownian $\sigma_\theta = 0.02$')

# Theory line — proper √w radical via the default math font (original look).
ax.plot(windows, np.sqrt(windows + 1e-9) * SIGMA_THETA,
        color=PALETTE['blue'], ls='--', lw=1.0, alpha=0.7,
        label=r'theory $\sqrt{w}\cdot\sigma_\theta$')

# Published reference levels

ax.set_xlabel(r'deployment window $w$')
ax.set_ylabel(r'cumulative $|\Delta\theta|$ (rad)')
ax.set_xlim(0, N_W - 1)
ax.set_ylim(0, 0.25)
panel_c_handles, panel_c_labels = ax.get_legend_handles_labels()

# ── Panel d: drift dynamics (Brownian vs AR(1)) ───────────────────────────
ax = ax_d
brownian_gap = load_sigma("fab", "sig020") - load_sigma("weak", "sig020")
ar1_gap = (load_terminal(AR1_BASE, "fab", "", S23_GLOB)
           - load_terminal(AR1_BASE, "weak", "", S23_GLOB))
info_d = two_category_panel(
    ax,
    {0: brownian_gap, 1: ar1_gap},
    None,
    ["Brownian", "AR(1)"],
    'FAB−MM gap',
    r'drift dynamics   $\sigma_\theta{=}0.020$',
)

# ── Panel e: mesh size (N=16 vs N=25) ─────────────────────────────────────
ax = ax_e
n25_gap = (load_terminal(N25_BASE, "fab", "", S23_GLOB)
           - load_terminal(N25_BASE, "weak", "", S23_GLOB))
N16_MEAN, N16_CI95 = 0.293, 0.061  # 95% CI half-width; production terminal FAB-MM gap (matches main text +29.3±6.1 pp and panels a/d). Was 0.272±0.076, a stale pre-seed-restoration value.
ref_color = PALETTE['neutral_mid']
info_e = two_category_panel(
    ax,
    {1: n25_gap},
    {0: (N16_MEAN, N16_CI95, ref_color)},
    [r'$N=16$', r'$N=25$'],
    'FAB−MM gap',
    r'mesh size   $\sigma_\theta = 0.020$',
)

# Panel labels — panel c is full width, so halve its x-offset to align
# its label with the left-column labels (a, d).
set_panel_label(ax_a, 'a', fontsize=15)
set_panel_label(ax_b, 'b', fontsize=15)
set_panel_label(ax_c, 'c', x=-0.10, fontsize=15)
set_panel_label(ax_d, 'd', fontsize=15)
set_panel_label(ax_e, 'e', fontsize=15)

# Legend ABOVE panel c (original 3-column arrangement), sitting in the spacer
# band so it's clear of both the a/b row and panel c.
ax_c.legend(panel_c_handles, panel_c_labels,
            loc='lower center', bbox_to_anchor=(0.5, 1.10),
            ncol=3, fontsize=12.5, frameon=False, handlelength=1.7,
            columnspacing=1.4)

fig.subplots_adjust(top=0.97, bottom=0.05, left=0.12, right=0.97,
                    hspace=0.6, wspace=0.34)

# Keep labels editable in the publication SVG. The corresponding PDF embeds the
# fonts for fixed-layout viewing.
plt.rcParams['svg.fonttype'] = 'none'

save_figure(fig, 'figures/regenerated/section23_stability',
            formats=('pdf', 'svg', 'png'))

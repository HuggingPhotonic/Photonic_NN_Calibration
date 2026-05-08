#!/usr/bin/env python3
"""§2.4 N-scaling visualization — FAB-Weak Δ at N=16 vs N=25 Clements
Fashion-MNIST classifier.

Generates a compact bar chart (or grouped bar) showing the FAB-Weak terminal-
window cal accuracy gap at the two mesh sizes, with the rank-fraction
shrinkage annotation. Per nature-figure/_paper_style.py shared style.

Output: experiments/figures/section24_n_scaling.{svg,png}
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from _paper_style import (
    apply_paper_style, PALETTE, FIG_SIZES, save_figure,
)
apply_paper_style(font_size=9)


def _terminal(prior_dir: Path) -> np.ndarray:
    out = []
    for f in sorted(prior_dir.glob('seed_*.json')):
        try:
            data = json.loads(f.read_text())
            if isinstance(data, list) and len(data) >= 49 and 'acc_cal' in data[-1]:
                out.append(float(data[-1]['acc_cal']))
        except Exception:
            pass
    return np.array(out)


# ── Load N=16 data (already computed in §2.4 main) ──────────────────────
N16_BASE = Path('outputs/clem_sigma_sweep_remote/sig020')
fab16  = _terminal(N16_BASE / 'fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50')
weak16 = _terminal(N16_BASE / 'weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50')
npr16  = _terminal(N16_BASE / 'noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50')

# ── Load N=25 data (this run) ───────────────────────────────────────────
N25_BASE = Path('outputs/clem_n25_fashion_s23_remote')
fab25  = _terminal(N25_BASE / 'fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50')
weak25 = _terminal(N25_BASE / 'weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50')
npr25  = _terminal(N25_BASE / 'noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50')


def _stats(fab, weak):
    n = min(len(fab), len(weak))
    if n < 2:
        return dict(n=n, mean=np.nan, ci=np.nan, p_w=np.nan, d=np.nan)
    d = fab[:n] - weak[:n]
    ci = 1.96 * d.std(ddof=1) / math.sqrt(n)
    try:
        _, p_w = stats.wilcoxon(fab[:n], weak[:n], alternative='greater')
    except Exception:
        p_w = float('nan')
    cohen = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float('nan')
    return dict(n=n, mean=d.mean(), ci=ci, p_w=p_w, d=cohen)

s16 = _stats(fab16, weak16)
s25 = _stats(fab25, weak25)

print('=== FAB-Weak Δ at N=16 vs N=25 (Clements Fashion-MNIST, σ_θ_step=0.020) ===')
print(f'N=16: n={s16["n"]:2d}  Δ={s16["mean"]:+.3f} ± {s16["ci"]:.3f}  '
      f'Wilcoxon p={s16["p_w"]:.2e}  Cohen d={s16["d"]:+.2f}')
print(f'N=25: n={s25["n"]:2d}  Δ={s25["mean"]:+.3f} ± {s25["ci"]:.3f}  '
      f'Wilcoxon p={s25["p_w"]:.2e}  Cohen d={s25["d"]:+.2f}')

# Per-prior terminal accuracy summary
print()
print('Per-prior terminal cal accuracy:')
for label, arr16, arr25 in [('FAB', fab16, fab25), ('Weak', weak16, weak25), ('NPR', npr16, npr25)]:
    if len(arr16) and len(arr25):
        print(f'  {label:>4}: N=16 {arr16.mean():.3f}±{arr16.std(ddof=1):.3f} (n={len(arr16)})  '
              f'|  N=25 {arr25.mean():.3f}±{arr25.std(ddof=1):.3f} (n={len(arr25)})')

# ── Single-panel figure: FAB-Weak Δ at N=16 vs N=25 with rank-fraction note ──
fig, ax = plt.subplots(figsize=(5.5, 3.8))

delta_means = [s16['mean'], s25['mean']]
delta_cis = [s16['ci'], s25['ci']]
n_labels = [f'$N=16$\n(rank $8/240 = 3.3\\%$, $n=8$)',
            f'$N=25$\n(rank $7/600 = 1.2\\%$, $n=8$)']
xs = np.arange(2)
ax.bar(xs, delta_means, 0.45, color=PALETTE['blue'], alpha=0.95,
       edgecolor=PALETTE['neutral_dark'], linewidth=1.0,
       yerr=delta_cis, capsize=5, ecolor=PALETTE['neutral_dark'],
       error_kw=dict(elinewidth=1.4, capthick=1.4))
ax.axhline(0, color='k', lw=0.7, alpha=0.5)
ax.set_xticks(xs)
ax.set_xticklabels(n_labels, fontsize=10)
ax.set_ylabel(r'FAB$-$Weak  cal accuracy gap at $w_\mathrm{end}$')
ax.set_ylim(0, max(delta_means) * 1.50)
ax.spines['bottom'].set_linewidth(1.4)
ax.spines['left'].set_linewidth(1.4)

# Per-bar annotation INSIDE the bar (not above)
for i, (m, ci, s) in enumerate(zip(delta_means, delta_cis, [s16, s25])):
    ax.text(i, m / 2.0,
            f'$\\Delta=+{m:.3f}$\n$p_W={s["p_w"]:.0e}$\n$d={s["d"]:+.2f}$',
            ha='center', va='center', fontsize=9.5,
            color='white', fontweight='bold')

fig.suptitle('FAB$-$Weak gap is preserved (and slightly tighter) at $N=25$',
             fontsize=11, y=1.0)
fig.text(0.5, 0.93,
         'Rank fraction shrinks $3.3\\% \\to 1.2\\%$; '
         'unidentified subspace grows with $N$, leaving the FAB anisotropy more room to act',
         ha='center', va='top', fontsize=9, fontstyle='italic',
         color=PALETTE['neutral_dark'])

plt.tight_layout(pad=1.3, rect=[0, 0, 1, 0.86])
save_figure(fig, 'experiments/figures/section24_n_scaling')

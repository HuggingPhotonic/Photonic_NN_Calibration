"""Paper-grade supplementary figure: measured TUM free-running drift vs the
deployment drift model. Same estimators as stage1_measured_vs_paper_AR1.py
(OU-MSD fit on 20k-grid standardized traces) so numbers match ANALYSIS_NOTE.md.
All displayed statistics are computed here from the raw CSVs — nothing typed in.

Data: 35 runs x 2 taps (ch1, ch8), 300 s each, provided by G. Elmas (TUM),
raw records behind ref. elmas2025phase. Observable = oscilloscope output power.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from _paper_style import apply_paper_style, PALETTE

# ---------------------------------------------------------------- load
parser = argparse.ArgumentParser()
parser.add_argument(
    "--data-dir",
    type=Path,
    required=True,
    help="directory containing the numbered third-party CSV records",
)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=REPO / "figures" / "regenerated",
)
args = parser.parse_args()
files = sorted(
    [path for path in args.data_dir.glob("*.csv") if path.stem.isdigit()],
    key=lambda path: int(path.stem),
)
if not files:
    raise FileNotFoundError(f"no numbered CSV records found in {args.data_dir}")
def load(f, c):
    d = np.genfromtxt(f, delimiter=',', comments='#'); ch = d[:, 0].astype(int)
    m = ch == c; idx = np.argsort(d[m, 1]); return d[m, 1][idx], d[m, 2][idx]

NG = 20000
grids, raw = [], {}
for f in files:
    for c in [1, 8]:
        t, v = load(f, c)
        tg = np.linspace(t.min(), t.max(), NG); vg = np.interp(tg, t, v)
        grids.append((vg - vg.mean()) / vg.std())
        raw[(f, c)] = (t, v)
grids = np.array(grids); dt = 300.0 / (NG - 1)
n_runs, n_traces = len(files), len(grids)

# ---------------------------------------------------------------- MSD + OU fit
def msd(g, lags): return np.array([np.mean((g[L:] - g[:-L])**2) for L in lags])
lags_s = np.logspace(-1.3, 2, 26); lags = [max(1, int(s / dt)) for s in lags_s]
M = np.array([msd(g, lags) for g in grids])
lo, md, hi = np.percentile(M, [10, 50, 90], axis=0)
ou = lambda t, A, tau: A * (1 - np.exp(-t / tau))
(A_fit, tau_fit), _ = curve_fit(ou, lags_s, md, p0=[2, 2], maxfev=10000)
rho_sec = np.exp(-1.0 / tau_fit)
cad_061 = -tau_fit * np.log(0.61)              # cadence where measured decay == 0.61/window
rho_05, rho_20 = np.exp(-0.5 / tau_fit), np.exp(-2.0 / tau_fit)

# per-trace tau
taus = np.clip([curve_fit(ou, lags_s, msd(g, lags), p0=[2, 2], maxfev=5000)[0][1]
                for g in grids], 0, 12)
tau_med, tau_lo, tau_hi = np.median(taus), np.percentile(taus, 25), np.percentile(taus, 75)

# AR(1)/Brownian references (same simulator as stage1)
def sim(rho, brown=False, reps=70, seed=0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(reps):
        if brown:
            x = np.cumsum(rng.standard_normal(NG))
        else:
            x = np.zeros(NG); s = np.sqrt(1 - rho**2); e = rng.standard_normal(NG)
            for i in range(1, NG): x[i] = rho * x[i - 1] + s * e[i]
        out.append((x - x.mean()) / x.std())
    return np.array(out)
rho_dt = np.exp(-dt / tau_fit)
msd_ar = np.array([msd(g, lags) for g in sim(rho_dt)]).mean(0)
msd_br = np.array([msd(g, lags) for g in sim(0, brown=True, reps=40, seed=1)]).mean(0)

# ---------------------------------------------------------------- PSD
def psd_of(G):
    w = np.hanning(G.shape[1]); F = np.abs(np.fft.rfft(G * w, axis=1))**2
    return np.fft.rfftfreq(G.shape[1], dt), F.mean(0)
fr_m, pm = psd_of(grids); fr_a, pa = psd_of(sim(rho_dt))
f_corner = 1 / (2 * np.pi * tau_fit)

# ---------------------------------------------------------------- crossings
def crossings(t, v, smooth_s=0.2, ngrid=15000):
    tg = np.linspace(t.min(), t.max(), ngrid); vg = np.interp(tg, t, v)
    k = max(1, int(smooth_s / (tg[1] - tg[0])))
    vs = np.convolve(vg, np.ones(k) / k, 'same')
    lo_, hi_ = np.percentile(vs, [30, 70])
    state, times = 0, []
    for tt, x in zip(tg, vs):
        if state <= 0 and x > hi_: times.append(tt); state = 1
        elif state >= 0 and x < lo_: times.append(tt); state = -1
    return np.array(times), (lo_, hi_), (tg, vs)
ncr = []
for f in files:
    for c in [1, 8]:
        ncr.append(len(crossings(*raw[(f, c)])[0]))
ncr = np.array(ncr)
cr_med, cr_lo, cr_hi = np.median(ncr), np.percentile(ncr, 25), np.percentile(ncr, 75)
phase_travel = cr_med * np.pi

# cross-channel corr
xc = []
for f in files:
    t1, v1 = raw[(f, 1)]; t8, v8 = raw[(f, 8)]
    tg = np.linspace(max(t1.min(), t8.min()), min(t1.max(), t8.max()), 15000)
    xc.append(np.corrcoef(np.interp(tg, t1, v1), np.interp(tg, t8, v8))[0, 1])
xc = np.array(xc)

# arcsine U-shape ratio
pool = []
for f in files[:12]:
    for c in [1, 8]:
        v = raw[(f, c)][1]
        v = (v - np.percentile(v, 2)) / (np.percentile(v, 98) - np.percentile(v, 2))
        pool.append(np.clip(v, 0, 1))
hist, _ = np.histogram(np.concatenate(pool), bins=10, range=(0, 1), density=True)
u_ratio = (hist[0] + hist[-1]) / (hist[4] + hist[5])

# ---------------------------------------------------------------- figure
apply_paper_style(font_size=15.5)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
BLUE, VERM = PALETTE['blue'], PALETTE['vermilion']
DARKG, ANN = '#4D4D4D', '#333333'   # high-contrast guide/annotation greys
fig = plt.figure(figsize=(12.6, 8.9))
gs = GridSpec(2, 3, figure=fig, height_ratios=[0.80, 1.0], hspace=0.42, wspace=0.30,
              left=0.075, right=0.985, top=0.855, bottom=0.075)

# --- a: raw 60-s segment with rails + crossings
axa = fig.add_subplot(gs[0, :])
f0, c0, T_SHOW = files[0], 1, 60.0
t0, v0 = raw[(f0, c0)]
ct, (thr_lo, thr_hi), (tg_s, vs_s) = crossings(t0, v0)
seg = tg_s <= T_SHOW
axa.plot(tg_s[seg], 1e3 * vs_s[seg], color=BLUE, lw=1.4)
axa.axhline(1e3 * thr_lo, color=DARKG, lw=1.2, ls='--')
axa.axhline(1e3 * thr_hi, color=DARKG, lw=1.2, ls='--')
ct_seg = ct[ct <= T_SHOW]
axa.plot(ct_seg, np.interp(ct_seg, tg_s, 1e3 * vs_s), 'o', color=VERM, ms=7, zorder=5,
         label=f'rail-to-rail crossing (each $\\geq\\pi$ phase travel): {len(ct_seg)} in this segment')
axa.set_xlabel('Time [s]'); axa.set_ylabel('Output power [mV]')
axa.set_xlim(0, T_SHOW)
y0, y1 = axa.get_ylim(); axa.set_ylim(y0, y1 + 0.24 * (y1 - y0))
axa.legend(loc='upper right', fontsize=13.5, frameon=False)

# --- b: MSD
axb = fig.add_subplot(gs[1, 0])
axb.fill_between(lags_s, lo, hi, color=BLUE, alpha=0.28, lw=0,
                 label=f'measured (10–90%, {n_traces} traces)')
axb.plot(lags_s, md, color=BLUE, lw=2.8)
axb.plot(lags_s, msd_ar, '--', color=VERM, lw=2.4)
axb.plot(lags_s, msd_br, ':', color=DARKG, lw=2.4)
axb.set(xscale='log', yscale='log', xlabel='Lag [s]', ylabel='MSD (unit variance)')
axb.set_ylim(1.5e-2, 6.5)
axb.text(0.19, 0.30, 'locally\nBrownian', fontsize=13, color=ANN, ha='center', va='center')
axb.text(18, 0.34, 'mean-reverting', fontsize=13, color=ANN, ha='center')

# --- c: PSD
axc = fig.add_subplot(gs[1, 1])
axc.loglog(fr_m[1:], pm[1:] / pm[1:].max(), color=BLUE, lw=1.6)
axc.loglog(fr_a[1:], pa[1:] / pa[1:].max(), '--', color=VERM, lw=2.2)
axc.axvline(f_corner, color=DARKG, ls=':', lw=1.3)
axc.text(f_corner * 1.25, 2.5e-6, f'corner\n{f_corner:.2f} Hz', fontsize=12.5, color=ANN)
ff = np.array([0.25, 3.0])
axc.loglog(ff, 1.4e-2 * (ff / ff[0])**-2, '-', color=DARKG, lw=1.5)
axc.text(1.05, 1.1e-2, '$1/f^2$', fontsize=14, color=ANN)
axc.set(xlabel='Frequency [Hz]', ylabel='PSD (normalized)')

# --- d: per-trace tau
axd = fig.add_subplot(gs[1, 2])
axd.hist(taus, bins=14, color=BLUE, alpha=0.88, edgecolor='w')
axd.axvline(tau_med, color=VERM, lw=2.4, ls='--', label=f'median {tau_med:.1f} s')
axd.set(xlabel='OU correlation time $\\tau$ [s]', ylabel='Count')
axd.legend(fontsize=13.5, frameon=False)

shared = [
    Patch(facecolor=BLUE, alpha=0.28, label=f'measured (10\u201390%, {n_traces} traces)'),
    Line2D([0], [0], color=BLUE, lw=2.8, label='measured median'),
    Line2D([0], [0], color=VERM, lw=2.4, ls='--', label=f'AR(1)/OU model ($\\tau$={tau_fit:.1f} s)'),
    Line2D([0], [0], color=DARKG, lw=2.4, ls=':', label='pure random walk ($\\rho$=1)'),
]
fig.legend(handles=shared, loc='upper center', bbox_to_anchor=(0.5, 0.985),
           ncol=4, fontsize=13, frameon=False, columnspacing=1.5,
           handlelength=1.9, handletextpad=0.55)

for ax, letter in [(axa, 'a'), (axb, 'b'), (axc, 'c'), (axd, 'd')]:
    x0, y1 = ax.get_position().x0, ax.get_position().y1
    fig.text(x0 - 0.048, y1 + 0.012, letter, fontsize=24, fontweight='bold')

args.output_dir.mkdir(parents=True, exist_ok=True)
for ext in ['pdf', 'svg', 'png']:
    fig.savefig(args.output_dir / f'fig_measured_drift.{ext}', dpi=300 if ext == 'png' else None)

# ---------------------------------------------------------------- print stats
native_dt = np.median(np.diff(raw[(files[0], 1)][0]))
print(f"runs={n_runs} traces={n_traces} native_dt={native_dt*1e3:.1f} ms  grid_dt={dt*1e3:.1f} ms")
print(f"OU ensemble fit: tau={tau_fit:.2f} s  A={A_fit:.2f}  rho_sec={rho_sec:.3f}")
print(f"per-trace tau: median={tau_med:.2f}  IQR=[{tau_lo:.2f},{tau_hi:.2f}]")
print(f"rho=0.61 cadence: {cad_061:.2f} s/window;  rho@0.5s={rho_05:.2f}  rho@2.0s={rho_20:.2f}")
print(f"crossings: median={cr_med:.0f}/300s IQR=[{cr_lo:.0f},{cr_hi:.0f}]  phase>={phase_travel:.0f} rad/5min")
print(f"xcorr(ch1,ch8): mean={xc.mean():+.3f} sd={xc.std():.3f} range=[{xc.min():+.3f},{xc.max():+.3f}] r2={np.mean(xc**2)*100:.1f}%")
print(f"arcsine U ratio: {u_ratio:.2f}  |  PSD corner={f_corner:.3f} Hz")
print("saved fig_measured_drift.{pdf,svg,png}")

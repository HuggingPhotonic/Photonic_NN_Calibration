# Results II Figure Style Specification

**Scope**: Nature-grade publication-ready specification for all Results II figures
(`fig2a`, `fig2b`, `fig2c`, `fig2d`, `fig2_combined`, `slice_panel`,
`ed_b_negative_controls`, `ed_d_component_decomposition`).

This document is the single source of truth for visual language. Any future figure
regeneration should conform to these specifications.

---

## 1. Global specifications

### 1.1 Dimensions

| Layout | Width |
|---|---|
| Single column | 89 mm |
| 1.5 column | 120–136 mm |
| Double column | 180–183 mm |
| Max height | 247 mm |

Target `fig2_combined` = **180 mm × 130 mm** (double column). Extended Data figures
use single column (89 mm) unless the panel count demands wider.

### 1.2 Typography

- **Family**: Helvetica (preferred) or Arial. One family per figure.
- **No serif fonts**, no bold italic, no decorative faces.
- **Sizes**:

| Element | Size (pt) |
|---|---|
| Tick labels | 6 |
| Axis labels | 7 |
| Panel titles (internal) | 8 |
| Panel identifiers (`a b c d`) | 8, **bold** |
| Legend | 6 |
| In-panel annotations (stats, n) | 5–6 |

- **Math rendering**: use unicode where possible (`θ`, `±`, `→`), reserve LaTeX math
  for formulae only.
- **PDF/PS fonts**: embed as TrueType (`pdf.fonttype = 42`, `ps.fonttype = 42`) to
  avoid type-3 font rasterization.

### 1.3 Colorblind-safe palette (Okabe–Ito)

Assign **once**, apply globally.

| Semantic role | Name | Hex |
|---|---|---|
| Full Physics (hero group) | Blue | `#0072B2` |
| No-Static Physics | Vermillion | `#D55E00` |
| No-Transition Physics | Bluish Green | `#009E73` |
| No-Static + No-Trans (baseline) | Gray | `#666666` |
| Wide Isotropic (ED-B) | Yellow | `#F0E442` |
| Permuted Static Prior (ED-B) | Reddish Purple | `#CC79A7` |
| Reserve 1 | Sky Blue | `#56B4E9` |
| Reserve 2 | Orange | `#E69F00` |

Rules:

1. Full Physics is **always** `#0072B2` across every panel of every figure.
2. No-Static + No-Trans baseline is **always** `#666666`.
3. Never pair red+green alone; always include shape-based redundancy (markers).
4. Do not use the jet / rainbow colormap for any field. Use `viridis` / `cividis`
   (sequential) or `PuOr` / `RdBu` (diverging for signed quantities).

### 1.4 Marker-to-structure mapping (redundancy for color-blind readers)

| Structure | Marker |
|---|---|
| Full Physics | `o` (circle) |
| No-Static Physics | `s` (square) |
| No-Transition Physics | `^` (triangle up) |
| No-Static + No-Trans | `x` (cross) |
| Wide Isotropic | `D` (diamond) |
| Permuted Static | `P` (plus-filled) |

Marker size: 12–20 pt² (`s=12` in matplotlib scatter) with 0.5 pt white edge.

### 1.5 Line weights and error bands

| Role | Weight |
|---|---|
| Main curve / mean trajectory | 1.0 pt |
| Secondary / individual run (background) | 0.4 pt, alpha = 0.25 |
| Error band (±SEM or ±1SD) | fill, alpha = 0.18, same hue as mean |
| Axis spines | 0.6 pt |
| Tick marks | 0.6 pt, length 2.5 pt, `direction='out'` |
| Grid | never (unless heatmap) |

**Error bars**: no caps (`capsize=0`), line width 0.6 pt. Always disclose what the
bar represents (`mean ± 95% CI`, `mean ± SEM`, `mean ± 1 SD`) in the caption.

### 1.6 Spines and axes

- Keep **bottom + left** only; set `top` and `right` spines invisible.
- Tick direction: `out`, length 2.5 pt, width 0.6 pt.
- Axis labels are lowercase with parenthesized units:
  - `recovery ratio (—)`
  - `calibration budget (probes)`
  - `dynamic drift scale (×)`
  - `post-control operator mismatch (rad)`
- Place y-axis ticks on integer or scientific-friendly values. Avoid `0.0000` padding.

### 1.7 Panel identifiers

- Position: outside panel, top-left, in figure-level coordinates.
- Format: bold lowercase `a`, `b`, `c`, `d` — no parentheses, no period.
- Offset: ≈ 2 mm above and 2 mm left of panel's bounding box.

### 1.8 Legends

- Prefer **in-panel annotation** over boxed legend (label curves directly).
- If a legend is needed: frame off, no fill, fontsize 6, single column.
- Global legends for `fig2_combined`: place **outside** the panel grid (top-right
  strip or bottom-center strip).

### 1.9 Reference rcParams block

The following block should be applied **before** any figure is drawn. It is not
Python code to be committed; it is a reference recipe.

```
mpl.rcParams.update({
    'font.family':      'Arial',          # or 'Helvetica'
    'font.size':        7,
    'axes.labelsize':   7,
    'axes.titlesize':   8,
    'axes.linewidth':   0.6,
    'xtick.labelsize':  6,
    'ytick.labelsize':  6,
    'xtick.direction':  'out',
    'ytick.direction':  'out',
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'legend.fontsize':  6,
    'legend.frameon':   False,
    'lines.linewidth':  1.0,
    'pdf.fonttype':     42,
    'ps.fonttype':      42,
    'savefig.dpi':      600,
    'savefig.bbox':     'tight',
})
```

---

## 2. Per-figure specifications

### 2.1 `fig2a` — Mechanism evidence (paired design)

**Purpose**: show Exp-A N = 6 paired comparison (Full Physics vs No-Static Physics)
with per-seed pairing preserved.

| Element | Specification |
|---|---|
| Layout | 1 panel, 3 side-by-side metric groups (`dynamic RMSE θ`, `dynamic RMSE φ`, `static RMSE θ`) sharing the y-axis |
| Data points | Each seed is two points connected by a thin gray line (0.3 pt, alpha 0.5) |
| Group colors | Full Physics `#0072B2` (o), No-Static `#D55E00` (s) |
| Group mean | Black horizontal tick (1.2 pt, 6 mm wide) |
| Zero reference | Dashed gray horizontal at `y = 0` (0.5 pt, alpha 0.4) |
| Stats annotation | Top-right per group: `t₅ = −24.3,  d = −9.9,  6/6 ↓` (5 pt) |
| x-tick labels | Structure name directly under each swarm, **no separate legend** |
| y-label | `relative change vs paired baseline (%)` |
| Panel size | 60 mm × 55 mm (if standalone) |

**Key upgrade over current**: replace three independent scatter panels with one
paired strip plot; remove the bottom legend (colors + marker shape already disambiguate).

### 2.2 `fig2b` — Mixed-regime budget sweep

**Purpose**: Exp-B, show 4 structures across 4 budgets in mixed regime.

| Element | Specification |
|---|---|
| Layout | 1 panel |
| x-axis | `calibration budget (probes)`, **log₂ scale**, ticks at 4/8/16/32/64 |
| y-axis | `pre-control operator mismatch (rad)`, linear, zero-based |
| Curves | 4 structures, each marker+line per §1.4, width 1.0 pt |
| Error band | `fill_between` mean ± SEM, alpha 0.18 |
| Reference line | Vertical dashed gray at `x = 8` labeled "main regime" (5 pt, top) |
| In-panel labels | Structure name at the right end of each curve, **no boxed legend** |
| Panel size | 60 mm × 55 mm |

Notes:

- Do **not** use both error bars and shaded band simultaneously.
- Budget = 4 is **not** on this plot (moved to ED-A).

### 2.3 `fig2c` — Calibration trajectory

**Purpose**: Exp-C stability over windows.

| Element | Specification |
|---|---|
| Layout | 1 panel |
| x-axis | `calibration window (iteration)`, linear integer ticks |
| y-axis | `recovery ratio` or `post-control operator mismatch` |
| Individual runs | Thin lines, 0.4 pt, alpha 0.25 (per seed × structure) |
| Mean curve | 1.2 pt, solid, per §1.3 |
| Shaded band | `mean ± 1 SD` across seeds, alpha 0.18 |
| In-panel labels | Curve-end labels, no boxed legend |
| Panel size | 80 mm × 55 mm (wider for trajectory clarity) |

### 2.4 `fig2d` — Final outcome distribution

**Purpose**: Exp-C distribution view of last-3-window mean recovery ratio.

| Element | Specification |
|---|---|
| Layout | 1 panel |
| Plot type | **Half-violin on the right + swarm on the left**, per structure |
| x-axis | 4 structures as categories, labels rotated 0° (short enough to fit) |
| y-axis | `last-3-window mean recovery ratio` |
| Violin fill | Structure color, alpha 0.35 |
| Swarm points | Structure color solid, 0.5 pt white edge, size 12 pt² |
| Mean indicator | Black horizontal tick inside each violin (1.2 pt, 5 mm) |
| Failure rate annotation | Above each violin: `n = 8 · fail = 0` (5 pt) |
| Panel size | 60 mm × 55 mm |

### 2.5 `slice_panel` — Posterior slice (fabrication-dominated)

**Purpose**: geometric illustration of how physics-informed prior reshapes the
posterior over static latent.

| Element | Specification |
|---|---|
| Layout | 1 panel (to be integrated into fig2a per §3) |
| Background | Measurement `−log p(y)` as **`viridis`** (or `cividis`) contour-fill, alpha 0.6 |
| Overlay contour 1 | Full Physics posterior, `#0072B2`, 1.2 pt, 3 levels (50/75/95 %) |
| Overlay contour 2 | No-Static posterior, `#D55E00`, 1.2 pt, same levels, dashed |
| `z_true` marker | Black `+` with 0.7 pt white outline, size 10 pt |
| Colorbar | Thin horizontal bar below panel, label `measurement −log p(y)` (6 pt) |
| Axis labels | `z₁ residual (rad)` / `z₂ residual (rad)` |
| Panel size | 55 mm × 55 mm |

### 2.6 `ed_b_negative_controls`

**Purpose**: exclude "just stronger regularization" and "any structure works" hypotheses.

| Element | Specification |
|---|---|
| Plot type | **Point + error bar** (no bar chart) |
| Ordering | Leftmost: Full Physics; then the three negative controls (Wide Isotropic → Permuted Static → No Prior) |
| Colors | Full `#0072B2` · Wide `#F0E442` · Permuted `#CC79A7` · NoPrior `#666666` |
| Error bars | mean ± 95% CI (bootstrap or Student), no caps |
| Annotation | p-values vs Full Physics above each control point, format `p = .03` / `n.s.` |
| Panel size | 89 mm × 65 mm |

### 2.7 `ed_d_component_decomposition`

**Purpose**: static vs dynamic error decomposition across structures.

| Element | Specification |
|---|---|
| Layout | 2 panels side by side (`static`, `dynamic`) |
| y-axis | RMSE (rad), identical lower bound, upper bound may differ |
| Plot type | Point + error bar per structure |
| Trade-off emphasis | Arrow annotation on Full Physics bar: ↓ on static panel with `−14 %`, ↑ on dynamic panel with `+54 %` (only for mixed-regime summary) |
| Panel size | 89 mm × 60 mm each |

---

## 3. `fig2_combined` layout

### 3.1 Canvas

- **180 mm × 130 mm**, 2-row × 2-column grid with asymmetric column widths.
- Horizontal gap between columns: 4 mm. Vertical gap between rows: 5 mm.
- Outer margin: 3 mm (left, right), 4 mm (top, bottom).

### 3.2 Recommended grid (Option A — mechanism-wider)

```
┌──────────────────────────┬──────────────────┐
│  a   Fig 2a (paired)     │  b   Fig 2b       │
│      60 % width           │      40 %         │
├──────────────┬────────────┴──────────────────┤
│  c   Fig 2c │  d   Fig 2d                    │
│      50 %    │      50 %                     │
└──────────────┴──────────────────────────────-┘
```

### 3.3 Optional grid (Option B — integrate slice_panel)

```
┌─ a.1 slice ─┬─ a.2 paired ─┬─ b budget ─┐
│ posterior   │  mechanism   │  sweep     │
├─────────────┴──────────────┼────────────┤
│  c   trajectory             │  d distr.  │
└─────────────────────────────┴────────────┘
```

- `a.1` and `a.2` share panel identifier `a` (with small `.1` / `.2` subscripts).
- This grid simultaneously satisfies Plan §7 Fig 2a requirements:
  (i) inference-structure diagram / slice, (ii) mechanism statistics.

### 3.4 Global legend

Single legend strip above the grid or along the right edge, listing the **4 main
structures** with marker + color. Extended Data–only structures are labeled in
their own panels, not in the global legend.

### 3.5 Export

- PDF (vector), `dpi=600`, `bbox_inches='tight'`.
- Also emit matched PNG at 600 dpi for LaTeX preview builds.
- Filename convention: `fig2_combined_<YYYYMMDD>.pdf`.

---

## 4. Implementation checklist

Before committing any regenerated figure, verify:

- [ ] Font is Arial or Helvetica, size ≤ 8 pt everywhere
- [ ] Top and right spines removed
- [ ] Tick marks outward only, length 2.5 pt
- [ ] Full Physics color is `#0072B2` and marker is circle, in every panel it appears
- [ ] Baseline color is `#666666` and marker is `x`
- [ ] No bar chart is used to show continuous means
- [ ] All error bars are cap-less
- [ ] Error-bar or band semantics (SEM/CI/SD) stated in caption
- [ ] No rainbow / jet colormap anywhere
- [ ] PDF font type = 42 (TrueType, not Type 3)
- [ ] N per group appears on the figure (not only in caption)
- [ ] Panel identifiers `a b c d` are bold lowercase, outside the panel
- [ ] Export at 600 dpi, vector PDF + matched PNG

---

## 5. Deviations and exceptions

If a figure cannot meet a spec above, record the deviation **in the figure's LaTeX
caption or in an appendix note**, with justification. Common acceptable deviations:

- Heatmaps (ED-C) may use `viridis` full-range and retain a colorbar / grid.
- Permuted-static panel in ED-B may use a distinct shape (`P`) despite violating
  the marker map in §1.4, because it does not appear elsewhere.
- Trajectory panel (`fig2c`) may drop swarm-style individual runs if they create
  visual clutter beyond N = 8.

---

## 6. Cross-references

- Experimental plan: `results2_physics_informed_structure_plan.md`
- Existing narrative memo: `nature_style_revision_memo.md`
- Existing plotting script (not governed by this spec, but consumer of it):
  `plot_results2_bc_framing.py`

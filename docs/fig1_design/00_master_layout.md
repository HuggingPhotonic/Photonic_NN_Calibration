# Fig 1 master layout — design specification

**Goal:** replace the current single-module software-architecture flowchart (`overview.pdf`) with a Nature-style hero figure that opens the paper with concept → algorithm → mechanism → result-preview in one composition. Each panel is its own module with its own design doc.

## Master layout

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Fig 1 — Title (single line, centred above all panels)                       │
│                                                                              │
│  ┌──────────────────────────────────┐  ┌────────────────────────────────┐  │
│  │  a   Deployment-time gap         │  │  c   Closed-loop calibration   │  │
│  │      (concept overview)          │  │      (algorithm cartoon)       │  │
│  │                                  │  │                                │  │
│  │      digital twin ─→ chip        │  │      prior → likelihood →      │  │
│  │      ↘ drift opens gap           │  │      posterior → control →     │  │
│  │                                  │  │      drift  (4 step ring)      │  │
│  │      Single panel,               │  │                                │  │
│  │      ~50% of figure width,       │  └────────────────────────────────┘  │
│  │      spans 2 vertical rows       │                                       │
│  │      on the left.                │  ┌────────────────────────────────┐  │
│  │                                  │  │  d   Rank-anisotropy mechanism │  │
│  │      Embeds:                     │  │      (3D ellipsoid cartoon)    │  │
│  │      • chip photo / GDS render   │  │                                │  │
│  │      • drift Gaussian curves     │  │      task-grad ⊙ FAB-prior =   │  │
│  │      • mini result inset         │  │      identifiable subspace     │  │
│  │        (cal vs uncal vs oracle)  │  │                                │  │
│  └──────────────────────────────────┘  └────────────────────────────────┘  │
│                                                                              │
│                          ┌────────────────────────────────────────────────┐ │
│                          │  e   Result preview (full-width strip)         │ │
│                          │      one bar per architecture × task,          │ │
│                          │      FAB-vs-NO terminal recovery               │ │
│                          └────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────┘
```

Total figure size: **double-column Nature width × ~3.6 inches tall**, ≈ 18 cm × 9 cm. Within Nature Computational Science's standard `figsize=(7.2, 3.6)` × DPI 300 envelope.

Aspect-ratio reasoning: hero figure occupies ~50% of the printed first page; double-column wide forces the eye to scan left → right (concept → mechanism → result), matching the manuscript's logical flow.

## Per-module design docs

| Panel | Doc | One-liner |
|---|---|---|
| **a**  Overview | [`01_panel_a_overview.md`](01_panel_a_overview.md) (v3) | Calibrated digital-twin substrate as main stage, chip demoted to future-deployment target (dashed/grey); split-arrow design (internal drift arc inside substrate block + dashed `future deployment` arrow to chip); embedded prior/predictor Gaussians + mini-result inset |
| **c**  Algorithm | [`02_panel_c_algorithm.md`](02_panel_c_algorithm.md) | 4-step ring cartoon of the closed-loop calibration cycle with one example trajectory overlaid |
| **d**  Mechanism | [`03_panel_d_mechanism.md`](03_panel_d_mechanism.md) | 3D rank-anisotropy ellipsoid intersection cartoon (no data, pure schematic) |
| **e**  Result preview | [`04_panel_e_preview.md`](04_panel_e_preview.md) | Compact bar strip showing terminal FAB-vs-NO recovery, sortable; teaser for Fig 4 |

## Design conventions inherited from `src/viz/figure_style.py`

- **Palette:** primary blue `#0F4D92` (FAB / proposed); deep red `#B64342` (no-prior contrast); near-black `#272727` (oracle reference); muted greens for gain bands; teal `#42949E` for secondary callouts.
- **Typography:** Helvetica → Arial → DejaVu Sans fallback; vector-export-safe (`pdf.fonttype=42`).
- **Spines:** top + right off; axes `linewidth=0.8` for compact panels.
- **No occlusion rule:** every text/label/legend lives in white space, never on top of data lines or symbols. Numeric annotations placed outside their bar/curve, with clear pad.

## What every panel must include

1. **A bold panel letter** (a, b, c, ...) at upper-left, fontweight=bold, no full-width title.
2. **A short panel-level subtitle** under the letter (≤8 words), describing what the panel shows, not what it claims.
3. **No internal sub-titles** — every label is at-or-outside the panel boundary.
4. **Vector graphics for cartoons** (panels c, d, e); **300-dpi rendered photo** for the chip image in panel a (placeholder until phase-C GDS render is finalised).

## What the figure must explicitly NOT do

- No full-sentence captions on the figure itself; all narrative goes in the LaTeX caption.
- No clip-art-style icons (no brain, no generic computer/database). Replace each icon with either a real photograph, a vector schematic of the actual device, or a typeset mathematical glyph.
- No coloured backgrounds inside panels; only the figure background is white.
- No 3D perspective in panel a (real device, not stylised); 3D is reserved for panel d's mechanism cartoon.

## Implementation order (dependency-aware)

1. **Panel d** first — pure cartoon, no data dependencies, can be drafted in matplotlib's `mplot3d` or by hand in a vector tool (Affinity Designer / Inkscape) and dropped in as PDF.
2. **Panel c** next — vector cartoon plus a small real-data inset (use one seed from the §2.4 sweep). Inset data already cached locally.
3. **Panel e** — programmatic; reuses the per-cell terminal-recovery numbers already computed by `experiments/figures/section23_unified_recovery_hybrid.py`.
4. **Panel a** last — needs the chip render (waiting on phase-C GDS export); the rest of the panel can be built without it and the chip photo dropped in via `\includegraphics` overlay later.

## File layout for the implementation

```
experiments/figures/fig1/
├── _common.py                          shared style helpers, palette
├── panel_a_overview.py                 outputs panel_a.pdf
├── panel_c_algorithm.py                outputs panel_c.pdf
├── panel_d_mechanism.py                outputs panel_d.pdf
├── panel_e_preview.py                  outputs panel_e.pdf
└── compose_fig1.py                     stitches the four panels into fig1.pdf
                                        via PIL or pdfunite

z_paper_writing/figures/
├── fig1.pdf                            the final composite
├── fig1_panel_a.pdf                    sub-panels kept as separate PDFs
├── fig1_panel_c.pdf                       so reviewers can request edits
├── fig1_panel_d.pdf                       to a single panel without a
└── fig1_panel_e.pdf                       full figure rebuild
```

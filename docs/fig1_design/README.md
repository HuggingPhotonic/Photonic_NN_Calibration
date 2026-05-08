# Fig 1 design docs

Per-module design specifications for the redesigned Fig 1 hero figure. Each doc is self-contained and gives a graphic designer or graduate student enough information to implement that single panel without reading the others.

## Reading order

1. **[`00_master_layout.md`](00_master_layout.md)** — overall composition, panel grid, palette and typography conventions, dependency-aware implementation order.
2. **[`01_panel_a_overview.md`](01_panel_a_overview.md)** — left half of the figure: digital-twin → physical-chip overview with embedded prior-vs-predictor Gaussians and a mini-result inset.
3. **[`02_panel_c_algorithm.md`](02_panel_c_algorithm.md)** — closed-loop calibration cartoon (5-step ring) plus a small posterior-contraction inset.
4. **[`03_panel_d_mechanism.md`](03_panel_d_mechanism.md)** — rank-anisotropy mechanism cartoon (FAB ellipsoid ⨯ task-gradient cone = identifiable subspace).
5. **[`04_panel_e_preview.md`](04_panel_e_preview.md)** — full-width result-preview strip; bridges to Fig 4.

## What changed from the current `overview.pdf`

| Issue (current) | Fix (Fig 1 v2) |
|---|---|
| Software-architecture flowchart, no concept storytelling | Three explicit modules: concept (a) → algorithm (c) → mechanism (d) |
| Brain / computer / chip clip-art icons | Real device renderings; no clip art |
| Drift Gaussian curves invisible (panel a's tiny red+green stubs) | Gaussian curves are the visual focus of panel a |
| No data anywhere on Fig 1 | Three places where data appears: (i) the Gaussian prior shapes; (ii) the algorithm-loop trajectory inset; (iii) the result-preview strip |
| Flat visual hierarchy | Strict 3-tier hierarchy enforced in every panel: device renderings (largest) > equations / cartoons (medium) > textual annotations (smallest) |
| Reader sees no recovery numbers until Fig 4 | Panel e shows 8 terminal recovery numbers on page 1 |

## Implementation status (track here as panels land)

| Panel | Doc complete | Code drafted | Code run | Embedded in Fig 1 master |
|---|:-:|:-:|:-:|:-:|
| a — overview | ✓ (v3) | v2 (stale)  | v2 (stale) | v2 (stale) |
| c — algorithm | ✓ | ✓ | ✓ | ✓ |
| d — mechanism | ✓ | ✓ | ✓ | ✓ |
| e — preview | ✓ | ✓ | ✓ | ✓ |
| Master compose | ✓ | ✓ (cramped) | ✓ | partial |

**Panel a v3 status**: design doc was rewritten on 2026-05-04 to re-weight the digital-twin / chip layout (digital twin = experimental substrate, chip = future-deployment target with visual demotion). The current `experiments/figures/fig1/panel_a_overview.py` still implements v2 (equal-weighted twin/chip, single drift arrow) and is **stale relative to the doc** until re-coded. See `01_panel_a_overview.md` § "v3 design philosophy" for the rationale.

When implementing, keep this table updated with check-marks; a missing check is the user's signal that a panel is the bottleneck.

## Where to put the implementation files

Per `00_master_layout.md`:

```
experiments/figures/fig1/
├── _common.py              shared style / palette
├── panel_a_overview.py
├── panel_c_algorithm.py
├── panel_d_mechanism.py
├── panel_e_preview.py
└── compose_fig1.py         stitches the four PDFs

z_paper_writing/figures/
├── fig1.pdf                final composite
├── fig1_panel_a.pdf
├── fig1_panel_c.pdf
├── fig1_panel_d.pdf
└── fig1_panel_e.pdf
```

Keeping each panel as a separate PDF lets reviewers request edits to one panel without forcing a full rebuild — important during the review cycle.

## Constraints across all panels

1. **Vector-export-safe text** (`pdf.fonttype=42`).
2. **Helvetica → Arial → DejaVu Sans** font fallback chain.
3. **No occlusion** — every label, annotation, legend lives in white space, never on data.
4. **`src/viz/figure_style.py` palette** — no ad-hoc hex codes.
5. **Final PDF DPI ≥ 300** (NCS submission requirement).
6. **No 3D perspective** in any panel except the optional 3D version of panel d (which we recommend skipping for the main figure).

## Pre-implementation deliverables (the user owns these)

Before any panel is coded, the user needs to provide:

1. **Chip rendering**: a routed-GDS PDF export from the phase-C tier-1 layout, or an Aston-licensed photonic chip photograph. This unblocks panel a.
2. **Decision on the chip vs vector schematic** for panel a (open question 1 in `01_panel_a_overview.md`).
3. **Decision on noise-glyph style** for the drift arrow (open question 2 in `01_panel_a_overview.md`).
4. **PCA vs physical-coordinate inset** for panel c (open question 2 in `02_panel_c_algorithm.md`).

The other panels (c, d, e) can be drafted without external inputs — they use only data already in `outputs/` and `_remote_data/`.

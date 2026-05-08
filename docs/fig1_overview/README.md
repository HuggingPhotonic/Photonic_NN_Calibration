# Fig. 1 Overview — Designer hand-off package

> **Design philosophy**: Fig 1 is a Nature-style overview that carries the *motivation*, the *method*, and the *importance* of physics-informed Bayesian calibration. Most of the figure is conceptual schematic; a *small, carefully chosen amount of real data and result numbers* is included only in **forms that do not duplicate any downstream figure**.
>
> **What's on the figure**:
> - **Panel a** — chip + ambient drift labels + widening-gap concept curve.
> - **Panel b** — the centerpiece: FAB-prior derivation (left) + 5-node Bayesian inference & control loop (right), connected by a single bold dashed-blue "π_FAB" bridge arrow.
> - **Panel c** — taxonomy with REAL data:
>   - 4 architecture icons (Clements / Reck / MRR / PIN) — uniformly black-and-white.
>   - 3 task-type icons rendered from real data: a Fashion-MNIST sample (classification), an input-and-reconstructed image pair (reconstruction), and 3 hip-centred Yan-MSR-Action3D pose frames with oracle (grey) + calibrated (FAB blue) overlaid (motion generation).
>   - Two hero numbers: **92 %** static-drift recovery (primary, FAB blue 28 pt) and **+ 0.55** dynamic motion-recovery fraction at *W* = 49 (secondary, neutral 14 pt).

## Read order

1. **`Fig1_overview_design.md`** — the complete designer brief (~ 25-min read). Mm-precise specifications, restricted 6-colour palette, line weights, font sizes, layer order, panel-by-panel content. Most importantly: **§ 12 lists what NOT to put on Fig 1**, since the natural designer impulse is to add bar charts and that would duplicate downstream figures.
2. **`Fig1_wireframe.md`** — single-page printable layout reference. Coordinate tables for every visual element. Suitable for desk-side use during Illustrator work.
3. **`existing_panels/`** — reference imagery from the paper. **Aesthetic only** — none of these figures should be embedded in Fig 1. They are kept here so the designer can match the paper's visual language (line weight discipline, CI shading style, palette restraint).
4. **`source_data/`** — JSON files used by the optional matplotlib prototype. The designer working in Illustrator will likely not need these; the only quantitative claim on Fig 1 is the "92 %" hero number.
5. **`scripts/render_fig1_overview.py`** — matplotlib prototype. **Outdated relative to the new 3-row design** — keep for narrative-arc validation only; the production figure should be hand-built in Illustrator/Inkscape. (See "Status" below.)

## Folder layout

```
docs/fig1_overview/
├── Fig1_overview_design.md         ← THE BRIEF (start here, 25 min)
├── Fig1_wireframe.md               ← 1-page printable coordinate sheet
├── README.md                       ← this file
├── source_data/
│   ├── cross_arch_recovery.json
│   ├── hero_trajectory_clem_fashion_sig020.json
│   └── task_icons/                  ← REAL-DATA panel-c task icons (PDF + PNG)
│       ├── task_icon_classify.{pdf,png}    ← real Fashion-MNIST sample
│       ├── task_icon_recon.{pdf,png}        ← real input+reconstructed pair
│       ├── task_icon_motion_gen.{pdf,png}   ← real Yan-MSR-Action3D 3-frame oracle/cal overlay
│       └── _preview_3icons_*.png             ← composite previews for QC
├── existing_panels/
│   ├── section23_rank_vs_fabweak_correlation.png   ← REFERENCE ONLY (don't embed)
│   ├── section23_unified_recovery_fashion.png      ← REFERENCE ONLY
│   ├── fig_c4_prior_derivation.{png,pdf}            ← REFERENCE ONLY
│   ├── section23_stability.png                      ← REFERENCE ONLY
│   ├── section25_eps_scan.png                       ← REFERENCE ONLY
│   └── clem_n25_fab_weak_acc_trajectory.png         ← REFERENCE ONLY
└── scripts/
    ├── extract_cross_arch_summary.py    ← regenerates JSON if needed
    ├── extract_hero_trajectory.py       ← regenerates JSON if needed
    ├── render_task_icons.py             ← regenerates the 3 panel-c task icons
    └── render_fig1_overview.py          ← OUTDATED prototype (see Status)
```

## What lives where (the anti-duplication contract)

| Claim | Lives on Fig 1? | Lives in |
|---|---|---|
| Why deployment matters (gap visualization) | ✅ panel a | — |
| FAB prior derivation flow | ✅ panel b left | — (Fig. 1 carries the schematic) |
| Bayesian inference + control loop | ✅ panel b right | — (Fig. 1 carries the schematic) |
| **4 architectures as icons** | ✅ panel c sub-row 1 | — |
| **3 task types as icons (classify / reconstruct / motion-gen) with complexity arrow** | ✅ panel c sub-row 2 | — |
| **Dynamic-drift acknowledgement (PIN motion @ W = 50)** | ✅ panel c hero footnote | §2.5 narrative + Extended Data Fig A6 |
| Hero recovery number "92 %" | ✅ panel c right | Numerically also in Table 2 |
| 16-cell recovery heatmap | ❌ | Fig. 3, Table 2 |
| Rank-vs-FAB-Weak bar chart | ❌ | Fig. 4 |
| Drift severity / probe pool sweeps | ❌ | Fig. 5 |
| Identifiability evidence (Clems N=8) | ❌ | Fig. 2 |
| Per-cell stat tests (p, Cohen's d) | ❌ | Fig. 3 / Fig. 4 captions |
| Hero trajectory line plot | ❌ | Fig. 3 (cross-arch panel grid) |
| Per-window motion-generation pose error MPJPE | ❌ | §2.5 / Extended Data Fig A6 |
| K-sweep / ε-sweep ablations | ❌ | §2.5 / Extended Data Fig A7-A8 |

## What changed (vs. earlier drafts)

**Round 1**: 4-panel layout with 16-cell heatmap, rank-anisotropy bars, hero trajectory — all duplicated downstream figures. Removed.

**Round 2**: 3-row narrative — diagnosis (a) / cure (b) / consequence (c). Panel c showed 4 architecture icons + tagline "2 task types". Hidden the §2.5 motion-generation contribution.

**Round 3**: Panel c expanded to a two-axis taxonomy (4 archs × 3 tasks). Three task icons were specified as hand-drawn vectors. No real data on the figure.

**Round 4** (this version): The "no result images at all" rule was too absolute. Now:

- **All three task icons in panel c are REAL DATA** — rendered by `scripts/render_task_icons.py`:
  - Classification: real Fashion-MNIST sample (a real T-shirt-style garment, 28×28 px)
  - Reconstruction: real Fashion-MNIST sample shown as input + reconstructed-with-noise pair
  - Motion generation: 3 real Yan-MSR-Action3D pose frames at indices 60/100/140, with **oracle (faint grey)** + **calibrated (FAB blue)** skeletons overlaid in the same panel — they visibly coincide, demonstrating motion recovery
- **Panel c hero block carries TWO numbers** instead of one:
  - Primary (large, FAB blue): **92 %** static deployment-gap closed (canonical Clem · Fashion-MNIST)
  - Secondary (smaller, neutral): **+ 0.55** motion-recovery fraction at *W* = 49 (PIN motion gen, MSR-Action3D, *N* = 30)
- These additions do NOT duplicate downstream figures because the *form* is fresh: pose-overlay icons (no downstream figure shows pose-by-pose snapshots), and quoted numbers (no downstream figure exists in PNG form for those single numbers).

## Status of components

| Component | Status |
|---|---|
| `Fig1_overview_design.md` (designer brief) | ✅ rewritten for 3-row narrative (diagnosis → cure → consequence) |
| `Fig1_wireframe.md` (coordinate reference) | ✅ rewritten for new 3-row layout |
| `cross_arch_recovery.json` | ⚠️ kept for prototype only — **not used in production figure** |
| `hero_trajectory_clem_fashion_sig020.json` | ⚠️ kept for prototype only — **not used in production figure** |
| Existing panels (`existing_panels/*.png`) | ⚠️ reference only — DO NOT embed in Fig 1 |
| Prototype `render_fig1_overview.py` | ❌ outdated; reflects the older 4-panel design with heatmap + bars + hero curves. **Do not use as-is.** Hand-build Fig 1 in Illustrator following the brief. |

## Designer kickoff

1. Read `Fig1_overview_design.md` end-to-end (~ 25 min). Pay particular attention to **§ 0 (the mandate), § 4 (panel b — the centerpiece), § 9 (common pitfalls)**.
2. Print `Fig1_wireframe.md` and keep it next to the workstation.
3. Open one of the existing-panel PNGs (e.g. `section23_unified_recovery_fashion.png`) for **aesthetic** reference only — line weights, whitespace discipline, palette restraint. Do NOT use these as content.
4. Open Illustrator at **183 × 145 mm** artboard, white background. Pull the 6-colour Fig 1 palette into the swatches panel.
5. Build panel **b** first (it's the centerpiece — sets visual tone for everything else).
6. Then **a**, then **c**.
7. Run the QC checklist (§ 8 of the brief). Treat any "no" as a blocker.

## Estimated time to publication-ready Fig 1

- 25 min — designer reads brief + wireframe
- 3 h — Pass 1: layout placement + skeleton schematic
- 4 h — Pass 2: panel-b polish (loop nodes, posterior emphasis, prior-feed bridge)
- 2 h — Pass 3: 4 architecture icons hand-drawn + hero "92 %" typesetting
- 1 h — Pass 4: QC, CVD test, SVG export
- **Total: ~ 1.25 days of focused design work**

## Source-data regeneration (only if needed)

```bash
cd /Users/fans/code/.claude/worktrees/clean-methodology
python docs/fig1_overview/scripts/extract_cross_arch_summary.py
python docs/fig1_overview/scripts/extract_hero_trajectory.py
```

## Caption (lives in the paper, not on the figure)

See `Fig1_overview_design.md` § 11 for the verbatim 218-word caption. Drop into `sn-article.tex` as Fig 1 caption.

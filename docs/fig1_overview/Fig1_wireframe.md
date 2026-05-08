# Fig. 1 — Wireframe quick-reference (1-page printable)

Concept-only overview. **No bar charts, no heatmaps, no result panels** — those live in Figs 3–5. Fig 1 carries diagnosis (a) → cure (b) → consequence (c) in one downward sweep.

## Canvas (183 × 145 mm, white background, 5 mm outer margin → content 173 × 135 mm)

```
(0,0)                                                                (183,0)
  ┌────────────────────────────────────────────────────────────────────┐
  │ a   ROW 1  DIAGNOSIS                          (5,5) → (178,33)     │
  │     left zone (chip)  │  centre (→ arrow)  │  right zone (gap)     │
  │                                                                    │
  ├────────────────────────────────────────────────────────────────────┤
  │ b   ROW 2  CURE  (the centerpiece)            (5,37) → (178,113)   │
  │     left col (FAB prior)  ║  right col (Bayesian loop)             │
  │                                                                    │
  ├────────────────────────────────────────────────────────────────────┤
  │ c   ROW 3  CONSEQUENCE                        (5,117) → (178,145)  │
  │     left ⅔ (4 arch icons + tagline)  │  right ⅓ ("92 %" hero)      │
  └────────────────────────────────────────────────────────────────────┘
                                                                  (183,145)
```

Vertical rhythm: row 1 = 28 mm, gutter 4 mm, row 2 = 76 mm, gutter 4 mm, row 3 = 28 mm.

---

## Letter labels

| Label | x (mm) | y (mm) | Style |
|---|---|---|---|
| a | 5 | 4 | Arial Bold 11 pt #1A1A1A |
| b | 5 | 36 | Arial Bold 11 pt #1A1A1A |
| c | 5 | 116 | Arial Bold 11 pt #1A1A1A |

---

## Panel **a** — DIAGNOSIS   (5, 5) → (178, 33)

### Left zone — chip + drift labels

| Element | x_centre | y_centre | Width | Height | Style |
|---|---|---|---|---|---|
| Chip outer rectangle | 28 | 19 | 22 | 16 | rounded 1.4 mm, 1.0 pt #1A1A1A border, white fill |
| Chip waveguide hairline 1 | (interior) | 17 | 22 | 0.3 | #999999 |
| Chip waveguide hairline 2 | (interior) | 19 | 22 | 0.3 | #999999 |
| Chip waveguide hairline 3 | (interior) | 21 | 22 | 0.3 | #999999 |
| Chip diagonal | (17, 14) → (39, 24) | — | — | — | 0.4 pt #999999 |
| Pigtail L1 | 14.5 | 17 | 4 | 0.6 | #666666 |
| Pigtail L2 | 14.5 | 21 | 4 | 0.6 | #666666 |
| Pigtail R1 | 41.5 | 17 | 4 | 0.6 | #666666 |
| Pigtail R2 | 41.5 | 21 | 4 | 0.6 | #666666 |
| In-chip text "PNN" | 28 | 19 | — | — | Arial Bold 7 pt #1A1A1A |
| Drift label "fabrication tolerance" | 28 | 7 | — | — | Regular 6.5 pt #666666 |
| Drift label "thermal crosstalk" | 43 | 19 | — | — | Regular 6.5 pt #666666 |
| Drift label "temporal drift" | 28 | 31 | — | — | Regular 6.5 pt **#D55E00** (warning accent) |
| Drift label "readout noise" | 13 | 19 | — | — | Regular 6.5 pt #666666 |

### Centre zone — connector arrow

| Element | xy | Length | Style |
|---|---|---|---|
| Arrow tail → head | (53, 19) → (60, 19) | 7 mm | 1.5 pt #1A1A1A, `arrowstyle='-|>'`, mutation_scale 14 |
| Sub-label "drift" | 56.5 | 24 | Arial Italic 6 pt #666666 |

### Right zone — widening-gap visualization

Plot box: (65, 9) → (165, 29), 100 × 20 mm, no spines except left + bottom hairlines.

| Element | Description |
|---|---|
| Y-axis hairline | (65, 9) → (65, 29), 0.4 pt #1A1A1A |
| X-axis hairline | (65, 29) → (165, 29), 0.4 pt #1A1A1A |
| Y-axis label | "accuracy" Regular 6.5 pt #666666, anchored (62, 19), rotated 90° |
| X-axis label | "deployment time →" Regular 6.5 pt #666666, anchored (165, 31), right-aligned |
| Oracle curve (dashed) | y = 12 (i.e. ~85 % of plot height), x ∈ [65, 165], 0.8 pt #1A1A1A, dashed 3-on / 3-off |
| Deployed curve | smooth analytic decay from (65, 12) to (165, 25); use `y = 12 + 13*(1 - exp(-3.5*(x-65)/100))`, 1.6 pt **#D55E00** |
| Gap shading | fill region between the two curves with **#D55E00 at 12 % opacity** |
| "deployment gap" callout | (135, 19), Arial Bold 8 pt **#D55E00** |
| Curve-end label "oracle" | (167, 12), Italic 6.5 pt #1A1A1A |
| Curve-end label "deployed" | (167, 25), Italic 6.5 pt #D55E00 |

---

## Panel **b** — CURE: the method   (5, 37) → (178, 113)

Column separator: vertical dashed line at **x = 65 mm**, y ∈ [37, 113], 0.4 pt #999999, dashed 3-on / 3-off.

### Left column — FAB prior derivation   x ∈ [5, 65], y ∈ [37, 113]

#### Header
| Element | xy | Style |
|---|---|---|
| H1 "Physics-informed FAB prior" | (35, 41) | Arial Bold 9 pt **#0072B2**, centred |
| Subtext "from device-level varFDTD" | (35, 45) | Italic 7 pt #666666, centred |

#### Stage 1 box — varFDTD
| Element | x_centre | y_centre | W × H | Style |
|---|---|---|---|---|
| Box | 35 | 55 | 30 × 11 | rounded 1.2 mm, 0.8 pt #1A1A1A, fill #FFFFFF |
| Text line 1 | 35 | 53 | — | "varFDTD library" Bold 7 pt #1A1A1A |
| Text line 2 | 35 | 56.5 | — | "directional couplers" Regular 6.5 pt #1A1A1A |
| Text line 3 | 35 | 58 | — | "phase shifters" Regular 6.5 pt #1A1A1A |

#### Arrow 1 (down)
| Element | xy | Style |
|---|---|---|
| Arrow shaft | (35, 61) → (35, 67) | 1.0 pt #1A1A1A, `arrowstyle='-|>'`, mutation_scale 9 |
| Side label "Monte-Carlo" | (40, 64) | Italic 6 pt #666666, left-aligned |

#### Stage 2 box — propagation
| Element | x_centre | y_centre | W × H | Style |
|---|---|---|---|---|
| Box | 35 | 73 | 30 × 11 | rounded 1.2 mm, 0.8 pt #1A1A1A |
| Text line 1 | 35 | 71 | — | "propagate tolerances" Bold 7 pt |
| Text line 2 | 35 | 74.5 | — | "Δw, Δh, Δgap, ..." Regular 6.5 pt |
| MC scatter cloud | (53, 73) | 6 × 4 | 15 random dots, 0.5 pt #0072B2, 60 % opacity |

#### Arrow 2 (down)
| Element | xy | Style |
|---|---|---|
| Arrow shaft | (35, 79) → (35, 87) | 1.0 pt #1A1A1A, `arrowstyle='-|>'` |
| Side label "moment-match" | (40, 83) | Italic 6 pt #666666 |

#### Stage 3 box — block-structured prior (the payoff)
| Element | x_centre | y_centre | W × H | Style |
|---|---|---|---|---|
| Box | 35 | 96 | 38 × 14 | rounded 1.2 mm, **2.0 pt #0072B2 border, fill #E8F2F9** |
| Text line 1 | 35 | 92 | — | "block-structured prior" Bold 7 pt **#0072B2**, centred |
| Mini-bar σ_θ | 27 | 99 | 3 × 1.5 | bar fill #0072B2 |
| Mini-bar σ_φ | 33 | 99 | 3 × 6 | bar fill #0072B2 |
| Sub-label σ_θ | 27 | 102 | — | "σ_θ\n0.095 rad" Bold 7 pt + Regular 5.5 pt #666666 |
| Sub-label σ_φ | 33 | 102 | — | "σ_φ\n1.81 rad" Bold 7 pt + Regular 5.5 pt #666666 |
| Vertical caption | 56 | 96 | — | "anisotropy that no\nflat prior captures" Italic 6.5 pt #666666, rotated 90° |

### Right column — Bayesian state inference loop   x ∈ [65, 178], y ∈ [37, 113]

#### Header
| Element | xy | Style |
|---|---|---|
| H1 "Bayesian state inference + control" | (121, 41) | Arial Bold 9 pt **#1A1A1A**, centred |
| Subtext "architecture-agnostic" | (121, 45) | Italic 7 pt #666666, centred |

#### Loop nodes (oval orbit centred at (121, 78), horizontal radius 35 mm, vertical radius 22 mm)

| # | Header | Math | x_centre | y_centre | W × H | Border |
|---|---|---|---|---|---|---|
| 1 | probe injection | y_t = h(z_t) + ν | 81 | 78 | 24 × 11 | 0.8 pt #1A1A1A |
| 2 | likelihood | p(y_t \| z_t) | 99 | 58 | 24 × 11 | 0.8 pt #1A1A1A |
| 3 | **posterior** | **q(z_t) ∝ p(y_t\|z_t) π_FAB(z_t)** | 143 | 58 | **36 × 16** | **2.0 pt #0072B2** |
| 4 | control update | u_t = f(μ̂_t) | 161 | 78 | 24 × 11 | 0.8 pt #1A1A1A |
| 5 | drift step | z_{t+1} = z_t + ξ_t | 121 | 98 | 24 × 11 | **1.0 pt #D55E00** |

Posterior box fill: **#E8F2F9** (the pale FAB tint). All other node fills: white.

#### Loop arrows (5 curved, clockwise)

All arrows: 1.2 pt **#666666**, `connectionstyle='arc3,rad=0.18'`, `arrowstyle='-|>'`, mutation_scale 9.

| Arrow | From | To |
|---|---|---|
| 1 → 2 | (89, 73) | (95, 64) |
| 2 → 3 | (109, 58) | (127, 58) |
| 3 → 4 | (157, 64) | (155, 73) |
| 4 → 5 | (151, 84) | (131, 95) |
| 5 → 1 | (110, 95) | (89, 84) |

#### Prior-feed bridge (the critical visual link across the column separator)

| Element | From | To | Style |
|---|---|---|---|
| Bridge arrow | (54, 92) (top-right of FAB stage-3 box) | (127, 52) (top-left of POSTERIOR node) | **1.5 pt #0072B2 dashed 4-on / 2-off**, `arrowstyle='-|>'`, mutation_scale 11 |
| Mid-arrow pill (white background label) | centred at (90, 72) | 14 × 5 mm rounded rectangle | 0.4 pt #0072B2 border, fill white |
| Pill text | (90, 72) | — | "π_FAB" Bold 7.5 pt **#0072B2**, centred |

#### Closing tagline (panel-bottom)

| Element | xy | Style |
|---|---|---|
| Text "Same loop. All architectures. No re-tuning." | (121, 110) | Arial **Bold-Italic** 7.5 pt #1A1A1A, centred |

---

## Panel **c** — CONSEQUENCE   (5, 117) → (178, 145)

Two-axis taxonomy on the left + hero number on the right. **Two icon rows** (architectures + tasks) — reducing to one row hides the §2.5 motion-generation contribution.

### Left two-thirds — 4 archs × 3 tasks taxonomy   x ∈ [5, 118], y ∈ [117, 145]

#### Sub-row 1 — Architectures (top, y_centre = 122)

Category header at far left:

| Element | xy | Style |
|---|---|---|
| "ARCH" header | (5, 121) | Bold 6.5 pt #666666, anchored left |

Four architecture icons, each 12 × 8 mm, drawn in 0.5 pt #1A1A1A on white fill — NO architecture-specific colour:

| # | Label | x_centre | y_centre | Visual |
|---|---|---|---|---|
| 1 | Clements | 18 | 122 | tilted-rectangular MZI mesh: 4 input lines (left), 4 output (right), 6 interferometer elements in 3 columns |
| 2 | Reck | 36 | 122 | triangular MZI mesh: 4-port staircase of interferometers descending top-left → bottom-right |
| 3 | MRR | 54 | 122 | 3 small ring resonators with bus waveguides above and below |
| 4 | PIN | 72 | 122 | rounded-rectangle blob with 4 input pigtails and 1 vertical antenna-like element on top |

| Element | xy | Style |
|---|---|---|
| Icon-1 label "Clements" | (18, 130) | Arial Bold 6.5 pt #1A1A1A, centred |
| Icon-2 label "Reck" | (36, 130) | Arial Bold 6.5 pt #1A1A1A, centred |
| Icon-3 label "MRR" | (54, 130) | Arial Bold 6.5 pt #1A1A1A, centred |
| Icon-4 label "PIN" | (72, 130) | Arial Bold 6.5 pt #1A1A1A, centred |

#### Sub-row 2 — Tasks (bottom, y_centre = 137)

Category header at far left:

| Element | xy | Style |
|---|---|---|
| "TASK" header | (5, 136) | Bold 6.5 pt #666666, anchored left |

Three task icons, each 12 × 8 mm. **All three are real-data renderings** — embed the PDFs from `source_data/task_icons/`.

| # | Label | x_centre | y_centre | Source PDF | Content |
|---|---|---|---|---|---|
| 1 | Classification | 22 | 137 | `task_icon_classify.pdf` | Real Fashion-MNIST sample (T-shirt-style garment), greyscale gray-r colormap |
| 2 | Reconstruction | 47 | 137 | `task_icon_recon.pdf` | Real Fashion-MNIST sample shown as input + reconstructed-with-noise pair (two sub-panels with tiny "input" / "reconstructed" sub-labels in 5 pt grey) |
| 3 | Motion generation | 72 | 137 | `task_icon_motion_gen.pdf` | Real Yan-MSR-Action3D pose data: 3 frames (60/100/140) with **oracle (grey, 2.4 pt, alpha 0.55)** + **calibrated (FAB blue #0072B2, 1.4 pt, alpha 0.95)** skeletons overlaid — the two visibly coincide, demonstrating motion recovery |

| Element | xy | Style |
|---|---|---|
| Icon-1 label "Classification" | (22, 145) | Arial Bold 6.5 pt #1A1A1A, centred |
| Icon-2 label "Reconstruction" | (47, 145) | Arial Bold 6.5 pt #1A1A1A, centred |
| Icon-3 label "Motion generation" | (72, 145) | Arial Bold 6.5 pt #1A1A1A, centred |

#### Complexity arrow (under the task labels)

| Element | xy | Style |
|---|---|---|
| Arrow shaft | (15, 148) → (79, 148) | 0.5 pt #666666, `arrowstyle='->'`, mutation_scale 6 |
| Above-arrow text "increasing complexity" | (47, 147.2) | Arial Italic 5.5 pt #666666, centred |

> **Note on vertical budget**: panel c is 28 mm tall, content runs y ∈ [117, 145]. The complexity-arrow at y = 148 actually sits 3 mm BELOW the panel bottom — this is a deliberate design choice making the arrow extend slightly into the figure margin to keep panel c proper from feeling cramped. If the canvas height is tight, drop the complexity arrow and rely on left-to-right order of icons to imply progression.

### Right one-third — hero number block   x ∈ [122, 178], y ∈ [117, 148]

Two stacked stat blocks: primary (static) at top, secondary (dynamic) below, separated by 1 mm whitespace.

#### Primary hero — static-drift recovery

| Element | x | y | Style |
|---|---|---|---|
| Big number "**92 %**" | 122 (left edge) | 124 (top of glyph) | Arial Bold **28 pt #0072B2**, kerning −15 |
| Line 1 "of static deployment gap" | 122 | 130 | Regular 7.5 pt #1A1A1A |
| Line 2 "**closed**" | 122 | 134 | Bold 7.5 pt #1A1A1A |
| Footnote | 122 | 138 | "(canonical Clem · Fashion-MNIST classifier, *N* = 8)" Italic 6 pt #666666 |

#### Secondary hero — dynamic-drift motion recovery

| Element | x | y | Style |
|---|---|---|---|
| Number "**+ 0.55**" | 122 (left edge) | 142 (top of glyph) | Arial Bold **14 pt #1A1A1A** — NOT FAB blue, kept neutral so primary hero dominates |
| Inline label (right of number) | 140 | 144 | "motion-recovery fraction at *W* = 49" Regular 6.5 pt #1A1A1A |
| Footnote | 122 | 148 | "(PIN motion gen, MSR-Action3D, *N* = 30)" Italic 5.5 pt #666666 |

> **Visual ratio rule**: 28 pt vs 14 pt = 2× ratio. Primary hero must visibly dominate. If the designer is tempted to make "+ 0.55" larger or coloured, that breaks the visual hierarchy — keep it neutral and small.

The 3-bar FAB > Weak > NoPrior sparkline from earlier drafts is **removed** (would duplicate Fig 4 in miniature). All extra visual weight goes into the prior-feed bridge in panel b instead.

---

## One-line sanity check after layout

> If you can squint at this figure for **5 seconds** and walk away with:
>
> - "PNNs drift" (panel a)
> - "FAB prior feeds a Bayesian loop" (panel b)
> - "4 architectures × 3 tasks (classify → reconstruct → motion gen), 92 % recovery" (panel c)
>
> then the figure is right. If your eye can't find a single dominant element on row 2, **the POSTERIOR node needs more visual weight**. If panel c reads as "just architectures" or "just one task type", **the second icon row is too small or absent**.

---

## Forbidden in any panel

| ❌ | Why |
|---|---|
| Bar chart with axes | Lives in Fig 4 |
| Heatmap of cells | Lives in Fig 3 |
| Drift-severity sweep curve | Lives in Fig 5 |
| Architecture-specific colours (green / purple / vermilion-arch) | Reserved for downstream figures |
| p-values or Cohen's d on the figure | Live in Fig 3 / Fig 4 captions |
| Drop shadows, gradients, 3-D extrusions | Photoshop treatment, not Nature |
| More than 5 distinct font sizes | Inventory the SVG and prune |
| Centre-aligned hero "92 %" | Left-alignment reads more confident |

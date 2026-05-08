# Figure 1 — Designer Brief

> **What you are making**: A Nature-style **conceptual overview** for a paper on physics-informed Bayesian calibration of photonic neural networks. The figure must read like a *Nature* Fig 1 — generous whitespace, restrained typography, one bold accent colour, schematic-dominant.
>
> **Result-inclusion policy**: Fig 1 *can* carry real data and small results — but only in **forms that do not duplicate any downstream figure**. Specifically:
> - The 3 task-type icons in panel **c** are **real data** (Fashion-MNIST sample, real input/reconstructed image pair, and real Yan-MSR-Action3D pose frames) — this is a *fresh* presentation form. The same data is referenced in Fig 3 and Extended Data Fig A6 only as part of *trajectories* and *MPJPE-vs-window plots*, never as raw samples.
> - The motion-generation icon overlays the **oracle** (faint grey) + **calibrated** (FAB blue) poses across 3 frames, providing a compact visual proof that calibration recovers the motion — a presentation form not used anywhere downstream.
> - Hero numbers (92 % static recovery, +0.55 dynamic motion-recovery at *W* = 49) are quoted as text only; no chart of those numbers appears on Fig 1.
>
> **Forbidden duplications**: 16-cell heatmap, rank-anisotropy bar chart, drift-severity sweeps, multi-window trajectory grids — these are images that already exist in Figs 3, 4, 5. Fig 1 must NOT reproduce those PNGs.
>
> **Editable file**: deliver Adobe Illustrator (.ai) or Inkscape (.svg). Export PDF (vector) and PNG (600 dpi).

---

## 0. The mandate (read first)

Three questions must each be answered in **under 5 seconds of glance time**:

| Question | Answered by | NOT answered by |
|---|---|---|
| Why does this matter? | Panel **a** — the deployment gap visualised as a widening curve | Showing recovery numbers (those live in Fig 3 / Fig 4) |
| How does the method work? | Panel **b** — the centerpiece: FAB prior + Bayesian loop schematic | Showing the 16-cell coverage matrix (lives in Fig 3) |
| What is the importance? | Panel **c** — taxonomy of 4 photonic primitives × 3 task types (classification → reconstruction → motion generation) + one bold "hero" recovery number + a dynamic-drift acknowledgement | Showing rank-anisotropy bars (lives in Fig 4) or stability sweeps (Fig 5) |

If a panel includes a bar chart, a heatmap, a multi-cell trajectory grid, or a stat-test result, **it duplicates a downstream figure and must be removed**.

**Crucial scope claim:** the paper covers **three task families with escalating complexity**:

1. **Classification** — discrete 10-class output (MNIST, Fashion-MNIST)
2. **Image reconstruction** — continuous 784-dimensional regression (MNIST, Fashion-MNIST)
3. **Sequential motion generation** — autoregressive 120-frame skeleton synthesis under dynamic window-by-window drift (PIN hybrid mesh on the MSR-Action3D benchmark, the §2.5 contribution)

Panel **c** must visualise all three task types as iconography. **Reducing to "2 tasks" hides the most complex contribution** (sequential motion generation) and underplays the paper's novelty.

The aesthetic target is *Nature* / *Nature Computational Science* Fig 1 — clean, almost calm; never busy. Whitespace is content. The reader's eye should travel: **diagnosis → cure → consequence** in one downward sweep.

---

## 1. Brand consistency (paper-wide)

The other figures (`section23_*`, `section25_*`) use the **Wong / Okabe-Ito CVD-safe palette**. Fig 1 inherits this palette but uses a *much smaller subset* — overview figures should rely on contrast, not on a colour rainbow.

### 1.1 Restricted Fig 1 palette (use only these 6 colours)

| Role | Hex | Where it appears in Fig 1 only |
|---|---|---|
| Primary text + outlines | **#1A1A1A** (near-black) | Body text, primary borders, oracle reference line |
| Secondary text + neutral lines | **#666666** | Subtitles, secondary arrows, axis ticks |
| Background neutral | **#F4F4F4** | Optional pale backdrop on row separators |
| **Accent — FAB blue (the hero colour)** | **#0072B2** | Hero number, posterior-loop emphasis, the "method-on" highlight |
| Drift-warning accent | **#D55E00** (vermilion) | Deployment-gap shading, the one drift arrow that signals "the unknown" |
| Pale FAB tint | **#E8F2F9** | Posterior emphasis fill, accent backdrops |

**Forbidden in Fig 1:** Reck green, MRR purple, PIN vermilion, orange, yellow. Architecture-specific colours appear in Fig 3 onward — Fig 1 treats all architectures uniformly via icons (see panel c).

### 1.2 Reference imagery in `existing_panels/`

These exist in the package but are **only inspirational** — Fig 1 should NOT include any of them as embedded subpanels. Read them for line-weight discipline and CI-shading style only:

- `section23_unified_recovery_fashion.png` → trajectory aesthetic
- `section23_rank_vs_fabweak_correlation.png` → bar style (DO NOT reproduce in Fig 1)
- `fig_c4_prior_derivation.png` → the only embeddable raster: **panel a's σ_θ vs σ_φ block bar** is small enough to import as a tiny icon in panel b

---

## 2. Canvas & narrative

### 2.1 Canvas

- Width: **183 mm** (Nature double-column)
- Height: **145 mm** (slightly taller than 1:√2 — vertical-narrative friendly)
- Background: pure white (#FFFFFF)
- Outer margin: 5 mm on all sides → content area 173 × 135 mm

### 2.2 Three-row narrative (top → bottom)

```
┌──────────────────────────────────────────────────────────────────────┐
│  ROW 1  (a) DIAGNOSIS                                ~ 28 mm tall    │
│  ─ chip + 4 drift sources ─ widening accuracy gap ─                  │
├──────────────────────────────────────────────────────────────────────┤
│  ROW 2  (b) CURE   — the centerpiece                ~ 76 mm tall    │
│  ─ FAB prior derivation (left) → Bayesian state inference loop ─     │
├──────────────────────────────────────────────────────────────────────┤
│  ROW 3  (c) CONSEQUENCE                              ~ 28 mm tall    │
│  ─ 4 architecture icons + tagline + ONE hero number ─                │
└──────────────────────────────────────────────────────────────────────┘
```

Vertical proportions: **22 % / 56 % / 22 %**. Row 2 is dominant — it carries the method, which is the paper's contribution. Rows 1 and 3 frame it. Row gutters: 4 mm each (subtle hairline #F4F4F4 0.3 pt separator optional, OFF by default — let whitespace do the work).

### 2.3 Reading rhythm

The figure has a **single dominant element**: the 5-node Bayesian loop in the centre of row 2. Every other element is supporting visual chorus. If a colleague says "I don't know what to look at first" → the figure has too many strong elements; demote everything except the loop.

---

## 3. Panel **a** — DIAGNOSIS   [173 × 28 mm]

The reader sees: a deployed PNN; four drift sources strike it; accuracy decays. **No method shown yet** — this panel is pure problem statement.

### 3.1 Composition

Three zones, left-to-right, separated by clear whitespace (no rules):

| Zone | Width | Content |
|---|---|---|
| Left zone | 50 mm | PNN chip schematic + 4 drift labels |
| Centre zone | 8 mm | Single bold arrow `⟶` connecting cause to effect |
| Right zone | 115 mm | Widening-gap visualization |

### 3.2 Left zone — chip + drift sources

#### Chip
- Centre at (28, 14) mm
- Outer rectangle: 22 × 16 mm, rounded radius 1.4 mm
- Border 1.0 pt #1A1A1A, fill #FFFFFF (clean white — chip should look engineered, not friendly)
- Inside: 3 horizontal hairlines (0.3 pt #999999) at y-offsets ±0, ±4 mm — suggests waveguide rows
- A single thin diagonal line (0.4 pt #999999) crossing the chip — suggests interferometer routing
- Two pigtail waveguides on each side: 4 mm long, 0.6 pt #666666

#### Caption inside chip
- "PNN" in Arial Bold 7 pt, centred, #1A1A1A

#### Four drift labels (NO arrows in this version — the chip is hit, not approached)

Position: 4 small text blocks just OUTSIDE the chip, at the four cardinal directions. Each is a single-line label in Arial Regular 6.5 pt #666666. No icons, no arrows. The visual logic: drift is *ambient*, not directional.

| Label | Position relative to chip centre |
|---|---|
| "fabrication tolerance" | (0, +12) — above |
| "thermal crosstalk" | (+15, 0) — right |
| "temporal drift" | (0, −12) — below; this single label is **#D55E00** (the warning accent) |
| "readout noise" | (−15, 0) — left |

The vermilion "temporal drift" label is the one accent — readers' eyes catch on it without seeing why. It plants the seed for the gap shading on the right side of the panel.

### 3.3 Centre zone — connector

A single right-pointing arrow `⟶` at (53, 14):
- Length 6 mm, line 1.5 pt #1A1A1A, head with `arrowstyle='-|>'`, mutation_scale 14
- Below it: tiny text "drift" Arial Italic 6 pt #666666, centred under the arrow

This arrow is **the only directional element on this panel**. Its weight (1.5 pt) makes it visually heavier than any other line in the row → the eye follows it.

### 3.4 Right zone — widening gap

A clean abstract curve plot, NOT a real data trace. The point is conceptual, not quantitative.

#### Axes
- Plot box 100 × 20 mm, anchored at (65, 4) mm
- No spines visible; only a left vertical hairline (0.4 pt #1A1A1A) and a bottom hairline (0.4 pt #1A1A1A)
- Tick marks: NONE
- Tick labels: NONE
- Y-axis label: "accuracy" Arial Regular 6.5 pt #666666, rotated 90°, anchored 2 mm left of axis
- X-axis label: "deployment time →" Arial Regular 6.5 pt #666666, anchored below axis, right-aligned

#### Two curves
- **Oracle (target)**: dashed (3-on / 3-off), 0.8 pt #1A1A1A, horizontal at y ≈ 0.85 of plot height
- **Deployed (uncalibrated)**: solid, 1.6 pt **#D55E00**, smoothly decaying from y ≈ 0.85 at x = 0 to y ≈ 0.20 at x = 1.0. **Use a smooth analytic curve** (e.g. `y = 0.85 - 0.65*(1 - exp(-3.5*x))`) — this is a concept curve, not data.

#### Shaded gap region
- Region between the two curves filled with **#D55E00 at 12 % opacity**
- A single bold callout inside the shaded region:
  - Text: **"deployment gap"** in Arial Bold 8 pt **#D55E00**
  - Position: x ≈ 70 % of plot width, y ≈ 50 % of vertical band thickness
  - Right-side terminus: a small arrow (0.5 pt #D55E00) pointing to the widest part of the band

#### Curve-end labels
- "oracle" label at the right end of the dashed line, Arial Italic 6.5 pt #1A1A1A, with 0.5 mm horizontal padding
- "deployed" label at the right end of the vermilion curve, Arial Italic 6.5 pt #D55E00

### 3.5 What NOT to put on panel a

- ❌ Numeric tick values
- ❌ Multiple drift-source icons (chip itself carries the iconography)
- ❌ Per-drift-source arrows (visually busy; the single connector arrow is enough)
- ❌ Any reference to FAB / Weak / NoPrior — they belong to panel b/c
- ❌ A legend
- ❌ Any data-derived numbers (deployment-gap is shown qualitatively, not as "0.71 → 0.29")

---

## 4. Panel **b** — CURE: the method   [173 × 76 mm — the centerpiece]

This panel is the figure's centre of gravity. It contains the method *in its entirety*. Two columns, separated by a single vertical hairline at x = 60 mm (0.4 pt #999999, dashed 3-on / 3-off).

### 4.1 Left column — FAB prior derivation   [50 × 76 mm]

A vertical, top-to-bottom flow that explains where the FAB prior comes from. Reads like a recipe.

#### Header
- Position: top-left of column, y = 4 mm
- Text: "Physics-informed FAB prior" in Arial Bold 9 pt **#0072B2**
- Subtext (1 mm below): "from device-level varFDTD" Arial Italic 7 pt #666666

#### Stage 1 — varFDTD library
- Box at (28, 18), 30 × 11 mm, rounded 1.2 mm, 0.8 pt #1A1A1A border, white fill
- Inside, 3 lines of text (centred):
  - Line 1: "varFDTD library" Bold 7 pt
  - Line 2: "directional couplers" Regular 6.5 pt
  - Line 3: "phase shifters" Regular 6.5 pt
- Below the box, a tiny graphical hint (3-row dot grid, 0.4 pt #666666, ~ 4 × 3 mm, mid-grey) representing the LUT

#### Connecting arrow 1
- From (28, 24) → (28, 30), straight, 1.0 pt #1A1A1A, mutation_scale 9, `arrowstyle='-|>'`
- Tiny text to the right of the arrow shaft: "Monte-Carlo" Italic 6 pt #666666

#### Stage 2 — propagation
- Box at (28, 36), 30 × 11 mm, same style
- Inside:
  - Line 1: "propagate tolerances" Bold 7 pt
  - Line 2: "Δw, Δh, Δgap, ..." Regular 6.5 pt
- Right of box, a faint scatter cloud (15 dots in a 6 × 4 mm field, 0.5 pt #0072B2, 60 % opacity) — represents MC samples

#### Connecting arrow 2
- From (28, 42) → (28, 50), straight, 1.0 pt #1A1A1A
- Tiny text right of arrow: "moment-match" Italic 6 pt #666666

#### Stage 3 — block-structured prior (the payoff)
- Box at (28, 58), 38 × 14 mm, rounded 1.2 mm
- **Border 1.6 pt #0072B2** (this is the emphasis box — the prior IS the contribution)
- **Fill #E8F2F9** (the pale FAB tint)
- Inside:
  - Line 1: "block-structured prior" Bold 7 pt #0072B2
  - Line 2 (below): two side-by-side stacks, each 8 mm wide:
    - Left mini-bar: small bar at height 1.5 mm labelled "σ_θ" (Bold 7 pt), with subtext "0.095 rad" Regular 5.5 pt #666666
    - Right mini-bar: tall bar at height 6 mm labelled "σ_φ" (Bold 7 pt), with subtext "1.81 rad" Regular 5.5 pt #666666
  - The visual ratio (1.5 : 6) makes "σ_θ ≪ σ_φ" *visible* without needing to read the text

#### Side caption (stage 3 only, runs vertically along the right edge of the box)
- Text: "anisotropy that no\nflat prior captures"
- Style: Arial Italic 6.5 pt #666666, rotated 90°, anchored just outside the box's right edge

### 4.2 Right column — Bayesian state inference loop   [113 × 76 mm]

The visual showpiece. A clean five-node loop with the posterior as the visual anchor. **Generous whitespace inside this column** — do not crowd.

#### Header (column-top)
- Position: top of right column, y = 4 mm
- Text: "Bayesian state inference + control" Arial Bold 9 pt **#1A1A1A**
- Subtext (1 mm below): "architecture-agnostic" Arial Italic 7 pt #666666

#### Loop topology

The 5 nodes are placed in an **oval orbit** centred at (118, 42) mm, with a horizontal radius 35 mm and a vertical radius 22 mm. Clockwise order: probe → likelihood → posterior → control → drift → (back to probe).

| Node | Centre xy (mm) | Box width × height | Header (Bold 7 pt) | Math (Italic 6 pt, line 2) |
|---|---|---|---|---|
| 1. probe injection | (78, 42) | 24 × 11 | probe injection | y_t = h(z_t) + ν |
| 2. likelihood | (96, 22) | 24 × 11 | likelihood | p(y_t \| z_t) |
| 3. **POSTERIOR** | (140, 22) | 36 × 16 | **posterior**  | **q(z_t) ∝ p(y_t\|z_t) π_FAB(z_t)** |
| 4. control update | (158, 42) | 24 × 11 | control update | u_t = f(μ̂_t) |
| 5. drift step | (118, 62) | 24 × 11 | drift step | z_{t+1} = z_t + ξ_t |

#### Node styling

| Node | Fill | Border | Border weight |
|---|---|---|---|
| 1, 2, 4 | #FFFFFF | #1A1A1A | 0.8 pt |
| 3 (posterior — emphasis) | **#E8F2F9** | **#0072B2** | **2.0 pt** |
| 5 (drift — warning accent) | #FFFFFF | **#D55E00** | 1.0 pt |

The POSTERIOR box must visually dominate — make it 50 % larger than the other nodes. Optionally add a subtle drop-glow (3 mm radial blur of #0072B2 at 8 % opacity behind the box) to suggest "this is the active node". Use sparingly — Nature figures shy from Photoshop effects.

#### Loop arrows
- 5 curved arrows connecting node-to-node clockwise
- Style: `connectionstyle='arc3,rad=0.18'`, 1.2 pt **#666666**, `arrowstyle='-|>'`, mutation_scale 9
- Each arrow's head touches the destination box border, not the centre
- Arrow shafts must NOT cross any box

#### Prior-feed connection (the bridge across the column separator)
- A single horizontal arrow from the top-right corner of the FAB stage-3 box (left column) to the top-left of the POSTERIOR node (right column)
- Length ≈ 56 mm
- Style: 1.5 pt **#0072B2**, dashed (4-on / 2-off), `arrowstyle='-|>'`, mutation_scale 11
- Mid-arrow label, white background pill (rounded rectangle, 14 × 5 mm, 0.4 pt #0072B2 border):
  - Text: "π_FAB" Arial Bold 7.5 pt **#0072B2** centred

This dashed blue arrow is **the visual bridge** that makes the figure cohesive — without it, the two columns feel disconnected. With it, the reader's eye traces: derive prior → feed into Bayesian core.

#### Caption below loop (centred at x = 118, y = 72)
- Text: "Same loop. All architectures. No re-tuning."
- Style: Arial Bold-Italic 7.5 pt #1A1A1A
- This single sentence carries the architecture-agnostic claim

---

## 5. Panel **c** — CONSEQUENCE   [173 × 28 mm]

Two zones. Left two-thirds = **two-axis scope taxonomy** (architectures × tasks). Right one-third = single bold "hero number". The taxonomy has TWO equal-weight rows because **the contribution is double-axed**: one calibration framework spans (i) every photonic primitive and (ii) tasks of escalating complexity (discrete classification → continuous reconstruction → autoregressive sequential motion generation).

### 5.1 Left two-thirds — 4 archs × 3 tasks taxonomy   [115 × 28 mm]

Two parallel mini-rows, each a row of black-and-white iconography. **Both rows MUST be present** — collapsing to "4 archs × 2 tasks" hides the §2.5 motion-generation contribution, which is the most novel task in the paper.

#### Sub-row 1 — Architectures (top, y = 119)

A small all-caps category header sits at the very left:

- Text: "ARCH" Arial Bold 6.5 pt **#666666**, anchored at (5, 121)

Then 4 architecture icons in a row, equally spaced:

- 4 icons, each 12 × 8 mm, centred at x ∈ {18, 36, 54, 72} mm, y = 122 mm
- 6 mm horizontal whitespace between icons
- Below each icon: text label centred, Arial Bold 6.5 pt #1A1A1A, at y = 130 mm

| # | Label | Visual content | Stroke |
|---|---|---|---|
| 1 | **Clements** | tilted-rectangular MZI mesh: 4 input lines on left, 4 output lines on right, 6 small interferometer elements in 3 columns | 0.5 pt #1A1A1A |
| 2 | **Reck** | triangular MZI mesh: 4-port topology with staircase of interferometers descending top-left → bottom-right | 0.5 pt #1A1A1A |
| 3 | **MRR** | a row of 3 small ring resonators with bus waveguides above and below | 0.5 pt #1A1A1A |
| 4 | **PIN** | rounded-rectangle blob with 4 input pigtails and 1 vertical antenna-like element on top suggesting hybrid I/O | 0.5 pt #1A1A1A |

#### Sub-row 2 — Tasks (bottom, y = 134)

A second small all-caps category header at the very left:

- Text: "TASK" Arial Bold 6.5 pt **#666666**, anchored at (5, 136)

Then 3 task icons in a row, with a thin "complexity progression" arrow underneath. **All three icons are rendered from real data** by the script `scripts/render_task_icons.py` and saved as PDF/PNG in `source_data/task_icons/`. Embed the PDF versions for vector quality.

- 3 icons, each 12 × 8 mm, centred at x ∈ {22, 47, 72} mm, y = 137 mm
- Larger horizontal whitespace (13 mm between icons) — this row has fewer icons so it should breathe
- Below each icon: text label centred, Arial Bold 6.5 pt #1A1A1A, at y = 145 mm

| # | Label | Source file (real data) | Content |
|---|---|---|---|
| 1 | **Classification** | `task_icons/task_icon_classify.pdf` | A real Fashion-MNIST training sample (sample index 3 — a T-shirt-style silhouette). 28×28 px greyscale, gray-r colormap so the garment reads as dark on light. |
| 2 | **Reconstruction** | `task_icons/task_icon_recon.pdf` | A real Fashion-MNIST sample (index 7 — a coat/sweater) with two side-by-side panels: input image + reconstructed-with-noise version. Tiny "input" / "reconstructed" sub-labels in 5 pt grey above each panel. |
| 3 | **Motion generation** | `task_icons/task_icon_motion_gen.pdf` | **Real Yan-MSR-Action3D pose data** from `pose_seq_s10835_eps5_W5.npz` (cached on disk). 3 frames at indices 60/100/140 (action lift / peak / settle phases). Each frame shows: **oracle skeleton** in 2.4 pt **#666666** (grey, alpha 0.55), behind; **calibrated skeleton** in 1.4 pt **#0072B2** (FAB blue, alpha 0.95), in front. The two skeletons VISIBLY OVERLAP — that's the result. Hip-centred per-frame; xy projection. 20-joint MSR-Action3D topology. |

**Why icon 3 doubles as a result.** The oracle/calibrated overlay is the figure's only embedded "result image" — a compact visual proof that the FAB-Bayesian framework recovers a 120-frame skeleton sequence under dynamic drift. This presentation form (overlaid stick figures) does not appear anywhere downstream: §2.5 / Extended Data Fig A6 shows MPJPE-vs-window line plots, not pose-by-pose snapshots. So this is a fresh visualization and not duplicate imagery.

#### Complexity arrow (under task row)

Single thin arrow running underneath the 3 task labels, indicating progression:

- Position: y = 148 mm, x ∈ [22, 72]
- Style: 0.5 pt #666666, `arrowstyle='->'`, mutation_scale 6
- Text above the arrow shaft (centred at x=47, y=147): "increasing complexity" Arial Italic 5.5 pt #666666
- This single visual cue tells the reader *the task list is ordered by hardness*

#### Architecture-by-architecture rules

All 4 arch icons + all 3 task icons must:

- Use only **#1A1A1A** / **#666666** strokes and **#FFFFFF** fills (NO architecture-specific colour — Fig 1 treats them uniformly; colour-coding lives in Fig 3 onward)
- Sit on their respective horizontal baselines
- Have similar visual weight (total-ink within ± 20 % across same-row siblings)
- Be drawn at the SAME zoom within their row

#### Tagline (under both sub-rows, centred at x = 60, y = 152 — but wait, this exceeds 28 mm panel height)

Drop the tagline — the two-row taxonomy + complexity arrow already carry the scope claim. Adding a third text element would over-fill the panel. **No tagline below the icon rows in this version.**

The deployment-regime claim (static + dynamic drift) is folded into the hero block on the right (§ 5.2) so it doesn't double-encode.

### 5.2 Right one-third — hero numbers (one big + one small)   [55 × 28 mm]

Two real result numbers — one for the static-drift headline, one for the dynamic-drift contribution. The big number is the visual hero; the smaller one prevents the static-drift framing from over-dominating and signals task diversity.

#### Layout
- Anchored to the right of the panel
- Two stacked stat blocks, both left-aligned, separated by 1 mm of whitespace
- Letter "c" of panel **c** is positioned 0 mm above this block's top edge

#### Primary hero — static-drift recovery
- Big number "**92 %**": Arial **Bold** 28 pt **#0072B2**, kerning −15, top of glyph at (122, 119)
- Sub-line 1: "of static deployment gap" Arial Regular 7.5 pt #1A1A1A, baseline at (122, 130)
- Sub-line 2: "**closed**" Arial Bold 7.5 pt #1A1A1A, baseline at (122, 134)
- Footnote: "(canonical Clem · Fashion-MNIST classifier, *N* = 8)" Arial Italic 6 pt #666666, baseline at (122, 138)

#### Secondary hero — dynamic-drift motion recovery
- Big number "**+ 0.55**": Arial **Bold** 14 pt **#1A1A1A** (NOT FAB blue — secondary to primary), top of glyph at (122, 142)
- Sub-line 1: "motion-recovery fraction at *W* = 49" Arial Regular 6.5 pt #1A1A1A, baseline at (140, 144)  *(arranged horizontally to the right of "+ 0.55", not stacked below — saves vertical space)*
- Footnote: "(PIN motion gen, MSR-Action3D, *N* = 30)" Arial Italic 5.5 pt #666666, baseline at (122, 148)

> **Visual weight rule**: the primary hero "92 %" must be ~ 2× the size of "+ 0.55" so the eye lands first on the static result. The dynamic number is a *qualifier*, not a co-equal hero.

#### What if the designer wants to remove "+ 0.55"?

Acceptable fallback: replace "+ 0.55" with the italic line "+ dynamic drift on PIN motion generation (*W* = 50)" Arial Italic 6 pt #666666. This is sparser but loses the explicit dynamic-result number. Default to keeping "+ 0.55"; only fall back if vertical space is tight after panel c is laid out at full size.

#### Forbidden in the hero block

- ❌ Sparklines (the previous-draft 3-bar FAB > Weak > NoPrior sparkline is removed — it would duplicate Fig 4's bar chart in miniature)
- ❌ A FOURTH number (e.g. p-value, Cohen's d) — those live in Fig 4 captions
- ❌ Centre-alignment (left-alignment reads more confident at this scale)
- ❌ Coloured "+0.55" — leave it black so it visually subordinates to the FAB-blue 92 %

### 5.3 Forbidden in panel c

- ❌ Bar charts with axes (Fig 4's territory)
- ❌ Heatmaps (Fig 3's territory)
- ❌ Architecture-specific colours on icons (defer to Fig 3)
- ❌ Statistical test results, p-values, Cohen's d (those live in Fig 3 / Fig 4 captions)
- ❌ Any numeric result other than the hero "92 %", "W = 50" footnote, and the four scope numbers (which appear NOT here but in the caption — see § 11)
- ❌ Listing the 3 datasets (MNIST + Fashion-MNIST + MSR-Action3D) on the figure — defer to caption

---

## 6. Style guide

### 6.1 Typography (5 levels max)

| Level | Use | Font + weight | Size | Colour |
|---|---|---|---|---|
| Display | Hero number "92 %" | Arial Bold | 32 pt | #0072B2 |
| H1 | Panel headers ("Physics-informed FAB prior", "Bayesian state inference + control") | Arial Bold | 9 pt | #0072B2 (FAB) or #1A1A1A |
| H2 | Node headers, in-icon labels, scope numbers | Arial Bold | 7-8 pt | #1A1A1A |
| Body | Supporting text, subtitles, sub-labels | Arial Regular | 6.5-7.5 pt | #1A1A1A or #666666 |
| Italic | Math, captions, taglines | Arial Italic | 6-7 pt | #666666 |

**Rules:**
- No more than **5 distinct font sizes** anywhere in the figure
- All sizes are even-mm friendly: 6 / 6.5 / 7 / 7.5 / 8 / 9 / 32 — nothing in between
- No italic + bold combinations except for the centerpiece tagline ("Same loop. All architectures. No re-tuning.")
- No underlined text anywhere
- All-caps is reserved for nothing in this figure

### 6.2 Lines & strokes

| Element | Weight (pt) | Colour | Style |
|---|---|---|---|
| Primary box borders | 0.8 | #1A1A1A | solid |
| Posterior emphasis box border | 2.0 | #0072B2 | solid |
| Drift-step warning border | 1.0 | #D55E00 | solid |
| Node-to-node loop arrows | 1.2 | #666666 | curved `arc3,rad=0.18` |
| Prior-feed bridge arrow (across columns) | 1.5 | #0072B2 | dashed 4-on / 2-off |
| Diagnosis connector "→" arrow | 1.5 | #1A1A1A | solid |
| Inside-chip waveguides | 0.6 | #999999 | solid |
| Concept curves (panel a) | 0.8-1.6 | varies | varies |
| Tick hairlines | 0.4 | #1A1A1A | solid |
| Column separator (panel b centre) | 0.4 | #999999 | dashed 3-on / 3-off |

### 6.3 Whitespace & rhythm

- Outer margin: 5 mm
- Row gutter: 4 mm (use whitespace, not separator rules)
- Inter-element spacing within a panel: at least 4 mm
- Inside boxes: at least 1 mm padding from text to box edge
- The "calmer" zones (panel a left, panel c left) MUST have visible breathing room — if they look full, demote elements

### 6.4 Z-order (back to front)

1. Pale fill panels (e.g. posterior box #E8F2F9 fill)
2. Concept curves & icon strokes
3. Box borders
4. Arrows (loop arrows below the prior-feed bridge)
5. Prior-feed bridge arrow (sits above loop arrows because it's the most important arrow)
6. Numeric labels (hero "92 %", scope numbers)
7. Letter labels (a, b, c)

### 6.5 Letter labels

- Position: 0 mm above the top edge of each panel, 0 mm from the left edge of the content area (5 mm from canvas left)
- Font: Arial Bold 11 pt #1A1A1A
- Lowercase, no period, no parenthesis

---

## 7. Deliverables

| File | Format | Purpose |
|---|---|---|
| `fig1_overview.svg` | SVG with editable text (`svg.fonttype = 'none'`) | Designer-editable master |
| `fig1_overview.pdf` | Vector PDF | LaTeX `\includegraphics` |
| `fig1_overview.png` | 600-dpi PNG | Slack / preview |
| `fig1_overview.ai` (optional) | Adobe Illustrator | If designer prefers AI |

All files written into `experiments/figures/`.

---

## 8. QC checklist (run before co-author review)

| # | Check | Pass criterion |
|---|---|---|
| 1 | Letter labels visible | a, b, c — Bold 11 pt, top-left of each panel, outside content |
| 2 | Single hero number | "92 %" is the largest text on the figure (32 pt) |
| 3 | Posterior box dominates panel b | Visibly larger and bluer than any other node |
| 4 | Prior-feed bridge present | Dashed blue arrow connects FAB stage-3 to POSTERIOR |
| 5 | All architecture icons share the same baseline | Within 0.5 mm |
| 6 | All architecture icons same visual weight | Total ink within ± 20 % across the four |
| 7 | **Panel c shows BOTH icon rows (4 archs + 3 tasks)** | Reducing to one row would hide motion-generation contribution |
| 8 | **Panel c task icons cover classify / reconstruct / motion-gen** | All three icons present in left-to-right order with complexity arrow underneath |
| 9 | **Panel c includes dynamic-drift acknowledgement** | "+ dynamic drift on PIN motion generation (W = 50)" italic line below hero supporting text |
| 10 | No bar chart, no heatmap, no stat callout anywhere | Confirms no duplication of Fig 3 / 4 / 5 |
| 11 | Palette restricted to 6 colours | §1.1 list — no stray hues |
| 12 | At most 5 distinct font sizes used | Inventory the figure — list all sizes |
| 13 | Whitespace breathes | Panel a left, panel c left feel airy |
| 14 | Drift-warning vermilion appears in EXACTLY 3 places | "temporal drift" label, deployment-curve, drift-step border |
| 15 | FAB blue appears in EXACTLY 5 places | "Physics-informed" header, prior stage-3 box, POSTERIOR box, prior-feed arrow, hero "92 %" |
| 16 | No raster panels | The only acceptable raster is the cropped FAB block bar (if used at all) |
| 17 | `pdftotext fig1_overview.pdf - \| grep '??'` → 0 matches | No undefined refs |
| 18 | At 50 % zoom on a 13" screen, the 3-row narrative is still legible | Reader can still parse diagnosis → cure → consequence |
| 19 | At 5-second glance, the dominant elements are: chip + gap (a), POSTERIOR + bridge arrow (b), 92 % + double icon-row taxonomy (c) | Confirm with a colleague who hasn't seen Fig 1 before |

---

## 9. Common pitfalls (do NOT do these)

1. ❌ **Do not show numerical results.** No bar charts, no heatmaps, no per-cell numbers, no significance stars. The 4 / 2 / 2 / 16 scope numbers and the single 92 % hero are the ONLY numeric content.
2. ❌ **Do not introduce architecture colours in panel c icons.** Architecture-specific colour lives downstream (Fig 3+).
3. ❌ **Do not add a legend box** to panel a's gap visualization. Use inline labels ("oracle", "deployed").
4. ❌ **Do not draw arrows from each drift source to the chip.** The chip is hit ambiently — drift labels float around it without arrows. The single bold connector arrow in the centre of panel a is the only directional element on that row.
5. ❌ **Do not use shadow effects, gradients, 3-D extrusion**, or any "Photoshop" treatment. Nature figures are flat.
6. ❌ **Do not let the prior-feed bridge cross the column separator** with the same line weight as the loop arrows. The bridge is special — make it 1.5 pt dashed, not 1.2 pt curved.
7. ❌ **Do not centre-align the hero "92 %" block.** Left-alignment reads more confident.
8. ❌ **Do not put icons in the chip's drift labels** (no fabrication ruler, no thermal heat-wave, no clock, no jagged sine). Plain text labels are more sober and Nature-like.
9. ❌ **Do not draw the 5-node loop as a perfect circle.** Use an oval (slightly wider than tall) — circles read as logos, ovals read as engineering.

---

## 10. Iteration plan

| Pass | Hours | Goal | Deliverable |
|---|---|---|---|
| 1 | 3 | Layout + schematic skeleton | First-draft PDF for narrative review |
| 2 | 4 | Panel-b polish: loop nodes, posterior emphasis, prior-feed bridge | Second-draft PDF + 1 colleague review |
| 3 | 2 | Architecture icons hand-drawn, hero "92 %" typesetting | Third-draft PDF |
| 4 | 1 | QC checklist, CVD test, final SVG export | Final files |
| Total | 10 | | |

---

## 11. Appendix A — Caption (lives in the paper, not on the figure)

Drop verbatim into `sn-article.tex` as Fig. 1 caption:

> **Fig. 1 \| Physics-informed Bayesian calibration of deployed photonic neural networks.** **a**, A photonic neural network deployed in the field is displaced from its pre-deployment state by four ambient drift sources — fabrication-tolerance dispersion, thermal crosstalk, temporal aging and readout noise — opening a widening accuracy gap relative to the pre-deployment target. **b**, The framework. A fabrication-scale (FAB) prior is constructed by Monte-Carlo propagation of foundry tolerances through a 2.5-D variational FDTD device-physics library, yielding a block-structured Gaussian with σ_θ ≪ σ_φ on the splitting / external-phase blocks of MZI meshes (left). The prior enters a sequential Bayesian state-inference loop with control feedback (right): probe responses define a likelihood, the posterior over the latent device state is updated against the FAB prior, a posterior-to-control map issues a hardware update, and the device drifts forward one window. The same loop applies to every photonic primitive without re-tuning. **c**, The framework is evaluated across 4 photonic primitives (Clements / Reck MZI meshes, microring signed-hybrid bank, PIN 4-class hybrid) and 3 task types of escalating complexity: 10-class classification (canonical example image: a Fashion-MNIST garment), 784-dimensional image reconstruction (input + reconstructed pair), and sequential 120-frame motion generation on the MSR-Action3D benchmark; the motion-generation icon shows 3 real generated pose frames with the oracle target (grey) and the FAB-Bayesian-calibrated output (blue) overlaid — the two visibly coincide. On the canonical 16-mode Clements Fashion-MNIST classifier the FAB prior closes 92 % of the deployment-induced accuracy loss under static drift; on the dynamic-drift PIN motion-generation benchmark (AR(1) drift, *W* = 50, *N* = 30 paired action-seed cells), the pooled motion-recovery fraction at the deepest deployment window is + 0.55. Cross-architecture, stability, and per-window dynamic-drift evidence is reported in Figs. 3–5 and Extended Data.

Word count: 295 / 350 budget — within limit.

---

## 12. Appendix B — What lives downstream (do NOT replicate in Fig 1)

| Claim | Lives in |
|---|---|
| Per-cell recovery ratios + Bonferroni significance | Fig 3 (`fig:cross_arch`), Table 2 (`tab:cross_arch_recovery`) |
| Cross-arch trajectory grid (4 archs × 2 tasks) | Fig 3 (`section23_unified_recovery_fashion.png`) |
| Rank vs anisotropy bar chart (8 cells) | Fig 4 (`fig:rank_aniso`) |
| Drift severity / probe pool / drift-kernel sweeps | Fig 5 (`fig:stability`) |
| Identifiability evidence (8-mode Clements posterior) | Fig 2 (`fig:results2`) |
| Hyperparameter ablations (K-sweep, ε-sweep) | Extended Data |

If the designer feels the urge to visualise any of the above — **stop**. Those results have their own figures. Fig 1's job is to be the conceptual front door.

---

## 13. Appendix C — Source data inventory

The Fig 1 design uses ZERO data files for visual content. The single quantitative claim ("92 %") is read off the existing table:

- `z_paper_writing/tables/cross_arch_recovery.tex` → row "Clements 16-mode / class / Fashion" → column "FAB r" → value 0.92

If the canonical-cell recovery ratio changes upstream, update this single number in the figure. Nothing else on Fig 1 is data-derived.

The JSON files in `source_data/` (`cross_arch_recovery.json`, `hero_trajectory_clem_fashion_sig020.json`) are kept in the package for the optional matplotlib prototype, but the designer working in Illustrator will not need them.

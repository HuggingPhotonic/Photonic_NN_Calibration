# Fig 1 — designer handoff: icon, glyph and visual-semantic recommendations (v1)

> **Document role.** Companion to `05_designer_handoff_v1_fixes.md`. The 05
> document covers *text and equation* corrections; this document covers
> *iconographic and visual-semantic* decisions — the small symbols
> (thermometer, ring, gear, Gaussian glyph, vector glyph, ...) and the
> rules that should govern their consistency.
>
> Same severity convention as 05 (🔴 MUST / 🟠 SHOULD / 🟡 NICE) and same
> locator keys (`a`, `b1`, `b2`, `c1`, `c2`, `c3`).
>
> Most items here are 🟠 SHOULD or 🟡 NICE — icon design is rarely "wrong"
> in a way that blocks submission, but cumulative small inconsistencies
> reduce the figure's perceived professionalism. Reviewers do not flag
> these individually; copy-editors and Nature production staff do, often
> after acceptance, generating revision rounds that delay publication.

---

## 1. Noise-source icons (panel **a**, four dashed callouts)

### Current state
Four callout circles around the central PNN schematic, each containing a
small line-art icon and labelled with one noise source:
- `fabrication` — scatter-dot pattern
- `thermal` — thermometer
- `readout` — short waveform
- `temporal drift` — clock face

### 1.1   🟠 Standardise icon line weight, circle size, and grey value

- All four callout icons must use **identical** line weight (suggested
  1.0 pt), identical circle diameter (suggested 12 mm at the on-page
  size), and identical greyscale fill (suggested `#272727` strokes on
  white fill — no per-icon colour variation).
- The dashed connector arrows from each callout to the PNN should also
  share line weight (0.7 pt), dash pattern (`(2, 2)`), and colour
  (`#767676` neutral grey).
- **Reason:** the four callouts are conceptually parallel (each is one
  noise source), so they must look parallel. Any variation reads as
  "this one is more important than the others", which is not the
  intended semantics.

### 1.2   🟠 Make each icon depict its *specific* noise type, not the
generic concept

The current icon set is generic. A reviewer scanning the figure should
be able to read the icon and understand the *type* of noise without
reading the label.

| Icon | Current depiction | Recommended depiction |
|---|---|---|
| **fabrication** | random scatter dots | a Gaussian-shaped distribution of dots over a process axis (e.g. dots clustered around a central nominal, sparser at the edges). Encodes "process variability" rather than just "noise". |
| **thermal** | thermometer | thermometer with a small upward red arrow (encodes "drift in temperature", not static temperature). |
| **readout** | generic waveform | a clean signal overlaid with a jittery noise envelope (the visual contrast between the two encodes "shot + 1/f + thermal noise"). |
| **temporal drift** | clock face | clock with motion-blurred hands or with a drifting offset between a "design time" and a "current time" hand. Encodes drift specifically, not just "time". |

- **Reason:** Generic icons let the reader's eye skip the panel.
  Specific icons make each callout self-explanatory and reinforce the
  paper's claim that *all four* of these noise sources are accounted
  for in the FAB prior + drift kernel.

### 1.3   🟡 Optional: position the four callouts at the four corners of
the central PNN schematic

Current callout placement appears to be roughly clockwise around the
PNN. A strict 12/3/6/9-o'clock placement (corners of an invisible square)
makes the visual structure crisper. Order suggestion:

- 12 o'clock: `fabrication` (process-time noise; the "before deployment" cause)
- 3 o'clock: `thermal` (deployment-time, environmental)
- 6 o'clock: `temporal drift` (deployment-time, slow)
- 9 o'clock: `readout` (deployment-time, fast)

This ordering encodes a temporal flow (process → deployment) without
needing extra labels.

---

## 2. Device-cell geometry icon (panel **b1**, step 1)

### Current state
Step 1 of the device-response-library pipeline shows an MZI directional
coupler cell with two waveguides, labelled with `Δw`, `Δg`, `λ`.

### 2.1   🟠 Add explicit dimension callouts

- The `Δw` (waveguide width) and `Δg` (coupler gap) labels should each
  have a small leader line pointing to the *specific* dimension being
  measured. Currently the labels float near the device without an
  unambiguous referent.
- Add `Δh` (waveguide height) as a third tolerance — the manuscript
  Methods §3.2 and Supplementary Note S1 explicitly include height in
  the four-block tolerance vector. Showing only `Δw` and `Δg` mis-counts
  the input dimensionality.
- For the MRR variant of step 1 (if shown — currently the icon only shows
  MZI), add the ring radius `R_ring` callout.
- **Reason:** the FAB prior derivation hinges on the geometric tolerance
  vector. A reviewer reading the manuscript will look at this icon to
  verify which tolerances are propagated; the icon must show all of them.

### 2.2   🟡 Use a consistent waveguide visual style across the whole figure

Waveguides appear in five places: panel a (PNN schematic), panel b1
step 1 (geometry icon), panel c1 (Clements / Reck mesh icons), panel c1
(MRR bank), panel c1 (PIN). Use the same line weight (1.2 pt) and the
same colour (`#0F4D92` deep blue) in all five.

- **Reason:** waveguides are the same physical object in all five
  contexts; visual style should reflect that.

---

## 3. Algorithm-box icons (panel **b2**, the five sub-boxes)

### 3.1   🟠 Probe sub-box — visualise the K-probe budget

Current state: a vertical pulse train labelled `P_t` → a small device
rectangle → a row of dots labelled `y_t`.

Recommendation:
- The pulse train should have **exactly K visible spikes** (K = the
  probe budget; e.g. K = 16 for the manuscript's canonical setting). If
  this is too many to draw, use 4–5 spikes plus a stylised continuation
  (`...`). The point is to show that **multiple probes are queried per
  window**, not just one.
- Add a small label `K = 16` (or whatever the canonical value) next to
  the pulse train, in 6.5 pt italic grey.
- **Reason:** the K-budget is a key controlled variable in the
  manuscript (Section 2.3, Fig 5 K-sweep). The reader benefits from
  seeing K explicit in panel b2.

### 3.2   🟠 Drift sub-box — replace the 6-point trajectory with a
single-step arrow

Current state: small inset inside the orange drift box shows two
trajectories (blue → red) of about 6 points each, labelled `t` and
`t+1`.

Recommendation:
- Replace the 6-point trajectory with a **single curved arrow** from a
  `z_w` glyph (small circle) to a `z_{w+1}` glyph (slightly displaced
  small circle), with a Gaussian "noise cloud" around the destination.
- This is a one-step dynamics visualisation, which matches the equation
  `z_{w+1} = z_w + u_w + ξ_w`. The current 6-point trajectory implies a
  multi-step run, which is the wrong semantic for this box (multi-step
  run is shown in panel a's deployment-gap inset and in panel c3's
  trajectory plot).
- **Reason:** the drift box should depict *one* drift step, not a run.
  Otherwise it duplicates information that lives elsewhere in the
  figure.

### 3.3   🟠 Latent-state sub-box — label the 2D posterior axes

Current state: vector display `z_t = [θ, φ, r, ...]^T` next to a 2D
elliptical contour.

Recommendation:
- The 2D contour must have **labelled axes** — currently it appears to
  show axes implicitly. Label the horizontal axis `θ` and vertical axis
  `φ` (or whatever two coordinates are projected).
- The contour itself should be drawn in three nested levels (1σ, 2σ,
  3σ) so the reader perceives it as a Gaussian, not a generic ellipse.
- Anchor the contour's centre with a small dot labelled `μ_w`.
- **Reason:** without axis labels the contour is decorative. With them,
  the reader can connect the contour to the posterior covariance
  block-anisotropic structure (the visual focus of panel d in the
  earlier four-panel design).

### 3.4   🟠 Posterior sub-box — three-Gaussian visual idiom

Current state: small "prior × likelihood = posterior" composition with
three Gaussian glyphs.

Recommendation: establish a **strict three-Gaussian idiom** that recurs
throughout the figure:

| Role | Visual treatment |
|---|---|
| Prior `π_w^-` | **Wide**, **contour-only** (no fill, just edge), **grey** |
| Likelihood `p(y_w \| z_w)` | **Tall and narrow**, **gradient-filled**, **green** (matching panel header) |
| Posterior `q(z_w)` | **Compact**, **solid-filled**, **deep blue** |

The three glyphs have different shapes, fills, and colours, so the
reader learns the idiom in panel b2 once and applies it everywhere it
recurs (panel a Gaussian pair if any, panel c2 covariance heatmap, etc.).

- **Reason:** Bayesian-update cartoons are familiar to ML reviewers; a
  consistent three-Gaussian idiom matches the convention they expect.

### 3.5   🟠 Control sub-box — label one heater explicitly

Current state: bullets `μ_t, Σ_t` connect to a row of vertical lines
labelled `V_1, V_2, ..., V_m`, with equation `u_t = f(μ_t, Σ_t)`.

Recommendation:
- Label *one* of the vertical lines with a small icon and the text
  `phase-shifter heater`. The current row of lines reads as "voltages"
  generically; explicit labelling lands the heater metaphor.
- The equation `u_t = f(μ_t, Σ_t)` should be replaced with the actual
  shrinkage map (after notation fixes from 05 doc):
  `u_w^{(j)} = -W^{(j)} (μ_w^{(j)} - z_ref^{(j)})` (shortened version of
  manuscript Eq. 4). If space is tight, keep `u_w = f(μ_w, Σ_w)` as the
  abstract form.
- **Reason:** "control voltages" is too vague; "phase-shifter heater
  voltages" is specific to the photonic platform. The figure should
  reflect the platform.

---

## 4. Architecture-schematic conventions (panel **c1**)

### 4.1   🟠 Identical visual style across the four architectures

Current state: four schematics (Clements, Reck, MRR bank, PIN) drawn at
roughly the same size but with slightly different conventions
(MRR uses ring symbols; Clements uses MZI cell symbols; PIN uses MZM /
filter labels).

Recommendation:
- **Same line weight** for all waveguide lines (1.2 pt).
- **Same colour** for waveguides (`#0F4D92` deep blue).
- **Active elements** (heaters on Clements / Reck, ring resonators on
  MRR bank, MZMs on PIN) drawn in a secondary highlight colour
  (`#FFD700` gold for heaters, deep blue for rings, etc.) — but the
  *colour choice per element class* should be consistent (a heater is
  always gold, a ring is always blue, etc.).
- **Same input-port style** — all four architectures should show
  inputs on the *left* with a clear "input port" arrowhead. Currently
  MRR shows wavelength labels (`λ_1, ..., λ_n`), MZI mesh shows spatial
  modes; that is correct semantically but the visual port style should
  be the same.

### 4.2   🟡 Add a single distinguishing feature label per architecture

Each architecture has a defining structural feature; calling it out
helps the non-expert reader:

| Architecture | Distinguishing feature label |
|---|---|
| Clements | "rectangular MZI mesh" |
| Reck | "triangular MZI mesh" |
| MRR bank | "wavelength-multiplexed ring bank" |
| PIN | "hybrid MZM + filter cascade" |

Place the label in 6.5 pt italic, *below* each architecture schematic.

- **Reason:** without these, a non-photonics reader cannot tell why the
  four schematics are conceptually different. The four-architecture
  diversity is a key claim of the paper (Sections 2.3, 3.5).

---

## 5. Task icons (panel **c1**, three task callouts on the right)

### Current state
- `classification (MNIST)` — digit 3 → bar chart of class probabilities
- `reconstruction (MNIST)` — digit 5 → digit 5
- `motion generation` — single skeleton

### 5.1   🟠 Use Fashion-MNIST iconography for at least one task

The manuscript's *primary* dataset is Fashion-MNIST; MNIST is the
*companion* dataset. The figure currently shows MNIST in two places. At
least one task icon should use a Fashion-MNIST garment (e.g. T-shirt,
sneaker, bag) so the reader sees both datasets in the figure.

Recommendation:
- `classification`: Fashion-MNIST T-shirt icon → bar chart with 10 class
  labels (T-shirt, Trouser, Pullover, ..., Ankle boot).
- `reconstruction`: keep MNIST digit (digit reconstruction is a clean
  visual).
- `motion generation`: keep skeleton.

- **Reason:** the manuscript's headline numbers (Sections 2.3, 2.4 main
  text) are on Fashion-MNIST, not MNIST. Fig 1 should match.

### 5.2   🟠 Show motion generation as a multi-frame sequence

Current state: a single skeleton pose.

Recommendation: show **3–4 skeleton poses** in a horizontal row,
connected by a thin arrow, depicting "frames over time". The label
should read `motion generation (sequential)` or just `motion generation`
with an `(n frames)` parenthetical.

- **Reason:** the manuscript's motion-generation experiment (Section
  2.5) is *sequential* — the framework runs over 50 deployment windows,
  each producing a skeleton. A single pose icon misrepresents the task
  as static.

### 5.3   🟡 Reconstruction icon — emphasise input vs output difference

Current state: digit 5 → digit 5. The two digits look identical, which
defeats the "reconstruction" message.

Recommendation: the *input* digit could be drawn slightly degraded
(faint or noisy), the *output* digit clean. The visual delta says
"reconstruction recovered the clean digit from a degraded input".

- **Reason:** without a visible input/output difference, the icon reads
  as identity, not reconstruction.

---

## 6. Loop / process icon (panel **c1**, central "same calibration loop")

### Current state
A small gear icon with the label "same calibration loop".

### 6.1   🟠 Replace the gear with a circular arrow + tick marks

The gear icon connotes "machinery / engineering". The actual concept
is "iterated Bayesian calibration loop". A more semantically accurate
icon is:

- A circular arrow (a circle with an arrowhead at one end)
- 4 tick marks at 12/3/6/9 positions, each labelled with a one-word
  abbreviation: `prior`, `probe`, `posterior`, `control` (matching the
  four boxes of panel b2)
- A small `K iter` label inside the circle, indicating that the loop
  runs K times per window (not necessary if space is tight)

- **Reason:** a gear says "this is a thing that mechanically does
  something". A labelled circular arrow says "this is the iteration
  cycle whose components live in panel b2". The latter is what the
  paper claims.

### 6.2   🟡 Connect the loop icon to panel b2 visually

If panel b2 (the closed-loop algorithm) is in the same figure (it is),
add a thin "see panel b" annotation under the loop icon — or visually
align the loop icon's tick marks with the colour palette of the
corresponding boxes in b2 (e.g. blue for "prior" tick to match
b2 prior box).

---

## 7. Block-matrix glyph (panel **b1** step 4 + panel **c2** middle)

### Current state
Block-diagonal covariance matrix with three coloured blocks (`θ`, `φ`,
`r`).

### 7.1   🟠 Use the same three colours in both b1 step 4 and c2

The block colours must be **byte-identical** across the two appearances
so the reader perceives them as the same object.

Recommended palette (CVD-safe):

| Block | Hex | Rationale |
|---|---|---|
| `θ` (splitting angles) | `#1F4D8B` deep blue | matches "FAB" colour family |
| `φ` (external phases) | `#A06CC8` violet | distinct from θ |
| `r` (ring detuning / round-trip phase) | `#3B8E8E` teal | distinct from θ and φ |

These three are distinguishable under deuteranopia and protanopia
simulation (the two most common red-green colour-vision conditions).

### 7.2   🟠 Off-diagonal blocks: faint hatching or near-white fill

The FAB prior is **block-diagonal** (zero correlations between θ, φ, r
blocks). The matrix glyph must visually convey this:

- Off-diagonal regions filled with **white** (`#FFFFFF`) or **very
  faint diagonal hatching** (lines at 45°, spacing 2 mm, line weight
  0.3 pt, colour `#E0E0E0`).
- A small annotation `"zero off-diagonal"` placed once, in 6.5 pt
  italic grey, in one of the off-diagonal regions.

- **Reason:** without an off-diagonal cue, a reviewer might assume the
  blocks are full and the matrix is just visually compartmentalised.
  The block-diagonal structure is the *claim* of the FAB prior — it
  must be visible.

### 7.3   🟡 Block size proportional to block dimension

If the manuscript's Clements MZI mesh has 28 θ parameters and 28 φ
parameters, the θ and φ blocks of the matrix glyph should be the same
size. If a third (e.g. MRR `r`) block is half the dimension, draw it
half the size. This conveys that the prior's *block structure* tracks
the device's *parameter structure*.

---

## 8. Gaussian / distribution glyphs (figure-wide)

### 8.1   🟠 Establish and reuse the three-glyph idiom from §3.4

Apply the same three-Gaussian idiom (prior contour-only / likelihood
gradient-filled / posterior solid-filled) at every Gaussian appearance.
The figure currently has Gaussian glyphs in panel b2 (posterior),
possibly panel a (the lower-row prior pair if that design is
preserved), and the b1 step 3 Monte-Carlo samples.

Decide once: which is "prior", which is "likelihood", which is
"posterior". Apply the corresponding visual treatment everywhere.

### 8.2   🟡 Anchor every Gaussian to a `μ` label

Each Gaussian glyph should have a small dot at its mean, labelled with
the appropriate symbol (e.g. `μ_w` for the posterior, `z_ref` for the
prior centre). Currently the means are implicit.

- **Reason:** the *centre* of each Gaussian carries semantic weight
  (the posterior mean drives the control update, the prior centre is
  the design point). Making the centres explicit ties the cartoon to
  the equations.

---

## 9. Colour discipline across the figure

### 9.1   🔴 Lock the FAB / weak / no-prior colours

Currently FAB appears in deep blue, weak in orange, no-prior in red,
in panel c3. These must match elsewhere:

- **FAB**: `#0F4D92` deep blue (proposed method colour)
- **Weak (MM, moment-matched)**: `#767676` neutral grey, OR `#E59866`
  warm orange
- **No (NO, weakly informative)**: `#B64342` deep red

Apply these *exactly* to:
- panel c2 bar-chart bars
- panel c3 line-plot lines
- any future-edit hero-strip / dumbbell visualisations

The same arm should never appear in two different colours within Fig 1.

- **Reason:** colour is the most cognitively cheap way for a reader to
  track the FAB-vs-baseline contrast across multiple sub-panels. Any
  inconsistency breaks the tracking.

### 9.2   🟠 Reserve the panel-header colours

The orange / blue / green panel header colours (panel a / b / c) should
**not** be reused inside the panels for any other purpose. Specifically:

- Orange in panel b2's drift box is OK because it ties to panel a's
  motivation (drift = the noise we are fighting). Keep this.
- Green inside any sub-panel of panel c (other than the header strip)
  is reserved for the FAB-related "gain" colour family.
- Blue inside panel a is reserved for the FAB-related "method" colour.

Do not, for example, use orange to highlight a Gaussian in panel c2 —
it would compete with panel a's header.

---

## 10. Typography hierarchy

### 10.1   🟠 Three-tier sans-serif hierarchy

Establish three font sizes and weights, used consistently:

| Tier | Use case | Font / size / weight |
|---|---|---|
| 1 | Panel headers (`MOTIVATION` / `METHOD` / `IMPORTANCE`) | Helvetica 14 pt bold, in the panel-header colour |
| 2 | Sub-panel headers (`simulated device-response library`, `physics-informed Bayesian calibration`, etc.) | Helvetica 10 pt semibold, neutral dark `#272727` |
| 3 | Body / equation / label text | Helvetica 8.5 pt regular, neutral dark `#272727` |
| 3a (optional) | Italic captions inside icons (e.g. units, parenthetical clarifications) | Helvetica 7 pt italic, neutral mid `#767676` |

**Math typography:** equations should use a sans-serif math font that
matches the body text (e.g. STIX Two Math, or matplotlib's default
sans-serif math). Roman variables (`z_w`, `μ_w`) in italic; Greek
variables (`θ`, `φ`, `Δ`, `Σ`) upright. This matches Nature's
manuscript-side typography.

### 10.2   🟡 Subscripts must be visible at the print size

The figure will print at ~180 mm width. Subscripts (`z_w`, `μ_w`,
`P_w`, ...) become hard to read below 6 pt. If the on-page font size of
a subscript falls below 6 pt at the recommended print size, increase the
parent font size or simplify the variable name.

- **Reason:** Nature's print quality is high but the page is small;
  subscripts that appear fine at design size become illegible at
  publication size.

---

## 11. Stroke-weight and line-style discipline

### 11.1   🟠 Three line weights, three line styles

Establish a three-by-two grid of line conventions and stick to it:

| Weight | Solid | Dashed | Dotted |
|---|---|---|---|
| 1.6 pt thick | "main" connector / boundary | n/a | n/a |
| 1.0 pt medium | architecture waveguides, callout circles | "future" / "sketch" | n/a |
| 0.6 pt thin | annotations, leader lines | gridlines | tick / minor reference |

Currently the figure mixes weights somewhat freely. A grid like the
above gives the designer a small rulebook to apply.

### 11.2   🟡 Arrow-head consistency

All arrows in the figure should use the same arrow-head style
(suggestion: `arrowstyle='-|>'` in matplotlib parlance, i.e. a closed
filled triangular head). Mixed arrow heads (filled vs hollow vs simple
caret) read as carelessness.

---

## 12. Negative-space and bounding-box discipline

### 12.1   🟡 Each sub-panel sits inside a clear bounding rectangle

The sub-panels (`b1`, `b2`, `c1`, `c2`, `c3`) each have a thin grey
bounding rectangle in the current design. This is good. Confirm:

- All bounding rectangles use the same line weight (0.5 pt) and colour
  (`#A8A8A8` light grey).
- Padding between the rectangle and its content is at least 4 pt on
  every side.
- Rectangles do not touch each other; there is at least 6 pt of
  whitespace between adjacent rectangles.

### 12.2   🟡 Panel-header strip sits *above* the bounding rectangles

The orange / blue / green header strip should be visually separate from
the sub-panel rectangles — i.e. the header strip does not double as the
top edge of the topmost sub-panel rectangle. Currently it appears to be
separate; preserve that.

---

## 13. Summary table

| Category | Items | Highest-severity in category |
|---|---|---|
| Noise-source icons (1) | 3 items | 🟠 SHOULD |
| Device-cell geometry (2) | 2 items | 🟠 SHOULD |
| Algorithm-box icons (3) | 5 items | 🟠 SHOULD |
| Architecture schematics (4) | 2 items | 🟠 SHOULD |
| Task icons (5) | 3 items | 🟠 SHOULD |
| Loop icon (6) | 2 items | 🟠 SHOULD |
| Block-matrix glyph (7) | 3 items | 🟠 SHOULD |
| Gaussian glyphs (8) | 2 items | 🟠 SHOULD |
| Colour discipline (9) | 2 items | 🔴 MUST |
| Typography (10) | 2 items | 🟠 SHOULD |
| Line conventions (11) | 2 items | 🟠 SHOULD |
| Negative space (12) | 2 items | 🟡 NICE |

**Totals:** 1 🔴 MUST, 19 🟠 SHOULD, 10 🟡 NICE.

The single 🔴 MUST item (item 9.1, FAB / weak / no-prior colour lock) is
a hard requirement because colour is how the reader tracks the
FAB-vs-baseline contrast across the figure; an inconsistency there
literally breaks the figure's main message.

The 19 🟠 SHOULD items are individually small but cumulatively define
the figure's professionalism. A reviewer reading a figure where every
icon is generic, every line has a different weight, and every Gaussian
glyph looks different will not flag any single item — but they will
form an overall impression of "this figure was made hastily". Fixing
the SHOULD items is what raises the figure from "professional draft" to
"production-ready".

The 🟡 NICE items are pure polish; safely deferable to a copy-edit
round.

End of icon and visual-semantic recommendations.

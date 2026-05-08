# Fig 1 — designer handoff: required fixes (v1)

> **Document role.** This is a fix-list against the proposed Fig 1 design (3-panel
> "MOTIVATION / METHOD / IMPORTANCE" hero figure, dated 2026-05-04, see attached
> PNG/PDF). It is intended for the graphic designer/illustrator who owns the
> source file (Adobe Illustrator / Affinity Designer / Figma / SVG). Each item
> lists severity, location, current state, required change, and a one-line
> reason a Nature-family reviewer would flag it.
>
> The figure design itself is approved. The fixes below are surface
> corrections — notation, label phrasing, and caption alignment — not a
> structural redesign.
>
> **Scope of this document.** Fixes only. The accompanying design-rationale
> documents (`00_master_layout.md`, `01_panel_a_overview.md`) describe the
> intended visual language; this document does not duplicate them.

---

## 0. Locator key

The figure has three top-level panels, set off by colour-coded headers.

```
┌─ a ───────────┬─ b ───────────────────────────┬─ c ──────────┐
│  MOTIVATION   │  METHOD                       │  IMPORTANCE  │
│  (orange)     │  (blue)                       │  (green)     │
│               │                               │              │
│  - PNN        │  b1: simulated device-        │  c1: archi.- │
│    schematic  │      response library         │      agnostic│
│  - 4 noise    │      (4 steps left-to-right)  │      validn. │
│    callouts   │                               │  c2: prior   │
│  - deploy.    │  b2: physics-informed         │      heatmap │
│    gap inset  │      Bayesian calibration     │      + bars  │
│               │      (5 boxes, ring layout)   │  c3: drift-  │
│               │                               │      resil.  │
└───────────────┴───────────────────────────────┴──────────────┘
```

Sub-panel names referenced below use the keys `a`, `b1`, `b2`, `c1`, `c2`, `c3`.

---

## 1. Severity legend

| Severity | Meaning | Reviewer reaction if unfixed |
|---|---|---|
| 🔴 **MUST** | Notation conflict with manuscript text. Reviewer reads the figure and sees a different equation than they read in §3. | Reviewer flags inconsistency, asks for revision before sending out. |
| 🟠 **SHOULD** | Phrasing / labelling mismatch with manuscript. Not strictly wrong but creates friction. | Reviewer leaves a comment; minor revision. |
| 🟡 **NICE** | Tightening that improves polish without being technically required. | Reviewer would not flag, but copy-editor might. |

---

## 2. MUST-FIX items (block submission until resolved)

### 2.1   Time index `t` → window index `w` (figure-wide)

- **Severity:** 🔴 MUST
- **Where:** every subscript across panel **b1**, panel **b2**, and any
  axis label that mentions a time index. The current draft uses Roman `t`
  consistently; the manuscript uses Roman `w` consistently.
- **Current strings (verbatim from the draft):**
  - `P_t`, `y_t` (probe sub-panel of b2)
  - `z_t = [θ, φ, r, …]^T` (latent device state of b2)
  - `z_t`, `z_{t+1}`, `η_t` (drift sub-panel of b2)
  - `q(z_t) ∝ p(y_t | z_t) p_FAB(z_t)` (posterior sub-panel of b2)
  - `μ_t`, `Σ_t`, `u_t`, `V_t` (control sub-panel of b2)
  - `y_t = h(z_t) + ε_t` (probe equation)
  - x-axis label `deployment window` (b2 drift inset, c3 main plot,
    a deployment-gap inset) — these are correct as-is
- **Required change:**
  Replace every subscript `t` by `w` everywhere a *deployment window*
  is meant. The plot x-axis label "deployment window" stays as plain text
  (no subscript change needed).
- **Reason:** Manuscript Methods §3 and Supplementary Note S0 use `w` as
  the deployment-window index throughout. Two different symbols would
  force the reviewer to mentally translate between text and figure.

### 2.2   Drift increment symbol `η` → `ξ` (drift box only)

- **Severity:** 🔴 MUST
- **Where:** panel **b2**, "drift" sub-box (orange-bordered, top-centre).
- **Current string (verbatim):** `z_{t+1} = z_t + η_t`
- **Required change:** `z_{w+1} = z_w + u_w + ξ_w`
  - Replace `η_t` with `ξ_w` (the drift-increment symbol used in the
    manuscript: `ξ_w ∼ N(0, Σ_drift)`).
  - Add the missing control term `+ u_w` between `z_w` and `ξ_w`. See
    item 2.3 for the rationale on adding the control term.
- **Reason:** In the manuscript, `η` denotes *observation noise* (item
  2.4) and `ξ` denotes *drift increment*. The current draft uses `η` for
  drift, which collides with the observation-noise variable already
  established by the time the reader reaches Methods §3.

### 2.3   Add the control term `u_w` to the drift dynamics

- **Severity:** 🔴 MUST (folded into item 2.2 above; called out separately
  for completeness)
- **Where:** panel **b2**, "drift" sub-box. Same equation as item 2.2.
- **Current:** `z_{t+1} = z_t + η_t`
- **Required:** `z_{w+1} = z_w + u_w + ξ_w`
- **Reason:** The full per-window dynamics in Methods Eq. (1) is
  `z_{w+1} = z_w + u_w + ξ_w`. The control term `u_w` is the framework's
  *output*; omitting it would suggest the framework has no causal effect
  on the next-window state, which is the opposite of the paper's claim.

### 2.4   Observation-noise symbol `ε` → `η` (probe box)

- **Severity:** 🔴 MUST
- **Where:** panel **b2**, "probe" sub-box (left side of the b2 ring).
- **Current string (verbatim):** `y_t = h(z_t) + ε_t`
- **Required change:** `y_w = h(z_w, x_w) + η_w`
  - Replace `ε_t` with `η_w` (the observation-noise symbol used in the
    manuscript: `η_w ∼ N(0, Σ_obs)`).
  - Add the probe input `x_w` as the second argument to `h(·, ·)` —
    the photonic forward map takes both the state `z` and the probe
    input `x`.
- **Reason:** Same notation conflict as 2.2. The manuscript uses `η` for
  observation noise; using `ε` in the figure would force the reader to
  decide which symbol is which. Also: `h` is a two-argument function in
  the manuscript; showing only one argument is technically incorrect.

### 2.5   Drop the parenthetical "(ours)" from the legend

- **Severity:** 🔴 MUST
- **Where:** panel **c3**, line-plot legend.
- **Current string (verbatim):** `FAB (ours)`
- **Required change:** `FAB`
- **Reason:** Nature-family editorial guidance discourages first-person
  qualifiers in figures and captions. The other legend entries
  (`weak prior`, `no prior`, `oracle`, `uncalibrated`) are already in the
  preferred form; aligning `FAB` to the same pattern is the simplest fix.

---

## 3. SHOULD-FIX items (do these in the same revision pass)

### 3.1   Latent-state vector — gloss `r`

- **Severity:** 🟠 SHOULD
- **Where:** panel **b2**, "latent device state" sub-box.
- **Current string (verbatim):** `z_t = [θ, φ, r, …]^T`
- **Required change (one of two options):**
  - **Option A (precise):** rewrite the vector as
    `z_w = [θ, φ, Δλ, φ_rt, …]^T` — uses the manuscript's exact block
    names (`Δλ` is MRR detuning, `φ_rt` is MRR round-trip phase).
  - **Option B (compact):** keep `z_w = [θ, φ, r, …]^T` and add a single
    caption sentence: *"r denotes the MRR ring-detuning block; full block
    list in Methods §3.5."*
- **Recommendation:** Option B keeps the figure visually clean. The
  designer should pick whichever fits the available label width.
- **Reason:** A reviewer scanning for `Δλ` or `φ_rt` (the symbols that
  appear in the FAB-prior derivation, Methods §3.2) will not find them
  unless the figure or caption maps `r` to those symbols.

### 3.2   Drift sub-box illustrative trajectory inset

- **Severity:** 🟠 SHOULD
- **Where:** panel **b2**, "drift" sub-box, the small line-plot inset
  inside the orange box.
- **Current state:** the inset shows two short 6-point trajectories, one
  in light blue (labelled implicitly as $t$) and one in red (labelled
  implicitly as $t+1$).
- **Required change:** relabel the two endpoints `w` and `w+1` (matching
  item 2.1). If the inset annotation uses arrows reading
  `t → t+1`, change to `w → w+1`.
- **Reason:** consistency with the figure-wide `t → w` change.

### 3.3   Posterior sub-box equation

- **Severity:** 🟠 SHOULD
- **Where:** panel **b2**, "posterior" sub-box, top right.
- **Current string (verbatim):** `q(z_t) ∝ p(y_t | z_t) p_FAB(z_t)`
- **Required change:** `q(z_w | y_{1:w}) ∝ p(y_w | z_w) π_w^-(z_w)`
  - Replace `t` with `w` (item 2.1).
  - Add the conditioning `| y_{1:w}` on the posterior `q` — the
    posterior in the manuscript is conditioned on *all* observations to
    date, not just the current one.
  - Replace `p_FAB(z_t)` with `π_w^-(z_w)` — at deployment window `w`
    the prior is the *relayed predictor* `π_w^-`, not the static FAB
    prior. The static FAB prior is only used at `w=0`. The manuscript
    uses `π_w^-` (with a minus superscript) for the relayed prior; this
    is the correct symbol for the figure.
- **Reason:** The posterior equation in the figure currently corresponds
  to the static-prior case. The framework's distinguishing feature is
  the *across-window relay* (Methods Eq. 5); using the relayed prior
  symbol `π_w^-` aligns the figure with that claim. If the designer
  prefers a less-cluttered version, an acceptable simplification is
  `q(z_w) ∝ p(y_w | z_w) π_w^-(z_w)` (drop the conditioning bar on `q`
  but keep `π_w^-`).

### 3.4   Probe sub-box — add the probe input `x_w`

- **Severity:** 🟠 SHOULD (already partly covered by item 2.4; called out
  separately because it concerns a *visual* element, not just the
  equation string).
- **Where:** panel **b2**, "probe" sub-box, the small element labelled
  `P_t`.
- **Current state:** the box shows `P_t` (a multi-spike pulse train) →
  passing through a small black rectangle → `y_t` (output samples).
- **Required change:**
  - Relabel `P_t` to `P_w` (the probe pool at window `w`).
  - Optionally add a small label `x_w` on the input arrow to make the
    `h(z_w, x_w)` argument structure visually explicit. If space is
    tight, this can be skipped.
- **Reason:** `P_w` is the probe-pool symbol used in Methods §3.2; `x_w`
  is the *single probe input* drawn from the pool. The figure currently
  only shows the pool, but the equation in the same sub-box references
  the input.

### 3.5   "FAB prior" matrix label

- **Severity:** 🟠 SHOULD
- **Where:** panel **b1**, step 4 (rightmost step of the
  device-response-library pipeline). The matrix is labelled
  "block-structured FAB prior" and shows blocks labelled `θ`, `φ`, `r`.
- **Current row labels on the matrix:** `θ`, `φ`, `r`
- **Required change:** match the latent-state vector update from item
  3.1. If 3.1 chooses Option A (`Δλ`, `φ_rt`), the matrix labels here
  must match. If 3.1 chooses Option B (keep `r`), this matrix is fine
  as-is.
- **Reason:** symmetry between b1 step 4 and b2 latent-state box; both
  must use the same block-name convention.

### 3.6   Drift dynamics — `t` axis on the trajectory mini-plot

- **Severity:** 🟠 SHOULD
- **Where:** panel **a**, deployment-gap inset (bottom-left of panel a,
  the small accuracy-versus-time line plot).
- **Current state:** the x-axis label reads "deployment window" (which
  is correct as plain text). The dashed "oracle" reference line and the
  dotted "uncalibrated" curve are visible.
- **Required change:** none on the axis label. Add a single text
  annotation `"deployment gap"` already present — leave it. **However,**
  please verify that the inset's x-range matches the manuscript's
  canonical range (`w ∈ [0, 49]`, i.e. 50 windows).
- **Reason:** consistency with the figure-wide `w` index. This is a
  verification request, not a change request.

---

## 4. NICE-TO-HAVE items

### 4.1   Re-shade the "drift" box to make the noise sources visible

- **Severity:** 🟡 NICE
- **Where:** panel **b2**, "drift" sub-box.
- **Current:** the orange-bordered box shows the drift dynamics equation
  and a tiny trajectory inset, but the four noise sources from panel a
  ("fabrication", "thermal", "readout", "temporal drift") are not
  re-introduced here.
- **Suggested addition:** four very small icons or text glyphs along the
  bottom edge of the drift box, labelled "thermal · phase · readout".
  This re-states the b1 → b2 connection: *the drift the framework
  models is the same drift introduced in panel a*.
- **Reason:** strengthens the conceptual closure between panel a and
  panel b. Optional polish.

### 4.2   c3 line-plot — final-window numeric annotations

- **Severity:** 🟡 NICE
- **Where:** panel **c3**, "drift-resilient deployment" line plot.
- **Current:** four trajectories with a legend; no numeric annotations
  at the right edge.
- **Suggested addition:** at the rightmost x-coordinate, add a small
  text annotation for each line giving the terminal accuracy (e.g.
  `0.65` next to the FAB line, `0.45` next to the weak-prior line, etc.).
- **Reason:** lets the reader land a single number per arm without
  having to read the y-axis. Standard polish move in Nature line plots.

### 4.3   c2 bar chart — error-bar style

- **Severity:** 🟡 NICE
- **Where:** panel **c2**, "calibration gain (Δ accuracy)" bar chart.
- **Current:** two bars (FAB prior, isotropic prior) with vertical error
  bars.
- **Suggested change:** error-bar caps drawn at half the bar width; line
  weight 0.7 pt; cap colour matching the bar colour (deep green for FAB,
  neutral grey for isotropic). Aligns with the standard set in the
  manuscript's other bar plots.
- **Reason:** visual consistency across the manuscript figures. Strictly
  optional.

---

## 5. Caption alignment (manuscript-side)

The figure works without changing the caption. However, when the
manuscript caption is finalised, please align the following terms so the
text and figure agree:

- The figure says **"simulated device-response library"** (panel b1
  header). The manuscript Methods §3.2 introduces the same object as a
  **"device-level digital twin"**. The caption should explicitly bridge
  the two on first mention:
  > "**b** Method. The framework is built around a *simulated
  > device-response library* — a calibrated device-level digital twin
  > built from Lumerical varFDTD and MODE-eigensolver lookup tables …"

- The figure says **"physics-informed Bayesian calibration"** (panel b2
  header). The manuscript Discussion §4.6 uses **"physics-informed
  Bayesian inverse problems"** as the broader class. These are
  consistent; no change required, but be aware the two phrases refer to
  the same thing.

- The figure does **not** show a physical chip. The caption should
  briefly note this is intentional: *"All experiments here run on the
  digital twin; physical-hardware validation is reserved for follow-up
  work (Discussion §4.5)."* This pre-empts the reviewer question
  *"where is the chip?"*

A draft full caption is included as Appendix A below. The designer does
not need to act on this caption — it will be inserted by the manuscript
author. It is provided here so the designer can verify the caption-figure
alignment after fixes 2.1–4.3 land.

---

## 6. What NOT to change

These elements are correct and should be preserved as-is:

- **Three-panel structure** (a / b / c) with colour-coded headers
  (orange / blue / green). This is the figure's strongest design move.
- **Panel a's deployment-gap inset.** The single curve falling from
  oracle (~0.7) to uncalibrated (~0.3) is the correct shape; do not
  add the FAB recovery curve here (panel c3 does that). Panel a is
  meant to show *the problem*, not *the solution*.
- **Architecture row in panel c1.** Clements / Reck / MRR bank / PIN
  in that order matches the manuscript's standard architecture
  ordering (§2.3, §3.5, Fig. 4).
- **Task row in panel c1.** classification / reconstruction / motion
  generation matches the manuscript's three task families (§2.1, §2.5).
- **Block-structured covariance heatmap in panel c2.** The block
  diagonal with three coloured blocks (`θ`, `φ`, `r`) is the correct
  visual encoding of the FAB prior's anisotropy.
- **No physical chip image.** The absence of a chip is a deliberate
  honesty choice (this work is digital-twin only); do not add a chip
  rendering during the fix pass.
- **Bottom plot in panel c3.** The five-line layout (oracle dashed,
  uncalibrated dotted, FAB / weak / no prior solid) and its colour
  coding are correct.

---

## 7. Open questions for the designer

The author needs the following clarifications before the fix pass starts:

1. **Source format.** Is the figure native in Adobe Illustrator (`.ai`),
   Affinity Designer (`.afdesign`), Figma, or SVG? The fix list above
   assumes vector source; if the source is rasterised, the equations
   will need to be re-typeset rather than edited in place.
2. **Equation engine.** Are the equations rendered via LaTeX
   (`\frac{}{}`-style math), or set with a math-aware font like STIX
   Two Math? If LaTeX, please share the input strings used; if STIX,
   please confirm the symbol map for `θ`, `φ`, `Δλ`, `ξ`, `η`.
3. **Layer naming.** If the source file is layered, please use the
   sub-panel keys above (`a`, `b1`, `b2`, `c1`, `c2`, `c3`) as the
   top-level layer names so the author and designer can refer to the
   same regions in revisions.
4. **Final export size.** Recommended: PDF at 1.0× the on-page size
   (Nature double-column width = 180 mm) plus a 300-DPI PNG copy for
   review. Please confirm.
5. **Font.** Please use Helvetica (Nature standard), Arial (Helvetica
   fallback), or DejaVu Sans (open-source fallback). The current draft
   appears to use a Helvetica-like sans; confirm.

---

## Appendix A — draft caption (manuscript-side)

> **Fig. 1 │ Physics-informed Bayesian calibration of photonic neural
> networks under deployment drift.** **a**, Motivation. A trained
> photonic neural network drifts from its design operating point under
> fabrication tolerances, thermal cross-talk, slow phase drift and
> readout noise (callout arrows). The deployment gap is a persistent
> reduction of test accuracy across deployment windows (inset; oracle
> dashed at the trained accuracy, uncalibrated curve dotted at the
> deployed-device accuracy). **b**, Method. *Top:* a calibrated
> device-level digital twin (a *simulated device-response library*; from
> Lumerical varFDTD and MODE-eigensolver lookup tables of the
> as-fabricated photonic primitives) is converted into a
> block-structured fabrication-scale (FAB) prior covariance Σ₀ in four
> Monte-Carlo steps (left to right). *Bottom:* the per-window
> calibration loop. The latent device state z_w (block-vectorised
> across splitting angles θ, external phases φ, ring-detuning Δλ and
> round-trip phase φ_rt — abbreviated `r` in the figure for layout
> compactness; full Methods §3.5) is updated by a Bayesian posterior
> over a probe response y_w = h(z_w, x_w) + η_w; the posterior mean and
> covariance feed a control update u_w = f(μ_w, Σ_w) that re-targets
> z_ref. The drift kernel z_{w+1} = z_w + u_w + ξ_w (orange box; ξ_w ∼
> N(0, Σ_drift)) is calibrated to published silicon-photonic drift
> measurements. **c**, Importance. *Top:* the same calibration loop
> applies architecture-agnostically to four photonic primitives
> (Clements MZI mesh, Reck MZI mesh, microring resonator bank, hybrid
> photonic neural network) across three task families (image
> classification, image reconstruction, sequential motion generation).
> *Middle:* the FAB prior's block-anisotropic structure (heatmap)
> delivers a positive calibration gain on cells where the unidentified
> phase subspace overlaps the prior's narrow blocks; an isotropic prior
> does not (bar chart; mean ± s.d. of the FAB-versus-Weak gap across the
> 16-cell architecture × dataset matrix). *Bottom:* drift-resilient
> deployment of a representative cell (Clements classification on
> Fashion-MNIST, σ_θ = 0.020 rad/window, W = 50 deployment windows): the
> FAB-calibrated arm holds within a few percent of the oracle
> throughout the horizon; weak-prior and no-prior controls collapse.
> All experiments here run on the digital twin; physical-hardware
> validation is reserved for follow-up work (Discussion §4.5).

End of fix list. Total: **5 MUST**, **6 SHOULD**, **3 NICE**.

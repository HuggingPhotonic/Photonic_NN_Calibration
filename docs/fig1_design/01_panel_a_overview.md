# Panel a — Deployment-time gap (concept overview, v3)

## Purpose

Show, at a glance, the **structural problem** the paper addresses: a digitally trained operating point $z_\mathrm{ref}$ becomes inaccessible after deployment because fabrication, drift and noise displace the realised state $z_w$ from $z_\mathrm{ref}$. The framework's job is to recover $z_w$ on-line and re-target $z_\mathrm{ref}$.

This is the panel where the **non-photonic reader** decides whether to keep reading. It must convey the *why* of the work, not the *how*.

## v3 design philosophy (changed from v2)

The v2 version drew the digital twin and the physical chip as two equally-weighted endpoints connected by a "deployment" arrow that crossed both. In context of the manuscript text (§2.1, §3.1, §3.2 all explicitly state the framework runs entirely on a calibrated digital twin and that hardware validation is reserved for follow-up work), this layout was misleading: it implied the chip was an experimental endpoint when in fact it is a future-work target.

**v3 reweights visual mass to match the text:**

1. **The digital-twin substrate is the main stage.** All experimental dataflow (drift kernel → posterior inference → control update) happens **inside** the digital-twin block. The block is large, sharp-edged, fully saturated, labelled with the actual scope of the paper.
2. **The physical chip is a future-work target.** It still appears (a photonic-AI hero figure without a chip looks like a software paper), but with explicit visual demotion: dashed border, desaturated palette, smaller footprint, labelled as the deployment target the framework points toward, not as an experimental partner.
3. **The forward arrow is split.** A small *internal* drift arc lives inside the digital twin (this is what the framework actually consumes); a separate *dashed* forward arrow points from the digital twin to the chip and is labelled "future deployment", not "deployment".

This change is downstream of the §2.1 / §3.1 / §3.2 textual revisions that elevated digital twin to "methodological substrate".

## What changed from v2 (and from current `overview.pdf`)

| v2 (previous design) | v3 (this design) |
|---|---|
| Digital twin and chip drawn at equal visual weight | Digital twin is the main stage; chip is demoted (dashed border, desaturated, smaller) |
| Drift arrow crosses both endpoints | Drift arrow lives **inside** the digital-twin block; a separate dashed arrow points to the chip with label "future deployment" |
| Label "Digital twin" / "Physical chip" | Label "Calibrated digital twin (this work)" / "Physical chip (future deployment target)" |
| Implies the framework spans both | Reflects the manuscript: framework operates entirely within the digital twin |

The v3 ↔ current `overview.pdf` differences are unchanged from v2 (Gaussian focus, real device renderings, mini-result inset, 3-tier visual hierarchy).

## Layout (within the panel's bounding box)

```
┌────────────────────────────────────────────────────────────────────────────┐
│ ╔═════════════════════════════════════════════════╗                        │
│ ║  CALIBRATED DIGITAL TWIN (this paper's substrate)║                       │
│ ║                                                  ║                       │
│ ║  ┌──────────────┐                                ║   ┊╌╌╌╌╌╌╌╌╌╌╌╌╌╌┊  │
│ ║  │  z_ref       │  internal drift arc            ║   ┊  Physical    ┊  │
│ ║  │  (design     │  ────╲                         ║   ┊  chip        ┊  │
│ ║  │   point)     │       ╲       ξ_w              ║   ┊  (future     ┊  │
│ ║  └──────────────┘        ────→ z_w               ║   ┊   deployment ┊  │
│ ║                                ↓                 ║   ┊   target)    ┊  │
│ ║  FAB prior derived from        │                 ║   ┊              ┊  │
│ ║  the same digital-twin LUT     ↓                 ║   ┊  dashed      ┊  │
│ ║  (Lumerical varFDTD/MODE)      posterior infer.  ║   ┊  + grey      ┊  │
│ ║                                ↓                 ║   ┊  + smaller   ┊  │
│ ║                                control u_w       ║   ┊              ┊  │
│ ║                                ↓                 ║   ┊╌╌╌╌╌╌╌╌╌╌╌╌╌╌┊  │
│ ║                                back to z_ref     ║                       │
│ ╚═════════════════════════════════════════════════╝                        │
│                          ┊┄┄┄┄ future deployment ┄┄┄┄→ (dashed)            │
│                                                                            │
│   π_FAB (red, narrow on θ)                π_w⁻ (green, drifted)            │
│   ┊                                       ┊                                │
│   ┊  (Gaussians live in the white space   ┊                                │
│   ┊   below the digital-twin block; they  ┊                                │
│   ┊   illustrate the *prior* on z_w that  ┊                                │
│   ┊   the digital twin instantiates)      ┊                                │
│                                                                            │
│  ┌────── result preview (mini Fig 4 cell) ──────────────────────────┐      │
│  │  oracle ─────────────────────────────  0.92                       │      │
│  │  cal    ───────╲╱╲╱──────────────────  + close gap +0.92         │      │
│  │  uncal  ╲                                                          │      │
│  │           ╲ ╲ collapse to ~0.4                                    │      │
│  └─────────────────────────────────────────────────────────────────┘      │
└────────────────────────────────────────────────────────────────────────────┘
```

Key change from v2: the **double-line bordered block** containing the digital twin makes its boundary visually unmistakable. Everything inside the block is "this paper". The chip outside the block, with its dashed border, is "future".

## Visual elements

### 1. Digital-twin substrate block (top-left ~55% of panel width, full height of the upper region)

- **Visual treatment:** double-line border (1.6 pt outer, 0.6 pt inner with 1 pt gap between), fully saturated background, sharp corners. The double border is the panel's strongest framing cue.
- **Internal contents:**
  - Stylised line-drawing of the simulated MZI mesh on the upper-left corner (~30% of block area).
  - A small drift arc inside the block, with arrowhead pointing from $z_\mathrm{ref}$ to a dotted-circle "$z_w$" position offset by a few units (visualises one drift step in the digital twin's coordinate system).
  - A vertical mini-flow on the right of the mesh schematic: "FAB prior → posterior inference → control update → back to $z_\mathrm{ref}$" with thin downward arrows.
- **Block label:** "**Calibrated digital twin (this paper's substrate)**" placed in the block's top-left corner, 8 pt Helvetica bold.
- **Sub-label:** "Lumerical varFDTD / MODE LUT • 16-mode mesh", 6.5 pt italic, neutral grey.

### 2. Physical-chip target (right ~25% of panel width, smaller than the digital-twin block)

- **Visual treatment:** dashed border (1.0 pt, dash pattern `(2, 2)`), 60% saturation (multiply alpha by 0.55 on the rendered chip pixels), corners slightly rounded (`pad=0.04`). 
- **Visual size:** approximately 75% the area of the digital-twin block — the size difference makes the demotion legible without a label.
- **Annotation:** "Physical chip" 8 pt; sub-annotation "(future deployment target)" 6.5 pt italic, in the demotion-grey colour.
- **Placeholder note:** until the phase-C tier-1 GDS export is licensed, use a vector schematic of a packaged photonic chip in low-saturation greens (a stand-in, not pretending to be a real photo). Add an optional small annotation "phase-C tier-1 GDS pending" in 5.5 pt italic grey at the bottom-right of the chip.

### 3. Drift representation — split into two arrows

The single "drift arrow" of v2 is replaced by two distinct arrows:

**3a. Internal drift arc** (within the digital-twin block):
- A short curved arrow from a "$z_\mathrm{ref}$" marker to a "$z_w$" marker, roughly 1/3 of the block width.
- Annotation along the arc: "drift kernel $\xi_w$ • thermal • phase • readout noise", 7 pt italic, neutral grey.
- This is the arrow the framework actually consumes.

**3b. Future-deployment arrow** (between the digital-twin block and the chip):
- A horizontal *dashed* arrow (`linestyle='--'`, lw=1.0, dash pattern `(3, 2)`) from the right edge of the digital-twin block to the left edge of the chip.
- Single annotation above the arrow, in 7 pt italic grey: "future deployment".
- **No** drift glyphs along this arrow — the drift conversation belongs inside the digital-twin block.

This split is the structural change v3 introduces. It removes the misleading "experiment-spans-both-substrates" reading.

### 4. Two Gaussian distributions (centre-bottom, ~35% of panel height)

Same as v2: this is the visual focus of the panel. Both Gaussians are *interpretations of $z_w$ inside the digital-twin coordinate system* — i.e., they are not separately attached to the chip block.

To make this explicit, the Gaussians sit **directly below the digital-twin block**, not horizontally between the digital twin and the chip. They are conceptually inside the substrate, and their position reflects that.

- **$\pi_\mathrm{FAB}$** (left, red): tall and narrow on $\theta$, fat on $\varphi$.
- **$\pi_w^-$** (right, green): same centre, isotropically broadened.
- Annotations identical to v2.

### 5. Result-preview mini-line plot (bottom-right strip, ~12% of panel height)

Unchanged from v2. The preview lives below the digital-twin block; like the Gaussians, it is conceptually inside the substrate.

## Colour assignments (v3 update)

| Element | Colour role | Hex | Notes |
|---|---|---|---|
| Digital-twin block border | `neutral_dark` (double line) | `#272727` | Main framing cue |
| Digital-twin sub-label | `fab` | `#0F4D92` | "this paper's substrate" |
| Digital-twin internal drift arc | `neutral_dark` | `#272727` | Solid line |
| Internal drift annotation | `neutral_mid` | `#767676` | 7 pt italic |
| Chip border | `drifted` (dashed) | `#A8A8A8` | Demoted |
| Chip body fill | desaturated green | `#C5DBC5` | Saturation 55% of `#7AB07A` |
| Chip annotation | `neutral_mid` | `#767676` | "future deployment target" |
| Future-deployment dashed arrow | `neutral_mid` | `#767676` | Dashed, italic |
| $\pi_\mathrm{FAB}$ contour | `loss_c` (deep red) | `#B64342` | unchanged |
| $\pi_w^-$ contour | `gain_c` (deep green) | `#8BCF8B` | unchanged |
| Mini-plot oracle / cal / uncal | `oracle` / `fab` / `drifted` | `#272727` / `#0F4D92` / `#CFCECE` | unchanged |

The deliberate **palette contrast** between the digital-twin block (saturated, solid border, dark text) and the chip target (desaturated, dashed border, grey text) does the heavy lifting of the demotion.

## No-occlusion checks (updated)

1. The digital-twin block's double border has at least 4 pt clearance from any internal element, including the mesh schematic and the drift arc.
2. The internal drift arc and the FAB-prior-to-control vertical flow do not overlap; they are visually separated by at least 12 pt of horizontal whitespace.
3. The dashed future-deployment arrow lives in the white margin between the digital-twin block and the chip target, with at least 6 pt clearance from either block's border.
4. The Gaussians and the mini-plot sit below the digital-twin block in their own rows; they never enter the chip-target region of the panel (i.e. there is a vertical white-space gutter between the chip target and the lower elements).
5. All annotations live in white space, never inside any contour, block, or rendering. The chip's "(future deployment target)" sub-annotation lives below the chip's bottom border, not inside the chip rectangle.

## Implementation skeleton (matplotlib, v3)

```python
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.gridspec import GridSpec
from src.viz import apply_publication_style, color_for

apply_fig1_style()
fig = plt.figure(figsize=(8.5, 4.4))
gs = GridSpec(
    nrows=3, ncols=2, figure=fig,
    height_ratios=[0.50, 0.30, 0.20],
    width_ratios=[0.72, 0.28],          # digital-twin block much wider
    hspace=0.30, wspace=0.18,
    top=0.93, bottom=0.06, left=0.04, right=0.96,
)

# Top-left: digital-twin substrate block (spans col 0 of row 0)
ax_dt = fig.add_subplot(gs[0, 0]); ax_dt.set_axis_off()
# Double-bordered substrate frame
outer = FancyBboxPatch((0.02, 0.04), 0.96, 0.92,
                       boxstyle="round,pad=0.005",
                       linewidth=1.6, edgecolor="#272727",
                       facecolor="white", zorder=1)
inner = FancyBboxPatch((0.025, 0.045), 0.95, 0.91,
                       boxstyle="round,pad=0.005",
                       linewidth=0.6, edgecolor="#272727",
                       facecolor="white", zorder=2)
ax_dt.add_patch(outer); ax_dt.add_patch(inner)
ax_dt.text(0.05, 0.92, "Calibrated digital twin (this paper's substrate)",
           fontsize=8.5, fontweight="bold", color="#272727")
ax_dt.text(0.05, 0.86, "Lumerical varFDTD / MODE LUT  ·  16-mode mesh",
           fontsize=6.5, style="italic", color="#767676")
# ... mesh schematic + internal drift arc + vertical flow

# Top-right: chip target (col 1 of row 0)
ax_chip = fig.add_subplot(gs[0, 1]); ax_chip.set_axis_off()
chip_box = FancyBboxPatch((0.05, 0.10), 0.90, 0.80,
                          boxstyle="round,pad=0.02",
                          linewidth=1.0, linestyle="--",
                          edgecolor="#A8A8A8",
                          facecolor="#C5DBC5", alpha=0.55)
ax_chip.add_patch(chip_box)
ax_chip.text(0.5, 0.05, "Physical chip", fontsize=8,
             ha="center", va="bottom", color="#767676",
             fontweight="bold")
ax_chip.text(0.5, -0.02, "(future deployment target)",
             fontsize=6.5, style="italic", ha="center", va="top",
             color="#767676")

# Future-deployment dashed arrow (drawn as figure-coord overlay so it can
# cross the column boundary).
fig.patches.append(FancyArrowPatch(
    (0.74, 0.78), (0.81, 0.78),
    transform=fig.transFigure,
    linestyle="--", linewidth=1.0,
    arrowstyle="->", color="#767676",
))
fig.text(0.775, 0.81, "future deployment",
         fontsize=7, style="italic", ha="center",
         color="#767676")

# Mid row: the two Gaussians (spans both columns -- they belong to the
# substrate, not to the chip).
ax_gauss = fig.add_subplot(gs[1, :])
# ... (Gaussian contour code, unchanged from v2)

# Bottom row: mini-result inset
ax_mini = fig.add_subplot(gs[2, :])
# ... (3-line trajectory)

fig.savefig("z_paper_writing/figures/fig1_panel_a.pdf",
            bbox_inches="tight", dpi=300)
```

The implementation function names in `panel_a_overview.py` should be updated to reflect the new structure:

| Current function | v3 function |
|---|---|
| `_draw_digital_twin(ax)` | `_draw_substrate_block(ax)` |
| `_draw_drift_arrow(ax)` | (split into) `_draw_internal_drift(ax)` + `_draw_future_deployment(fig)` |
| `_draw_physical_chip(ax)` | `_draw_chip_target(ax)` (with demotion treatment) |
| `_draw_gaussian_pair(ax)` | unchanged |
| `_draw_mini_result(ax)` | unchanged |

## Caption snippet (for the LaTeX caption)

> **a** Deployment-time gap on photonic neural networks. The framework operates on a calibrated device-level digital twin (Lumerical varFDTD / MODE-eigensolver lookup tables, drift kernel anchored to published silicon-photonic measurements; see Methods). Internal arrow inside the substrate block: per-window drift $\xi_w$ displacing the realised state $z_w$ from the design point $z_\mathrm{ref}$. Dashed future-deployment arrow: validation against physical hardware is reserved for follow-up work (Discussion §\ref{subsec:hardware-edge}). Lower row: the FAB prior $\pi_\mathrm{FAB}$ (red, block-anisotropic on $\theta, \varphi$) and the predictor $\pi_w^-$ (green, broadened by $\Sigma_\mathrm{drift}$); the $\pi_\mathrm{FAB}$ contraction on the splitting-angle block is the shape that drives the framework's recovery (see Fig. 4).

## Open questions for the user

1. **Chip rendering source.** With the v3 demotion, the chip no longer needs to be photo-realistic — a vector schematic in low-saturation greens is now the *intended* aesthetic. Confirm: vector schematic, not chasing a photograph.
2. **Mesh schematic style inside the substrate block.** Same question as v2: stylised line drawing of the 16-mode Clements mesh, or a richer 3D-ish render? Recommendation: line drawing (matches the rest of the visual language).
3. **Mini-plot ambassador cell.** Same question as v2: Reck Class · Fashion (FAB +0.97, the cleanest cell) or Clements Class · Fashion (the canonical paper cell)? Recommendation unchanged: Reck Class for v3 too — it gives the cleanest visual story.
4. **Internal drift arc shape.** Should the arc be drawn from a specific $z_\mathrm{ref}$ glyph (e.g. a star marker) to a $z_w$ glyph (e.g. a circled-X), or as a generic curved arrow with text labels? Recommendation: glyph-anchored — it ties the cartoon to the equation glyphs the reader sees later in panel c.

## v3 design rationale (audit trail)

This document is downstream of the user's question on 2026-05-04: *"那 fig1 在作图的时候是否应该弱化 digital twin？"* (Should Fig 1 visually de-emphasise digital twin?).

The conclusion of the three-lens audit (honest-paper-boundaries / hero-figure design / reviewer expectation) was: **do not de-emphasise digital twin — it is the substrate. De-emphasise the physical chip instead, because it is a future-work target.** This document encodes that conclusion as a buildable specification.

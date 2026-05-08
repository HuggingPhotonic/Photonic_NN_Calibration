# Panel d — Rank-anisotropy mechanism (cartoon)

## Purpose

Visualise the paper's **central explanatory machinery** — the rank-anisotropy argument — in a single cartoon. The mechanism is invoked four times in the manuscript (§2.2, §2.3, §2.4, §4) but never drawn. Until now the reader had to reason from prose and statistics; panel d gives them a single referent picture.

## What the mechanism says, in one sentence

> The task-gradient covariance $G_T$ leaves a low-rank unidentified subspace $V_T^\perp$; the FAB prior covariance $\Sigma_\mathrm{FAB}$ has block-anisotropic structure that *fills* $V_T^\perp$ along the splitting-angle directions but not along the external-phase directions; calibration succeeds when those two structures overlap, fails when they don't.

The cartoon must convey three nested geometric objects: $G_T$, $\Sigma_\mathrm{FAB}$, and their intersection.

## Layout

```
┌──────────────────────────────────────────────────────────────────────┐
│  Mechanism cartoon: rank-anisotropy intersection                     │
│                                                                      │
│            θ-block axes (28 splitting angles)                        │
│                       ▲                                              │
│                       │                                              │
│                       │      ┌─────────────────────────┐             │
│                       │     ╱                           ╲            │
│                       │    ╱   FAB prior Σ_FAB           ╲           │
│                       │   ╱   (red ellipsoid;             ╲          │
│                       │  ╱     narrow on θ, broad on φ)    ╲         │
│                       │ ╱                                   ╲        │
│                       ●──── identifiable ─────●  φ-axis ──→          │
│                       │ ╲      subspace      ╱                       │
│                       │  ╲    (green band)  ╱                        │
│                       │   ╲                ╱                         │
│                       │    ╲              ╱                          │
│                       │     ╲────────────╱                           │
│                       │                                              │
│                       │  ┌─────────────────────────────────┐         │
│                       │  │  task gradient cone V_T          │         │
│                       │  │  (dark blue; thin sheet aligned  │         │
│                       │  │   with θ-axis, low rank)         │         │
│                       │  └─────────────────────────────────┘         │
│                                                                      │
│   Annotations (placed in the white margins):                         │
│     • "rank ≈ 8 / 240"                                               │
│     • "$\sigma_\theta \ll \sigma_\varphi$ : block-anisotropic prior" │
│     • "intersection = identifiable directions"                       │
│     • "outside intersection = prior-determined directions"           │
└──────────────────────────────────────────────────────────────────────┘
```

## Visual elements

### 1. Coordinate frame

- 2D projection of the (high-D) parameter space.
- X-axis: external-phase block ($\varphi$), 28 dimensions, drawn here as a single broad axis.
- Y-axis: splitting-angle block ($\theta$), 28 dimensions, drawn as a single narrow axis.
- The disparity in axis "thickness" is itself part of the message: the prior is anisotropic in this 2D cartoon space.

### 2. The FAB prior ellipsoid (red, large)

- Drawn as a 2D ellipse centred on the origin.
- **Narrow** in the y-direction ($\sigma_\theta = 0.095$ rad) and **broad** in the x-direction ($\sigma_\varphi = \pi/\sqrt{3}$ rad).
- Aspect ratio in the cartoon: width:height ≈ 6:1 (visually amplifying the 19× ratio of $\sigma_\varphi/\sigma_\theta$).
- Edge: 1.4 pt, colour `loss_c` `#B64342`.
- Fill: `loss_a` `#F6CFCB` at α=0.45.

### 3. The task-gradient cone $V_T$ (dark blue, narrow)

- A long, thin sheet aligned with the y-axis (the θ-direction).
- Drawn as a narrow rectangle or thin diamond.
- Width:height ≈ 1:8 — the *opposite* aspect of the prior, intentionally.
- Edge: 1.4 pt, colour `fab` `#0F4D92`.
- Fill: `fab_light` `#3775BA` at α=0.55.
- Annotation arrow pointing inward: "rank $\approx$ 8 / 240" (sourced from the §2.3 measurement).

### 4. The intersection (green band)

- The 2D set where both the prior ellipsoid AND the task-gradient cone have support.
- Drawn as a stadium-shaped green region in the centre.
- Fill: `gain_b` `#AADCA9` at α=0.7; thin contour edge.
- This is the "identifiable subspace" — the directions the calibrator can move along because both the data and the prior point at them.
- Annotation: "**identifiable subspace** (data + prior agree)".

### 5. The complementary regions (where calibration fails)

- The part of the prior ellipsoid OUTSIDE the task-gradient cone is a "prior-only" region — calibration here moves $\mu_w$ toward the prior's centre, regardless of data, because the data is insensitive to those directions.
- Annotation arrow pointing into the wide horizontal extent of the red ellipsoid: "**prior-determined**: data has no leverage; FAB anchors here".

### 6. Architecture comparison row (very small, bottom-right)

A 1-row strip of 4 mini-cartoons showing the same intersection but with different prior shapes:
- Clements: red broad-on-φ ellipse, identical to the main cartoon. **Big intersection.** ✓
- Reck: same as Clements (anisotropy from same MZI primitive). **Big intersection.** ✓
- MRR: round ellipse (isotropic prior on the single ring control). **Smaller intersection.** ≈
- PIN: round ellipse (composite isotropic prior). **No intersection enrichment.** ✗

This 1-row strip is the **predictive** part of the cartoon: "the mechanism predicts which architectures benefit from FAB". It connects panel d to panel a's claim and to Fig. 4.

## No-occlusion checks

1. The FAB ellipse and the task-gradient cone both sit on the axes; their fills are translucent so the green intersection is visible through both.
2. All annotations live in the white space outside the ellipse and the cone; arrows point inward.
3. The architecture-comparison strip at the bottom-right is small (≈ 30 mm × 8 mm) and never overlaps the main cartoon.
4. Coordinate-axis arrows have generous head-padding so the axis labels (θ, φ) are not crowded.

## Why this drawing communicates the mechanism

- **Aspect-ratio asymmetry** between the prior (wide) and the task-gradient cone (tall) immediately conveys that they are **structurally different directions**.
- **Green intersection** is geometrically smaller than either parent shape, communicating "the identifiable subspace is the *bottleneck*, not the prior or the gradient alone".
- **Architecture comparison strip** turns the cartoon from "describing one cell" into a **predictive principle**.

## Implementation skeleton

```python
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, FancyArrowPatch
from src.viz import apply_publication_style, color_for

apply_publication_style("paper")
fig, ax = plt.subplots(figsize=(4.5, 3.6))

# Coordinate frame
ax.set_xlim(-2.0, 2.0); ax.set_ylim(-1.2, 1.2)
ax.spines["left"].set_position("zero")
ax.spines["bottom"].set_position("zero")
ax.spines["right"].set_visible(False); ax.spines["top"].set_visible(False)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel(r"$\varphi$ block (28 dim)", fontsize=8, ha="right", x=0.97)
ax.set_ylabel(r"$\theta$ block (28 dim)", fontsize=8, va="top",   y=0.97,
              rotation=0)

# 1. FAB prior ellipsoid
prior = Ellipse(xy=(0, 0), width=3.4, height=0.55,
                facecolor=color_for("loss_a"), edgecolor=color_for("loss_c"),
                alpha=0.45, lw=1.4, label=r"$\Sigma_\mathrm{FAB}$")
ax.add_patch(prior)

# 2. Task-gradient cone (vertical sheet)
cone = Rectangle(xy=(-0.18, -1.0), width=0.36, height=2.0,
                 facecolor=color_for("fab_light"), edgecolor=color_for("fab"),
                 alpha=0.55, lw=1.4, label=r"$V_T$ (rank $\approx 8/240$)")
ax.add_patch(cone)

# 3. Intersection (green band; computed analytically)
inter = Ellipse(xy=(0, 0), width=0.36, height=0.55,
                facecolor=color_for("gain_b"), edgecolor=color_for("gain_c"),
                alpha=0.75, lw=1.0)
ax.add_patch(inter)

# 4. Annotations -- ALL outside the shapes
ax.annotate(r"identifiable subspace" + "\n(data + prior agree)",
            xy=(0.18, 0.28), xytext=(0.85, 0.85),
            arrowprops=dict(arrowstyle="-", lw=0.6,
                            color=color_for("neutral_dark")),
            fontsize=7.5, ha="left")
ax.annotate(r"prior-determined: $\sigma_\varphi \gg \sigma_\theta$",
            xy=(1.2, -0.1), xytext=(1.0, -0.95),
            arrowprops=dict(arrowstyle="-", lw=0.6,
                            color=color_for("neutral_dark")),
            fontsize=7.5, ha="left")
ax.annotate(r"task gradient" + "\n" + r"$\mathrm{rank}_{90\%} \approx 8/240$",
            xy=(-0.18, 0.6), xytext=(-1.95, 0.65),
            arrowprops=dict(arrowstyle="-", lw=0.6,
                            color=color_for("neutral_dark")),
            fontsize=7.5, ha="left")

# 5. Architecture comparison strip (bottom-right inset)
# ... (4 mini-cartoons in 1x4 inset axes)

fig.savefig("z_paper_writing/figures/fig1_panel_d.pdf",
            bbox_inches="tight", dpi=300)
```

## Caption snippet (for the LaTeX caption)

> "**d** Rank-anisotropy mechanism. The task-gradient subspace $V_T$ (dark blue sheet) is low-rank and aligned with the splitting-angle block; the FAB prior ellipsoid $\Sigma_\mathrm{FAB}$ (red, dashed) is broad on the external-phase block and narrow on the splitting-angle block. The intersection (green band) is the *identifiable subspace* — the only directions the calibrator can move $\mu_w$ along without help from the prior. The mechanism predicts that architectures whose prior covariance lacks the $\sigma_\theta \ll \sigma_\varphi$ contrast (e.g. MRR, PIN) cannot exploit the same intersection enrichment; the bottom-right strip shows the four architecture variants ranked by predicted benefit."

## Open questions

1. The "task-gradient cone $V_T$" is rendered here as a **rectangle** in 2D for legibility. Reviewers occasionally ask why a "cone" looks like a rectangle. I think the rectangle is fine because the 2D projection of a higher-D cone IS a rectangle. If you prefer a "wedge" or "narrow triangle" shape, say so.
2. Should I add **a 3D version** (using `mpl_toolkits.mplot3d`) for the supp? The 3D version would show $\theta$, $\varphi_1$, $\varphi_2$ as three axes and the intersection as a true 2D-in-3D region. More visually striking but harder to read. **Recommendation: skip 3D version unless reviewers request it.**
3. The bottom-right architecture-strip relies on the reader understanding that "round = isotropic = no enrichment". I think that's clear from context, but if you'd prefer explicit ✓/✗ markers under each mini-cartoon, easy to add.

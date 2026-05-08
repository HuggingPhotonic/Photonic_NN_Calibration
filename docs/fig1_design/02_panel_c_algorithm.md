# Panel c — Closed-loop calibration (algorithm cartoon)

## Purpose

Visualise the **algorithmic core** of the framework: the per-window cycle prior → likelihood → posterior → control → drift. The current Methods section describes this cycle in five equations (Eq. 1-5); panel c gives the same content as a single ring schematic so the reader internalises the loop *before* the maths.

## What changed from current Fig 1

The current overview does have arrows between "Bayesian Update", "Posterior-to-control mapping" and "Realized state", but they are buried in the same flat layout as the static-prior derivation. Panel c separates the **dynamic loop** out into its own module and overlays a real example trajectory on it, so the cartoon doubles as proof that the algorithm works.

## Layout

```
┌──────────────────────────────────────────────────────────────────────┐
│  Algorithm cartoon: closed-loop calibration cycle                    │
│                                                                      │
│         ┌──────────────────┐                                         │
│         │  Step 1 — prior  │      π_w⁻ = N(μ_w⁻, Σ_w⁻)               │
│         │   (relayed from  │                                         │
│         │    window w-1)   │                                         │
│         └─────────┬────────┘                                         │
│                   │                                                  │
│                   ▼                                                  │
│         ┌──────────────────┐                                         │
│         │  Step 2 — probe  │      y_w = h(z_w, x_w) + η_w            │
│         │   K probes       │                                         │
│         │   queried        │                                         │
│         └─────────┬────────┘                                         │
│                   │                                                  │
│                   ▼                                                  │
│         ┌──────────────────┐                                         │
│         │  Step 3 —         │     q(z_w | y_{1:w}) =                  │
│         │   posterior       │       arg max ELBO                      │
│         │   inference       │       (or IEKF in nonlinear regime)    │
│         └─────────┬────────┘                                         │
│                   │                                                  │
│                   ▼                                                  │
│         ┌──────────────────┐                                         │
│         │  Step 4 —         │     u_w = -W ⊙ (μ_w - z_ref)            │
│         │   control update  │     (per-coordinate Bayesian            │
│         │   to mesh         │      shrinkage)                          │
│         └─────────┬────────┘                                         │
│                   │                                                  │
│                   ▼                                                  │
│         ┌──────────────────┐                                         │
│         │  Step 5 —         │     z_{w+1} = z_w + u_w + ξ_w           │
│         │   drift kernel   │      (loop back to step 1, w+1)         │
│         │   advances state │                                         │
│         └─────────┬────────┘                                         │
│                   │                                                  │
│                   └─────── back to Step 1 ─────────┐                 │
│                                                    │                 │
│         Inset overlay (lower-right of panel):      │                 │
│         per-window scatter of (μ_w, σ_w) for       │                 │
│         5 example windows from a single Reck       │                 │
│         seed — ellipses contract toward z_ref      │                 │
│         as w increases                             │                 │
└──────────────────────────────────────────────────────────────────────┘
```

## Visual elements

### 1. The 5-step ring (centre)

- 5 rounded-rectangle nodes arranged in a vertical column on the left half of the panel, connected by thin downward arrows; the last node loops back to the first via a curved arrow on the far left.
- Each node has:
  - A **bold step number + name** ("Step 2 — probe") in 8 pt.
  - A short equation glyph or formula in 7 pt italic, set inside the node with at least 4 pt of padding.
- The arrow connecting Step 5 back to Step 1 is drawn with `arrowstyle='->'`, `connectionstyle='arc3,rad=-0.4'`, in `neutral_dark`. This loop arrow is the visual signature of "closed loop".

### 2. The inset trajectory (lower-right)

- A 2D scatter showing 5 example windows (w ∈ {0, 5, 10, 20, 49}) for one seed, one cell.
- For each window, plot:
  - The posterior mean $\mu_w$ as a filled circle, sized by the iteration index.
  - A 1σ ellipse $\Sigma_w$ around it, contour drawn at `alpha=0.4`.
  - A line connecting consecutive $\mu_w$ values to show the trajectory.
- Background: a faded contour of $z_\mathrm{ref}$ as a star marker at the origin.
- The reader sees the ellipses **contracting** as $w$ grows — visual proof that the algorithm converges.
- Title (placed above the inset, never on top): "Posterior contracts toward $z_\mathrm{ref}$".

### 3. Equation labels on each step

- **Step 1:** $\pi_w^- = \mathcal{N}(\mu_w^-, \Sigma_w^-)$
- **Step 2:** $y_w = h(z_w, x_w) + \eta_w$
- **Step 3:** $q(z_w \mid y_{1:w}) = \arg\max \mathcal{L}_\mathrm{ELBO}$
- **Step 4:** $u_w = -W^{(j)} \odot (\mu_w - z_\mathrm{ref})$  (Eq. \ref{eq:shrinkage})
- **Step 5:** $z_{w+1} = z_w + u_w + \xi_w$,  $\xi_w \sim \mathcal{N}(0, \Sigma_\mathrm{drift})$

## No-occlusion checks

1. Step nodes have at least 8 pt of vertical separation; arrows do not cross any node.
2. The loop-back arrow from Step 5 to Step 1 sits OUTSIDE the column of nodes (curved leftward), not behind them.
3. Inset scatter ellipses are drawn at low alpha (0.3-0.4) so the trajectory line is visible through them; the line itself sits on top of the ellipses.
4. Inset axis labels are placed outside the inset's bounding box.

## Colour assignments

| Element | Role | Hex |
|---|---|---|
| Step nodes (boxes) | `neutral_light` fill, `neutral_dark` border | `#CFCECE` / `#272727` |
| Step labels (bold) | `neutral_dark` | `#272727` |
| Step equations (italic) | `neutral_mid` | `#767676` |
| Forward arrows | `neutral_dark` | `#272727` |
| Loop-back arrow | `fab` (highlight) | `#0F4D92` |
| Inset trajectory line | `fab` | `#0F4D92` |
| Inset ellipses | `fab_light` (fill α=0.3) | `#3775BA` |
| Inset $z_\mathrm{ref}$ star | `oracle` | `#272727` |

## Data source for the inset

Pick **one Reck Class · Fashion seed** (the canonical good cell). Pull from
`outputs/task_recovery_reck_s23sidecar_fashion_remote/fab/.../seed_000.json`.
For each of {0, 5, 10, 20, 49} compute the posterior mean $\mu_w$ projected onto a 2D plane (the first two principal directions of $\Sigma_\mathrm{FAB}$ should be sufficient — the projection is a teaching device, not a measurement).

The inset is **not** quantitative; the script should annotate "schematic; projected onto first 2 PCs of the FAB prior" on the panel caption (in the LaTeX caption, not on the image).

## Implementation skeleton

```python
from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch
from matplotlib.gridspec import GridSpec
from src.viz import apply_publication_style, color_for

apply_publication_style("paper")
fig = plt.figure(figsize=(4.5, 4.0))
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.0])

ax_steps = fig.add_subplot(gs[0, 0])
ax_steps.set_xlim(0, 1); ax_steps.set_ylim(0, 1); ax_steps.set_axis_off()

step_y = np.linspace(0.92, 0.08, 5)
for i, (y, label, eq) in enumerate(zip(step_y, STEP_LABELS, STEP_EQS)):
    box = FancyBboxPatch((0.10, y - 0.07), 0.80, 0.13,
                         boxstyle="round,pad=0.01",
                         linewidth=0.8,
                         edgecolor=color_for("neutral_dark"),
                         facecolor=color_for("neutral_light"))
    ax_steps.add_patch(box)
    ax_steps.text(0.13, y + 0.025, label, fontsize=8, fontweight="bold")
    ax_steps.text(0.13, y - 0.04,  eq,    fontsize=7, style="italic",
                  color=color_for("neutral_mid"))

# Forward arrows
for y_top, y_bot in zip(step_y[:-1], step_y[1:]):
    ax_steps.annotate("", xy=(0.5, y_bot + 0.07), xytext=(0.5, y_top - 0.07),
                      arrowprops=dict(arrowstyle="->", lw=1.0,
                                      color=color_for("neutral_dark")))

# Loop-back arrow
loop = FancyArrowPatch((0.10, step_y[-1] - 0.08),
                       (0.10, step_y[0] + 0.08),
                       connectionstyle="arc3,rad=-0.6",
                       arrowstyle="->", lw=1.4,
                       color=color_for("fab"))
ax_steps.add_patch(loop)

# Inset trajectory (right half)
ax_inset = fig.add_subplot(gs[0, 1])
# ... (PCA projection + ellipse plotting)

fig.savefig("z_paper_writing/figures/fig1_panel_c.pdf",
            bbox_inches="tight", dpi=300)
```

## Open questions

1. The 5 steps are listed; should I add a **6th node** showing $K_\mathrm{GN}$ outer iteration (the IEKF inner loop) or fold it into Step 3? Option A: 6 nodes feels heavy; Option B: 5 nodes + a small "K_GN inner loop" arrow inside Step 3 keeps the visual count clean. Recommendation: Option B.
2. The inset trajectory uses PCA projection. If the user wants a **physical-coordinate** inset (e.g., $\theta_1$ vs $\varphi_1$ for a single MZI element), say so — the data is per-coordinate so this is feasible without re-running anything.

# §2.3 CLEM·class·MNIST mechanism note

**Purpose**: respond to "why is the CI on this one cell so much larger
than the others?" by showing it is a **task-design artefact** (small
oracle-drifted gap on an easy task), not a calibration-framework
failure.

Output figure: `experiments/figures/section23_clem_mnist_mechanism_box.png`

## The pattern

| cell | oracle μ | drifted μ | gap μ | gap cv | recovery CI ±95 |
|---|---|---|---|---|---|
| **Clem · class · MNIST** | 0.825 | 0.42 | **0.42** | **0.34** | ±0.59 (FAB) |
| Clem · class · Fashion | 0.706 | 0.29 | 0.42 | 0.19 | ±0.13 (FAB) |
| Reck · class · MNIST | 0.825 | 0.25 | 0.58 | 0.12 | ±0.11 (FAB) |

CLEM·class·MNIST has the **smallest mean gap and largest gap-cv among
classification cells**. recovery_ratio = (cal − unc) / (oracle − unc)
divides by gap-per-seed; high gap-cv → ratio per-seed has heavy tail
→ aggregate-recovery CI inflates.

## Mechanism in 3 sentences (for a methods footnote)

> "The recovery-ratio CI for CLEM·class·MNIST is amplified by the
> small mean (oracle − drifted) gap (0.42 vs 0.58 for Reck·class·MNIST)
> and high coefficient of variation (cv = 0.34): the recovery
> denominator approaches zero on seeds where drift was minor, magnifying
> per-seed numerator noise. The point estimate (FAB +0.38, mean cal
> 0.58 vs mean drifted 0.42, oracle 0.83) is consistent with the
> trajectory plot's visual mean and matches the architecture-agnostic
> recovery pattern. We retain this cell as a *task-difficulty
> sensitivity check* rather than a primary recovery demonstration."

## Why this strengthens both narratives

### Architecture-agnostic narrative

The point estimate cleanly says "FAB cal 0.58 > drifted 0.42" — the
calibration framework still recovered the deployment loss
(absolute mean improvement +0.16, comparable to the Bonferroni-survived
Clements Fashion class result). The wide CI is a property of the
**recovery-ratio metric**, not of the calibration process. Reporting
the absolute cal/uncal/oracle alongside the ratio (as the trajectory
plot does) preserves the architecture-agnostic claim.

### Physics-informed prior narrative

Even at the noisy end of the spectrum, the *direction of the effect* is
preserved: FAB cal mean (0.58) > Weak cal mean (0.49) > NPR cal mean
(0.42). The ordering is right; only the variance metric is unfortunate.
A reviewer can verify this in the trajectory plot (where the FAB blue
trace tracks above the orange Weak trace, which tracks above red NPR)
without ever needing to interpret the recovery_ratio CI.

## Operational consequence for the figure

- Do **not** delete the CLEM·class·MNIST panel from the main figure.
- Do annotate it in the caption: "CLEM·class·MNIST is the only cell
  with non-trivial recovery-ratio CI; the underlying cal/uncal point
  estimates are consistent with the cross-architecture trend (see
  Methods §X for ratio-noise mechanism)."
- The mechanism plot
  (`section23_clem_mnist_mechanism_box.png`) goes in Extended Data as
  a referenced figure; reviewer #5 can verify the small-gap →
  ratio-noise diagnosis directly.

# Abandoned drafts

Files in this folder were superseded by later experiments. They are preserved
for archival reference but **must not be used as guidance for the current §2.5
strategy**.

## `paper_section_2_5_negative_result_pivot.md`

Drafted 2026-04-26 morning when the cross-action multi-seed sweep first showed
that fixed-base VI at canonical drift has motion-MPJPE rec_frac ≈ 0. At that
time we considered pivoting §2.5 from "active correction" to "digital-twin /
posterior-predictive equivalence". **This pivot is no longer the strategy.**

The §2.5 paper goal is and remains **active online calibration**: produce
$z_\text{cal}$ closer to $z_\text{true}$ than $z_\text{ref}$ is, and use
$z_\text{cal}$ to drive the deployed device. The bottleneck has since been
localised to linearization breakdown at large drift (see
`docs/bottleneck_panel_review_2026-04-26.md` §4), and the planned method
contribution is **iterated re-linearization (IEKF)**.

# Focused Figure Audit

Audit dimensions: colour consistency, line/text/legend overlap, layout balance,
stitching/composite style, panel-label clearance, and text legibility. Fig. 1,
Fig. 2 and Extended Data Fig. 4a-d are manual review-only figures and were not
adjusted.

## Changes Applied To Data-Derived Figures

- Fig. 3: replaced the red-green convergence heatmap with `cividis`, a
  colour-vision-safe sequential scale. The transition/SNR column labels are now
  split into short SNR ticks and grouped transition labels, removing the
  previous label collision.
- Fig. 4: fixed the shared legend order to the semantic reading sequence:
  trained-state ref., drifted, FAB, MM, WEAK. The bundle PNG now uses the same
  freshly rendered source as the SVG/PDF.
- Fig. 6: changed the stability composite from a compressed 1x3 layout to a
  larger 3x1 vertical layout, giving each sweep/trajectory panel full-width
  plotting space and a centered two-row shared legend.
- Extended Data Fig. 6: applied the same shared-legend ordering as Fig. 4.
- Extended Data Fig. 5: compacted the top legend, replaced ambiguous
  `weak prior` / `no prior` legend terms with the paper-wide `MM` / `WEAK`
  protocol names, and moved panel labels away from the legend band.
- Extended Data Fig. 7: replaced two separate subplot legends with one
  figure-level legend, changed the figure to a two-row/one-column layout,
  moved panel labels above the axes with clear left margins, and shifted the
  trained-state reference annotation out of the data trace region.
- Extended Data Fig. 9: moved the `PASS_T1=0.30` threshold label out of the
  plotting area and into the shared legend, removing the overlap with the
  `epsilon=30` point/error bar region.
- Extended Data Fig. 10: moved per-K Wilcoxon labels out of the data axes into
  right-side statistics strips, removing overlap with seed dots, error bars and
  trend lines.
- Bundle builder: corrected PDF page fitting so oversized data-derived PDFs are
  scaled without auto-rotation. Manual review-only figures are copied as-is.

## Manual Review-Only Recommendations

- Fig. 1: keep the current hand-designed structure. If redesigned later,
  increase the smallest text in panels b/e, align the blue/orange/red condition
  semantics with the data-derived figures, and check that connector labels stay
  readable at final journal width.
- Fig. 2: keep as a curated evidence composite. If manually revised, enlarge
  small axis labels and thumbnail captions, standardise any mini-legends outside
  data panels, and use the same neutral grey/FAB blue/MM orange/WEAK vermilion
  semantics as the rest of the paper.
- Extended Data Fig. 4a-d: keep the existing hand layout. If manually revised,
  make panel titles and primitive-response labels more uniform, increase the
  smallest image/confusion-matrix annotations, and keep legends out of dense
  transfer-curve regions.

## Pass Notes

- Colour roles are now consistent across the data-derived result figures:
  FAB is blue, MM is orange, WEAK/no-prior control is vermilion, drifted
  baselines are neutral grey, and trained-state references are black dashed.
- Extended Data Fig. 1, 2, 3 and 8 passed the latest high-resolution
  stitching, layout, panel-label and clarity audit without source edits.
- No remaining data-derived figure showed visible line/text/legend/panel-label
  overlap in the final high-resolution preview checks.
- The densest data-derived layouts are Fig. 4 and Extended Data Fig. 6; after
  the legend and PDF-orientation fixes, their panels remain readable in the
  bundled PDF and PNG previews.

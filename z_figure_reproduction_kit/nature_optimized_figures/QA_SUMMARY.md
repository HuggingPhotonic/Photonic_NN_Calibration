# Nature Figure QA Summary

## Manuscript Logic Readout

The article and supplementary text define the result-figure chain as follows.

- Fig. 1 establishes the problem, FAB prior, Bayesian loop, architecture scope
  and first calibration-gain preview.
- Fig. 2 shows the uncalibrated deployment gap across classification,
  reconstruction and motion generation.
- Fig. 3 tests posterior identifiability under FAB/MM/WEAK priors.
- Fig. 4 is the main cross-architecture Fashion-MNIST recovery evidence.
- Fig. 5 explains when FAB anisotropy produces additional gain.
- Fig. 6 stress-tests the FAB-vs-MM advantage over drift severity, probe
  density and published silicon-photonic drift references.
- Fig. 7 confirms stable dynamic-drift motion recovery over 50 windows.
- Fig. 8 defines the VI/IEKS regime diagnostic.
- Extended Data Fig. 1-3 support the prior derivation and Clements
  identifiability mechanics.
- Extended Data Fig. 4 extends the uncalibrated gap evidence to additional
  architecture/task panels.
- Extended Data Fig. 5 is the exploratory non-photonic information-budget
  sanity check.
- Extended Data Fig. 6 replicates the cross-architecture recovery grid on
  MNIST.
- Extended Data Fig. 7-10 cover N-scaling, KGN mechanism, drift-scale
  robustness and output-only software-corrector controls.

## Optimization Applied

- Built a clean output bundle with stable Nature-style names under
  `bundle/main/` and `bundle/extended/`.
- Preserved the data-derived visual content and did not change data slices,
  statistics, seed counts or panel ordering.
- Treated Fig. 1, Fig. 2 and Extended Data Fig. 4a-d as manual review-only
  figures. These files are copied into the bundle for completeness, but no
  content, sizing or layout adjustment is applied to them.
- Preferred original vector sources where available:
  Fig. 4, Fig. 5, Fig. 6 and Extended Data Fig. 6 include SVG working files.
- Generated missing PNG previews from PDF/SVG sources.
- Generated review PDFs from SVG sources where the original script only
  exported SVG/PNG.
- Repaired oversized PDF media boxes only for data-derived figures when they
  exceeded Nature page-wide limits. The resize operation now preserves the
  original page orientation and disables PDF auto-rotation.
- Updated data-derived figures where the focused audit found presentation
  defects:
  Fig. 3 uses a colour-vision-safe sequential heatmap and non-overlapping
  grouped column labels; Fig. 4 and Extended Data Fig. 6 use the same semantic
  shared-legend order; Fig. 6 now uses a larger 3x1 vertical layout; Extended
  Data Fig. 5 now uses compact paper-wide protocol labels; Extended Data Fig. 7 now uses a two-row/one-column layout with a
  single figure-level legend instead of separate subplot legends; Extended Data
  Fig. 9 moves the PASS threshold label into the legend so it no longer
  overlaps the terminal error bar; Extended Data Fig. 10 moves Wilcoxon labels
  into right-side statistics strips outside the data axes.

## QA Checks

- `manifest.json` records the claim, source format and PDF/PNG status for
  every figure.
- `contact_sheet.png` was rendered after bundling for visual inspection.
- Focused audit checked colour consistency, line/text/legend overlap, layout
  balance, stitching/composite style, panel-label clearance and text legibility.
- Dedicated colour audit checked Nature-style palette consistency,
  colour-vision-safe categorical encodings and heatmap colormap choices.
- Final bundle contains 21 figure entries:
  8 main-text figures, 9 numbered extended figures, and the four split
  Extended Data Fig. 4 panels.
- Data-derived PDF page sizes are within the Nature page-wide width and height
  bounds used for this bundle. Manual review-only figures retain their source
  dimensions.
- High-resolution spot checks were run on Fig. 3, Fig. 4, Extended Data
  Fig. 5, Extended Data Fig. 6, Extended Data Fig. 7 and Extended Data Fig. 9
  after the final rebuild, and Extended Data Fig. 10 after the latest rebuild.
- Extended Data Fig. 1, 2, 3 and 8 were re-audited from the bundled
  high-resolution previews and did not require source edits.

## Residual Risk

The manual composites were not altered. Remaining improvements for Fig. 1,
Fig. 2 and Extended Data Fig. 4 are therefore recommendations only; see
`FOCUSED_AUDIT.md`.

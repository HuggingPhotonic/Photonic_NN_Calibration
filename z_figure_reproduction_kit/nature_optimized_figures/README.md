# Nature-Optimized Figure Bundle

This folder contains the optimized result-figure bundle generated from the
figure reproduction kit and the current paper figure assets.

## Design Contract

- Backend: Python/matplotlib, matching the existing data-generation scripts.
- Target: Nature-family review/submission assets, with PDF as primary output
  and PNG previews for QA.
- Figure logic: every figure is mapped to one manuscript claim, then bundled
  with stable Nature-style filenames.
- Style rules applied during audit: sans-serif typography, restrained semantic
  colour, shared legends where repeated conditions appear, no data-occluding
  annotations, visible `n`/interval conventions where the source figure exposes
  them, and vector-first export when available.

## Contents

- `bundle/main/`: optimized main-text figures.
- `bundle/extended/`: optimized extended/supplementary result figures.
- `manifest.json`: claim, source-format and export-status metadata for every
  figure.
- `contact_sheet.png`: visual QA sheet for quick inspection.
- `COLOR_AUDIT.md`: Nature-style colour and palette consistency audit.
- `FOCUSED_AUDIT.md`: focused colour, overlap, stitching/layout,
  panel-label and text-legibility audit, including manual-only recommendations.
- `scripts/build_optimized_bundle.py`: deterministic builder.

## Notes

Fig. 1, Fig. 2 and Extended Data Fig. 4a-d are treated as manual review-only
figures. They are included in the same output bundle, but the builder copies
them as-is and records only redesign recommendations for them.

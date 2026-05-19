# Nature-Style Colour Audit

Scope: final bundled figures under `bundle/main/` and `bundle/extended/`.
Fig. 1, Fig. 2 and Extended Data Fig. 4a-d are hand-designed/manual
review-only assets and were not recoloured.

## Criteria

- Use a colour-vision-deficiency-safe categorical palette when colour encodes
  methods, baselines or architectures.
- Keep semantic roles stable across figures.
- Avoid red-green or rainbow encodings for quantitative interpretation.
- Use sequential perceptually uniform maps for heatmaps.
- Do not rely on colour alone where line style, marker shape, position or panel
  structure can carry the same distinction.

## Paper-Wide Semantic Mapping

- FAB: Okabe-Ito blue `#0072B2`.
- MM: Okabe-Ito orange `#E69F00`.
- WEAK / weakly informative control: Okabe-Ito vermilion `#D55E00`.
- Drifted / uncalibrated: neutral grey.
- Trained-state reference / theory lines: black, usually dashed.
- Thresholds and secondary reference guides: neutral grey.
- Architectures: Clements blue, Reck green, MRR purple, PIN vermilion.

This mapping is Nature-compatible and CVD-safe because it is based on the
Wong/Okabe-Ito palette and is paired with line style, marker shape, hatch,
position or panel separation in the data-derived figures.

## Fixes Applied In This Colour Pass

- Replaced the remaining stale `ROLE_COLORS["NO"]` references with the unified
  `ROLE_COLORS["WEAK"]` semantic role in the Fig. 7 / Extended Data Fig. 8
  generation scripts and the legacy memristive script.
- Re-rendered Fig. 7 and Extended Data Fig. 8 from the corrected scripts.
- Rebuilt the optimized bundle and contact sheet.

## Data-Derived Figure Verdict

- Fig. 3: pass. The convergence heatmap uses `cividis`, replacing the prior
  red-green style with a CVD-safe sequential map.
- Fig. 4 and Extended Data Fig. 6: pass. FAB/MM/WEAK/drifted/reference colours
  match the paper-wide semantic mapping.
- Fig. 5: pass. Blue and neutral grey are used as semantic emphasis rather than
  a decorative palette.
- Fig. 6: pass. Stability/drift references use the same restrained semantic
  colour family and neutral threshold styling.
- Fig. 7: pass after the stale `NO` role fix. The regenerated figure uses
  black/grey/FAB-blue/MM-orange/WEAK-vermilion consistently.
- Fig. 8: pass. The diagnostic uses Okabe-Ito blue/vermilion/orange/green for
  categorical regimes and avoids rainbow maps.
- Extended Data Fig. 1: pass. `viridis` and `magma` are acceptable sequential
  colormaps; density overlays use white/neutral contrast.
- Extended Data Fig. 2 and 3: pass. Prior arms use FAB blue, MM orange and WEAK
  vermilion consistently.
- Extended Data Fig. 5: pass. The labels and colours now align with the paper
  roles: trained-state ref., drifted, FAB, MM and WEAK.
- Extended Data Fig. 7: pass. The two-row layout uses the same FAB/MM/WEAK
  mapping, with reference lines separated by line style.
- Extended Data Fig. 8: pass after the stale `NO` role fix. The K-sweep uses a
  restrained blue sequence for ordered K values and a vermilion warning colour
  for the over-iteration condition, with marker shapes also encoding K.
- Extended Data Fig. 9: pass. The pooled trace uses FAB blue, per-action points
  are neutral marker-shape encodings, and the PASS threshold is neutral dashed.
- Extended Data Fig. 10: pass. FAB is blue, software residual baseline is
  neutral grey, and the neural-network corrector contrast uses vermilion.

## Manual Review-Only Colour Notes

- Fig. 1: keep the hand-designed structure, but a future manual revision should
  align all method colours with FAB blue, MM orange and WEAK vermilion.
- Fig. 2: keep as a curated composite, but any manual recolouring should avoid
  saturated decorative accents that do not encode a figure role.
- Extended Data Fig. 4a-d: keep the current hand layout, but future edits should
  use the same method colours and neutral reference lines as Fig. 4/Extended
  Data Fig. 6.

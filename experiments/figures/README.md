# `figures/` — Figure-rendering staging area

Working scripts and intermediate caches used by the figure-rendering pipeline. Final published figures live under `z_paper_writing/figures/`; this folder is the staging area where their inputs, ablation panels and animation previews are produced.

## Paper anchors

| Manuscript artefact | Driver here | Renders to |
|---|---|---|
| §2.3 Bayesian-vs-MAP ablation summary used in the load-bearing-σ paragraph | `bayes_vs_map_summary.json` (cached) | (read by `_paper_style.py` to overlay annotation) |
| §2.5 motion-generation pose-animation preview frames (used to QA the per-frame outputs before publication) | `_diagnostic_*.png`, `_pose_anim_*_preview.png` | (development-only QA artefacts) |

## Canonical recipe

This folder is consumed by other pilots' `_plot_*.py` scripts; it is not itself a sweep driver. Two utilities live here:

```bash
# Apply the unified paper style and palette to a custom plot
python -c "from experiments.figures import _paper_style; _paper_style.apply()"

# Inspect the cached Bayes-vs-MAP summary used in §2.3
python -c "import json; print(json.dumps(json.load(open('experiments/figures/bayes_vs_map_summary.json')), indent=2))"
```

Note: `_paper_style.py` predates `src/viz/figure_style.py`. New figure scripts should import from `src.viz` instead; `_paper_style.py` is kept here for backward compatibility with already-rendered figures whose layout is locked.

## Layout

```
figures/
├── _paper_style.py                Legacy unified-style helper (use src/viz/ instead)
├── _cache/                        Cached intermediate aggregates
├── bayes_vs_map_summary.json      Pre-aggregated Bayes-vs-MAP comparison numbers
├── _diagnostic_*.png              Per-joint trajectory diagnostics (motion §2.5)
└── _pose_anim_*_preview.png       Pose-animation QA frames (motion §2.5)
```

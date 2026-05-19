# ed_fig_s1_prior_derivation

**Paper label**: `\ref{fig:c4-prior-deriv}` (SUPP)

## Output figure(s)
- `output/fig_c4_prior_derivation.pdf` — used as `figures/fig_c4_prior_derivation.pdf` in the .tex

## Generator
- `render.py` (copy of `scripts/render_fig_c4_prior_derivation.py`)

### How to re-render
```bash
# From the repo root (NOT this kit dir), because data symlinks point at repo paths:
cd $(git rev-parse --show-toplevel)
PYTHONPATH=. python3 scripts/render_fig_c4_prior_derivation.py
```

Or use the copies in this folder (then update the data refs to point at `source_data/`):
```bash
cd z_figure_reproduction_kit/ed_fig_s1_prior_derivation
PYTHONPATH=$(git rev-parse --show-toplevel) python3 render.py
```

## Source data
- 📁 symlink `source_data/fabricated_prior` ← `fabricated_prior`

## Notes

Per-control-parameter FAB-prior derivation: varFDTD LUT for θ_cpl, push-forward to the θ block, external-phase φ wrapping, MRR n_eff lookup, MRR resonance-shift folding, MRR round-trip phase. Source data is the foundry samples + LUTs under fabricated_prior/.

## Build log

- output: copied fig_c4_prior_derivation.pdf
- script: copied scripts/render_fig_c4_prior_derivation.py
- symlinked dir → ed_fig_s1_prior_derivation/source_data/fabricated_prior → fabricated_prior

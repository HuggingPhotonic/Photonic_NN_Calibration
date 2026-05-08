# `clements_pilot/` — Section 2.2 + 2.3 (Clements MZI mesh)

The pilot from which the methodology was rebuilt. All Section 2.2 (identifiability) numbers and the Clements row of the Section 2.3 cross-architecture table are produced here.

## Paper anchors

| Manuscript artefact | Driver | Outputs |
|---|---|---|
| § 2.2 — 51-seed identifiability run (Table 2, Fig. 3, Extended Data Tables on identifiability) | `chain_c4.sh` → `analyze_f3_f4.py` | `outputs/clements_pilot_c4/seed_<id>.json` × 51 |
| § 2.3 — Clements classification + reconstruction cells of Fig. 4 | `analyze.py` | `outputs/clements_pilot_section23/seed_<id>.json` |
| § 2.3 — Bayesian-vs-MAP ablation (paragraph on posterior σ being load-bearing) | `audit.py` | `outputs/clements_bayes_vs_map/seed_<id>.json` |
| Pre-registration audit (the file prereg) | `audit.py --prereg` | `outputs/clements_pilot_c4/prereg_audit.json` |

## Canonical recipe

```bash
# Single-seed local smoke (~3 min on a workstation GPU)
python -m experiments.clements_pilot.analyze \
    --config experiments/clements_pilot/config.yaml \
    --seed 100 --windows 12 --device cuda

# Full 51-seed sweep on the Aston Nandi cluster
sbatch scripts/nandi_clements_51seed.sbatch
# Equivalent local fallback:
bash experiments/clements_pilot/chain_c4.sh
```

## Layout

```
clements_pilot/
├── analyze.py              Cross-architecture (§2.3) Clements driver
├── analyze_f3_f4.py        §2.2 identifiability driver (the 51-seed run)
├── audit.py                Pre-registration audit + Bayesian-vs-MAP ablation
├── chain_c4.sh             Sequential single-machine launcher for the 51-seed run
├── bundle_remote.sh        Tar + scp the outputs back from Nandi
├── config.yaml             Canonical hyperparameters (drift, probe, VI budget)
└── (outputs go to outputs/clements_pilot_*/, gitignored)
```

## Pre-registered hypotheses (§2.2)

See `PREREGISTRATION.md` § "Section 2.2 (identifiability)" for the six paired contrasts (A1, A2, A3, B1, B2, C1) and the convergence-fraction admissibility gate (FAB ≥ 0.9 in 5/6 cells; NO < 0.9 in 3/6 cells). The audit script regenerates the gate decision from the per-seed JSONs deterministically.

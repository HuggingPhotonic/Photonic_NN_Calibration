# `mrr_pilot/` — MRR signed-hybrid bank (paper §2.1, §2.3)

The microring-resonator (MRR) crossbar pilot. Implements the signed-hybrid forward map of Yan et al. on a 24-MRR bank and runs the Section 2.3 calibration matrix on it.

## Paper anchors

| Manuscript artefact | Driver | Outputs |
|---|---|---|
| § 2.1 — MRR row of the deployment-gap figure (Fig. 1) | `tait_mrr_mnist.py` (in `tait_baseline/`); MRR forward map shared from here | `outputs/mrr_smoke_*/run_*.json` |
| § 2.3 — MRR classification cells (Fig. 4) | `run.py` (canonical) with `config_*.yaml` | `outputs/mrr_pilot_signed_hybrid_*/seed_<id>.json` |
| § 2.3 — MRR reconstruction cells (Fig. 4) | `run.py` with `config_recon_*.yaml` | `outputs/mrr_recon_*/seed_<id>.json` |
| Extended Data — W=50 ablation (drift × prior) | `nandi_abl/run_w50.py` | `outputs/mrr_w50_ablation/seed_<id>.json` |
| Extended Data — IEKF + offset + composite recipe development | `config_abl1_*.yaml`, `config_abl2_*.yaml` | `outputs/mrr_abl[12]_*/seed_<id>.json` |

## Canonical recipe

```bash
# Single-seed smoke (~5 min on workstation GPU)
python -m experiments.mrr_pilot.run \
    --config experiments/mrr_pilot/config_winning_recipe.yaml \
    --seed 0 --windows 30 --device cuda

# Full 5-seed × 6-condition W=50 ablation on Nandi
sbatch scripts/nandi_mrr_w50.sbatch
```

## Why so many YAML configs?

The MRR pilot was the lab for the IEKF-with-offset + composite-label recipe that ended up shipping for the §2.5 motion experiment. Each `config_abl*_*.yaml` pins one knob (IEKF iteration count, LM damping, sign-break offset, composite-label cadence) so the recipe development is reproducible. The recipes that *did not* ship are kept here for reviewer responses; the recipe that *did* ship is `config_winning_recipe.yaml`.

## Layout

```
mrr_pilot/
├── run.py                      Canonical driver (consumed by config_*.yaml)
├── config_winning_recipe.yaml  The recipe used for the published numbers
├── config_abl1_*.yaml          Recipe-development ablation configs (4 knobs)
├── config_abl2_*.yaml          Sign-break offset sweep
├── config_recon_*.yaml         Reconstruction-task variants
├── nandi_abl/                  Cluster-side launchers + analysers
└── plot_recon_smoke.py         Local PNG renderer for smoke runs
```

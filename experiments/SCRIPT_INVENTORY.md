# Experiment-script inventory and triage methodology

This document inventories the 193 Python scripts under `experiments/` and defines the criteria for moving a script into `experiments/<pilot>/legacy/`. The criteria are conservative — a working pipeline broken by an incorrect move costs more time than keeping a stale file.

## Per-pilot counts (as of last triage)

| Pilot | Total .py | Underscored (`_*.py`) | Public | Has README |
|---|---:|---:|---:|---|
| `baselines/` | 3 | 0 | 3 | ✓ |
| `clements_pilot/` | 9 | 1 | 8 | ✓ |
| `figures/` | 44 | 1 | 43 | ✓ |
| `mrr_pilot/` | 28 | 1 | 19 (+ 8 unused) | ✓ |
| `pcnn_pilot/` | 23 | 11 | 12 | ✓ |
| `pin_motion_pilot/` | 24 | 1 | 23 | ✓ (existing) |
| `pin_pilot/` | 14 | 1 | 13 | ✓ |
| `tait_baseline/` | 6 | 1 | 5 | ✓ |
| `task_recovery_pilot/` | 41 | 2 | 39 | ✓ |
| **Total** | **193** | **19** | **174** | 9/9 |

## Triage criteria

A script qualifies for `legacy/` if **any** of the following holds:

1. **Explicit version stamp** — e.g. `_v1.py` when a `_v2.py` exists in the same folder. (None found in the current snapshot — the `_v2` files are surviving descendants whose v1 was deleted.)
2. **Header-declared deprecation** — first 50 lines contain `DEPRECATED`, `ABANDONED`, `do not use`, `superseded by`, or a project-internal "stale-marker" comment.
3. **Last-modified > 6 months and not referenced** — file has not been touched in `git log` for >6 months *and* is not imported by any current driver, sbatch script, or README.
4. **Output schema mismatch** — the script writes a JSON output schema that no current loader (`src/stats/output_schema.py` or any `analyse_*.py`) understands.
5. **Documented as such in the pilot README** — e.g. `pin_motion_pilot/README.md` lists `stage1b_v2_full_metrics.py` as superseded by the W=50 winner recipe.

## Methodology for the user to extend the triage

```bash
# 1. List candidates by criterion 2 (header deprecation):
grep -lE "^# *(DEPRECATED|ABANDONED|LEGACY|do not use|superseded)" \
    experiments/*/*.py

# 2. List candidates by criterion 3 (>6mo and unreferenced):
for f in experiments/*/*.py; do
    last_mod_days=$(( ($(date +%s) - $(stat -f %m "$f")) / 86400 ))
    if [ $last_mod_days -gt 180 ]; then
        basename=$(basename "$f" .py)
        if ! grep -rq "import $basename\|from .* import .*$basename" experiments/ scripts/ tests/ src/ 2>/dev/null; then
            if ! grep -rq "$(basename $f)" experiments/*/README.md 2>/dev/null; then
                echo "$f  (mod_days=$last_mod_days, unreferenced)"
            fi
        fi
    fi
done

# 3. For each candidate that passes criteria 2 OR 3, manually:
#    a. Confirm the script's outputs are not consumed by any pilot's analyse_*.py
#    b. Confirm no sbatch script references it
#    c. Move with: git mv experiments/<pilot>/<script>.py experiments/<pilot>/legacy/
#    d. Append a one-line note to experiments/<pilot>/README.md "Legacy moves" section
```

## Why the current pass moved zero scripts

A header / version-suffix scan of all 193 scripts surfaced six candidates with `_v2` in the name. Inspection of their headers showed all six are current implementations (their v1 predecessors have been deleted and the `_v2` suffix is retained as historical naming). Nine other scripts contain the substrings `DEPRECATED`, `ABANDONED` or `legacy` in their docstrings, but in every case the substring is part of a comment about an upstream API or a parameter that is itself deprecated, not about the script.

The conservative conclusion is that the apparent script-count bloat is real (193 is a lot) but is structural — most scripts are genuinely needed for either a published pilot or a reviewer-response ablation. A safe triage requires per-file inspection of intent, which costs roughly 5--10 minutes per script. We recommend the user apply the criteria above incrementally as they revisit each pilot rather than batch-move now.

## Observed bloat hot-spots (priority order for future triage)

1. **`task_recovery_pilot/` (41 scripts)** — many one-off `analyse_<table>.py` files. Most are still load-bearing for individual Extended Data tables but several may be merge-able.
2. **`figures/` (44 scripts)** — large because every figure has a dedicated renderer plus QA-frame dumpers. Folding pure development-QA scripts into `legacy/` would shrink this materially.
3. **`mrr_pilot/` (28 scripts + 97 YAMLs)** — the recipe-development ablations (`config_abl1_*`, `config_abl2_*`) are kept for reviewer response. The four-knob ablation drivers themselves probably collapse into one parameterised driver.

## Skeleton `legacy/` folders

`experiments/<pilot>/legacy/` exists in every pilot as an empty directory (with this file as the placeholder). When moving a file into one, also append a one-line entry to the pilot's `README.md` under a "Legacy moves" section so the migration is auditable.

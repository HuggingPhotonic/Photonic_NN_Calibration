#!/bin/bash
# Sprint 2 — Model-mismatch matrix on the canonical 16-mode Clements
# Fashion-MNIST CLASSIFICATION cell (the §2.4 headline).
#
# Uses task_recovery_pilot/run.py with the new --drift-distribution,
# --quantize-bits, --readout-corr-length, --deployment-lut-bias flags.
# Each mismatch axis is paired against the FAB / weak / no-prior matrix
# that the canonical run already produces; the FAB-MM gap retention is
# the headline metric.

#SBATCH --job-name=clem-mismatch-task
#SBATCH --partition=nodes
#SBATCH --array=0-5%6
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

# 6-cell matrix: array index → mismatch axis configuration.
declare -a CELL_NAMES=(
  "baseline"
  "lut_bias_2sigma"
  "drift_studentT3"
  "quantize_8bit"
  "readout_AR1_tau2"
  "combined_worstcase"
)
declare -a CELL_FLAGS=(
  ""
  "--deployment-lut-bias 2.0"
  "--drift-distribution student_t3"
  "--quantize-bits 8"
  "--readout-corr-length 2.0"
  "--deployment-lut-bias 2.0 --drift-distribution student_t3 --quantize-bits 8 --readout-corr-length 2.0"
)

NAME="${CELL_NAMES[$SLURM_ARRAY_TASK_ID]}"
FLAGS="${CELL_FLAGS[$SLURM_ARRAY_TASK_ID]}"

echo "============================================================"
echo "[$(date)] Sprint 2 cell: $NAME"
echo "  flags: $FLAGS"
echo "============================================================"

# Three priors per cell so the FAB-MM and FAB-NO gaps can be paired.
declare -a PRIOR_CONFIGS=(
  "experiments/task_recovery_pilot/config_s23sidecar_fashion_fab.yaml"
  "experiments/task_recovery_pilot/config_s23sidecar_fashion_noprior.yaml"
)

OUT_ROOT="outputs/clem_mismatch_task_${SLURM_ARRAY_JOB_ID}/$NAME"
mkdir -p "$OUT_ROOT"

for cfg in "${PRIOR_CONFIGS[@]}"; do
  prior_name=$(basename "$cfg" .yaml | sed 's|config_s23sidecar_fashion_||')
  out_dir="$OUT_ROOT/$prior_name"
  echo "  -- running prior=$prior_name → $out_dir"
  $PY -u experiments/task_recovery_pilot/run.py \
    --config "$cfg" \
    --seed-start 0 --seed-end 4 \
    --adaptive-probes \
    $FLAGS \
    > "$out_dir.log" 2>&1
done

echo
echo "[$(date)] cell $NAME complete. Outputs in: $OUT_ROOT"
ls -la "$OUT_ROOT"

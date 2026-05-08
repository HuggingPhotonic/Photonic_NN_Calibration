#!/bin/bash
# Sprint 2 — Track 2 (Fashion-MNIST 16-mode classification — paper headline cell).
#
# Requires Fashion classifier pretrained at:
#   outputs/task_recovery_fashion_hybrid_dr/classifier.pt
# (run pretrain_fashion.sbatch first).
#
# 6 array tasks × 2 priors (FAB, no_prior) × 5 seeds × 50 windows.
# Tests FAB vs no_prior advantage retention under each model-mismatch axis
# on the §2.4 headline cell.

#SBATCH --job-name=clem-fashion-mismatch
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

# 6-cell mismatch matrix (same axes as MNIST sweep).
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

OUT_ROOT="outputs/clem_fashion_mismatch_${SLURM_ARRAY_JOB_ID}/$NAME"
mkdir -p "$OUT_ROOT"

echo "============================================================"
echo "[$(date)] Sprint 2 Fashion cell: $NAME"
echo "  flags: $FLAGS"
echo "  array job: $SLURM_ARRAY_JOB_ID  task: $SLURM_ARRAY_TASK_ID"
echo "  out_root: $OUT_ROOT"
echo "============================================================"

CANONICAL_FAB=experiments/task_recovery_pilot/config_s23sidecar_fashion_fab.yaml
NANDI_DATA=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/fashion_mnist
PRETRAIN_CKPT=/users/fengf1/projects/clean_methodology/outputs/task_recovery_fashion_hybrid_dr/classifier.pt

# Verify pretrain checkpoint exists; refuse to run if missing.
if [[ ! -f "$PRETRAIN_CKPT" ]]; then
  echo "ERROR: pretrain checkpoint missing: $PRETRAIN_CKPT"
  echo "Run pretrain_fashion.sbatch first."
  exit 1
fi

# Per-axis FAB and no_prior YAML configs.
TMP_FAB="/users/fengf1/projects/clean_methodology/configs_sprint2_fashion_fab_${SLURM_ARRAY_TASK_ID}.yaml"
TMP_NOPRIOR="/users/fengf1/projects/clean_methodology/configs_sprint2_fashion_noprior_${SLURM_ARRAY_TASK_ID}.yaml"

cp "$CANONICAL_FAB" "$TMP_FAB"
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: $NANDI_DATA|" "$TMP_FAB"
sed -i "s|output_dir:.*|output_dir: $OUT_ROOT/fab|" "$TMP_FAB"
sed -i "s|pretrain_output:.*|pretrain_output: $PRETRAIN_CKPT|" "$TMP_FAB"

cp "$TMP_FAB" "$TMP_NOPRIOR"
sed -i "s|mode: fabrication_scale|mode: no_prior|" "$TMP_NOPRIOR"
sed -i "s|output_dir:.*|output_dir: $OUT_ROOT/noprior|" "$TMP_NOPRIOR"

export PYTHONPATH=/users/fengf1/projects/clean_methodology:${PYTHONPATH:-}
for prior_cfg in "$TMP_FAB" "$TMP_NOPRIOR"; do
  prior_name=$(basename "$prior_cfg" .yaml | sed 's|configs_sprint2_fashion_||;s|_[0-9]*||')
  echo
  echo "  -- running prior=$prior_name --"
  $PY -u experiments/task_recovery_pilot/run.py \
    --config "$prior_cfg" \
    --seed-start 0 --seed-end 4 \
    $FLAGS \
    > "$OUT_ROOT/$prior_name.log" 2>&1
  echo "  -- prior=$prior_name done at $(date)"
done

echo
echo "============================================================"
echo "[$(date)] cell $NAME COMPLETE."
echo "============================================================"
ls -la "$OUT_ROOT"/*.json 2>/dev/null | head

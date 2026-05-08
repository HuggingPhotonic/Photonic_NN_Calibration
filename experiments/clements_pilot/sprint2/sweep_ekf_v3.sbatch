#!/bin/bash
# Sprint 2 v3 — EKF baseline on canonical 16-mode Fashion-MNIST cell.
# 2 priors (FAB, no_prior) × 5 paired drift seeds = 10 tasks.
# Tests reviewer concern #6: does FAB add value on top of state-space
# inference? Comparison: FAB+EKF vs NoPrior+EKF, both vs canonical FAB+VI.

#SBATCH --job-name=clem-ekf-baseline
#SBATCH --partition=nodes
#SBATCH --array=0-9%10
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
SEED=$(( ARR % 5 ))
PRIOR_IDX=$(( ARR / 5 ))
declare -a PRIOR_NAMES=("fab" "noprior")
PRIOR_NAME="${PRIOR_NAMES[$PRIOR_IDX]}"

OUT_ROOT="outputs/clem_fashion_ekf_${SLURM_ARRAY_JOB_ID}/$PRIOR_NAME"
mkdir -p "$OUT_ROOT"

echo "============================================================"
echo "[$(date)] EKF baseline  prior=$PRIOR_NAME  seed=$SEED  node=$(hostname)"
echo "============================================================"

CANONICAL=experiments/task_recovery_pilot/config_s23sidecar_fashion_fab.yaml
NANDI_DATA=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/fashion_mnist
PRETRAIN_CKPT=/users/fengf1/projects/clean_methodology/outputs/task_recovery_fashion_hybrid_dr/classifier.pt

TMP_CFG="/users/fengf1/projects/clean_methodology/configs_ekf_${SLURM_ARRAY_JOB_ID}_${ARR}.yaml"
cp "$CANONICAL" "$TMP_CFG"
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: $NANDI_DATA|" "$TMP_CFG"
sed -i "s|output_dir:.*|output_dir: $OUT_ROOT|" "$TMP_CFG"
sed -i "s|pretrain_output:.*|pretrain_output: $PRETRAIN_CKPT|" "$TMP_CFG"
if [[ "$PRIOR_NAME" == "noprior" ]]; then
  sed -i "s|mode: fabrication_scale|mode: no_prior|" "$TMP_CFG"
fi

SEED_OUT="$OUT_ROOT/seed_$(printf "%03d" $SEED).json"
if [[ -f "$SEED_OUT" ]]; then
  N_WIN=$($PY -c "import json; print(len(json.load(open('$SEED_OUT'))))" 2>/dev/null || echo 0)
  if [[ "$N_WIN" == "50" ]]; then
    echo "  [skip] $SEED_OUT already complete."
    exit 0
  fi
fi

export PYTHONPATH=/users/fengf1/projects/clean_methodology:${PYTHONPATH:-}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

$PY -u experiments/task_recovery_pilot/run.py \
  --config "$TMP_CFG" \
  --seed-start $SEED --seed-end $SEED \
  --adaptive-probes \
  --ekf-baseline

echo
echo "[$(date)] prior=$PRIOR_NAME  seed=$SEED COMPLETE."

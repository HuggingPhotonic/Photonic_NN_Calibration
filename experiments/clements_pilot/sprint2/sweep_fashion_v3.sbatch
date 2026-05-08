#!/bin/bash
# Sprint 2 v2 — Fashion mismatch sweep (paper §2.4 headline cell).
# Same 60-task array architecture as MNIST v2.

#SBATCH --job-name=clem-fashion-mm-v3
#SBATCH --partition=nodes
#SBATCH --array=0-59%30
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

N_PRIORS=2
N_SEEDS=5
ARR=$SLURM_ARRAY_TASK_ID
SEED=$(( ARR % N_SEEDS ))
PRIOR_IDX=$(( (ARR / N_SEEDS) % N_PRIORS ))
CELL_IDX=$(( ARR / (N_SEEDS * N_PRIORS) ))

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
declare -a PRIOR_NAMES=("fab" "noprior")

CELL_NAME="${CELL_NAMES[$CELL_IDX]}"
FLAGS="${CELL_FLAGS[$CELL_IDX]}"
PRIOR_NAME="${PRIOR_NAMES[$PRIOR_IDX]}"

OUT_ROOT="outputs/clem_fashion_mm_v3_${SLURM_ARRAY_JOB_ID}/$CELL_NAME/$PRIOR_NAME"
mkdir -p "$OUT_ROOT"

echo "============================================================"
echo "[$(date)] Sprint 2 v2  cell=$CELL_NAME  prior=$PRIOR_NAME  seed=$SEED  node=$(hostname)"
echo "============================================================"

CANONICAL=experiments/task_recovery_pilot/config_s23sidecar_fashion_fab.yaml
NANDI_DATA=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/fashion_mnist
PRETRAIN_CKPT=/users/fengf1/projects/clean_methodology/outputs/task_recovery_fashion_hybrid_dr/classifier.pt

if [[ ! -f "$PRETRAIN_CKPT" ]]; then
  echo "ERROR: Fashion classifier missing at $PRETRAIN_CKPT"
  exit 1
fi

TMP_CFG="/users/fengf1/projects/clean_methodology/configs_v2_fashion_${SLURM_ARRAY_JOB_ID}_${ARR}.yaml"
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
  $FLAGS

echo
echo "[$(date)] cell=$CELL_NAME  prior=$PRIOR_NAME  seed=$SEED COMPLETE."

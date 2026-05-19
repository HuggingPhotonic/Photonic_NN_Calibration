#!/bin/bash
# MRR class Fashion (F1_phy_w50_s030) — align n=5 → n=12, 7 new seeds (5-11).
# Bundle dir: ~/scratch/mrr_fashion_w50_s030/

#SBATCH --job-name=mrr_F1_ext
#SBATCH --partition=nodes
#SBATCH --array=0-6%7
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

SEED=$(( SLURM_ARRAY_TASK_ID + 5 ))
CFG=experiments/mrr_pilot/nandi_abl_fashion/F1_phy_w50_s030.yaml
OUT_DIR=outputs/mrr_nandi_abl_fashion/F1_phy_w50_s030
OUT_FILE="${OUT_DIR}/seed_$(printf '%03d' "$SEED").json"

echo "[task $SLURM_ARRAY_TASK_ID] seed=$SEED out=$OUT_FILE node=$(hostname) date=$(date -Iseconds)"

if [[ -f "$OUT_FILE" ]]; then
  echo "[task $SLURM_ARRAY_TASK_ID] already done — skipping"
  exit 0
fi

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
mkdir -p "$OUT_DIR"

"$PY" -u -m experiments.mrr_pilot.run \
  --config "$CFG" \
  --seed-start "$SEED" --seed-end "$((SEED + 1))"

echo "[task $SLURM_ARRAY_TASK_ID] done date=$(date -Iseconds)"

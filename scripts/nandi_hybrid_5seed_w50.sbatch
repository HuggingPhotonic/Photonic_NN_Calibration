#!/bin/bash
#SBATCH --job-name=mrr_hyb5w50
#SBATCH --partition=nodes
#SBATCH --array=0-4%5
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"
SEED="$SLURM_ARRAY_TASK_ID"
SEED_PAD=$(printf '%03d' "$SEED")
OUT_FILE="outputs/mrr_pilot_signed_hybrid_hybrid_5seed_w50/seed_${SEED_PAD}.json"

echo "[task $SEED] node=$(hostname) date=$(date -Iseconds)"
echo "[task $SEED] python=$($PY --version)"

if [[ -f "$OUT_FILE" ]]; then
  echo "[task $SEED] already done ($OUT_FILE) — skipping"
  exit 0
fi

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

"$PY" -u experiments/mrr_pilot/run.py \
    --config experiments/mrr_pilot/config_mrr_signed_hybrid_n16_hybrid_5seed_w50.yaml \
    --seed-start "$SEED" --seed-end "$((SEED+1))"

echo "[task $SEED] done date=$(date -Iseconds)"

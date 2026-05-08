#!/bin/bash
# Reck probe sweep — re-run of 11 TIMEOUT tasks from job 31123.
# Layout matches the original (P_IDX × 36 + PRIOR_IDX × 12 + SEED).
# Re-running with --time=16h on gpu partition (CPU cores only) since the
# slow-converging seeds at small P need more wall-clock than 8h.
#
# Re-run array IDs (11 tasks):
#   3, 4              — fab / P=50 / seeds 3, 4
#   32, 33, 34, 35    — noprior / P=50 / seeds 8, 9, 10, 11
#   67, 68, 69, 70, 71 — noprior / P=100 / seeds 7, 8, 9, 10, 11

#SBATCH --job-name=reck_probe_rerun
#SBATCH --partition=gpu
#SBATCH --array=3,4,32,33,34,35,67,68,69,70,71%11
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
P_IDX=$((ARR / 36))
WITHIN_P=$((ARR % 36))
PRIOR_IDX=$((WITHIN_P / 12))
SEED=$((ARR % 12))

case $P_IDX in
  0) PROBE_POOL=50   ;;
  1) PROBE_POOL=100  ;;
  2) PROBE_POOL=250  ;;
  3) PROBE_POOL=500  ;;
  4) PROBE_POOL=1000 ;;
  *) echo "bad P_IDX=$P_IDX"; exit 2 ;;
esac

case $PRIOR_IDX in
  0) PRIOR=fab;     CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_fashion_fab.yaml ;;
  1) PRIOR=weak;    CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_fashion_weak.yaml ;;
  2) PRIOR=noprior; CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_fashion_noprior.yaml ;;
  *) echo "bad PRIOR_IDX=$PRIOR_IDX"; exit 2 ;;
esac

EXTRA="--adaptive-probes --probe-pool-size $PROBE_POOL --probe-selector greedy --vi-family meanfield"
OUT_DIR="outputs/task_recovery_reck_s23sidecar_fashion/$PRIOR/gaingrid_1p0/adapt_probes_P${PROBE_POOL}_sel-greedy/w50"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] P=$PROBE_POOL prior=$PRIOR seed=$SEED (RERUN)"
echo "[task $ARR] expected output: $OUT_FILE"
echo "[task $ARR] node=$(hostname) date=$(date -Iseconds)"

# Resume guard — if the prior run's partial output reached 50 records, skip
if [[ -f "$OUT_FILE" ]] && "$PY" -c "
import json, sys
d = json.load(open('$OUT_FILE'))
sys.exit(0 if isinstance(d, list) and len(d) >= 50 else 1)
" >/dev/null 2>&1; then
  echo "[task $ARR] already complete — skipping"
  exit 0
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.

NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/fashion_mnist
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: $NANDI_DS|" "$CONFIG"

"$PY" -u experiments/task_recovery_pilot/run.py \
    --config "$CONFIG" \
    --n-windows 50 \
    --gain-grid 1.0 \
    --controller gain_search \
    --output-suffix w50 \
    --seed-start "$SEED" --seed-end "$SEED" \
    $EXTRA

echo "[task $ARR] done date=$(date -Iseconds)"

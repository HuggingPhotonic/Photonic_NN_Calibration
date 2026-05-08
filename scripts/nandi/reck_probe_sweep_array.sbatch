#!/bin/bash
# Clements 16-mode classification (Fashion-MNIST) — controlled regime sweep:
# vary probe-pool-size P ∈ {50, 100, 250, 500, 1000}, 3 priors (fab/weak/no_prior),
# 12 seeds. Goal: isolate the FAB-vs-Weak gap as a function of likelihood
# information (Λ_lik), with architecture/drift/noise held fixed.
#
# Layout (180 tasks, 5 P × 3 priors × 12 seeds):
#   ARR // 36 = P-index   (0=P50, 1=P100, 2=P250, 3=P500, 4=P1000)
#   (ARR % 36) // 12 = prior-index   (0=fab, 1=weak, 2=noprior)
#   ARR % 12 = seed (0..11)

#SBATCH --job-name=reck_probe_sweep
#SBATCH --partition=nodes
#SBATCH --array=0-179%50
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=08:00:00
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

echo "[task $ARR] P=$PROBE_POOL prior=$PRIOR seed=$SEED"
echo "[task $ARR] expected output: $OUT_FILE"
echo "[task $ARR] node=$(hostname) date=$(date -Iseconds)"

# Resume guard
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

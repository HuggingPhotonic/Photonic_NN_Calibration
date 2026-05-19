#!/bin/bash
# Phase 5 — MNIST recon race-recovery (sequential, --array%1).
# Submit from: ~/scratch/tr_mnist_recon/
# 3 tasks (one at a time):
#   ARR 0 : clem-WEAK seed=2
#   ARR 1 : reck-FAB seed=2
#   ARR 2 : reck-WEAK seed=4

#SBATCH --job-name=phase5_recon_mnist_seq
#SBATCH --partition=nodes
#SBATCH --array=0-2%1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR="$SLURM_ARRAY_TASK_ID"

case $ARR in
  0) ARCH=clem; PRIOR=weak;  SEED=2
     CONFIG=experiments/task_recovery_pilot/config_s23sidecar_mnist_recon_weak.yaml
     EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
     OUT_DIR="outputs/task_recovery_s23sidecar_mnist_recon/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
     ;;
  1) ARCH=reck; PRIOR=fab;   SEED=2
     CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_mnist_recon_fab.yaml
     EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family meanfield"
     OUT_DIR="outputs/task_recovery_reck_s23sidecar_mnist_recon/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
     ;;
  2) ARCH=reck; PRIOR=weak;  SEED=4
     CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_mnist_recon_weak.yaml
     EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family meanfield"
     OUT_DIR="outputs/task_recovery_reck_s23sidecar_mnist_recon/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
     ;;
  *) echo "bad ARR=$ARR"; exit 2 ;;
esac

OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] arch=$ARCH prior=$PRIOR seed=$SEED config=$CONFIG"
echo "[task $ARR] expected output: $OUT_FILE"
echo "[task $ARR] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"

# Move bad output (49 records) so runner starts fresh.
if [[ -f "$OUT_FILE" ]]; then
  echo "[task $ARR] removing 49-record output to force fresh start"
  mv "$OUT_FILE" "$OUT_FILE.race49_$(date +%Y%m%d_%H%M%S).bak"
fi

mkdir -p "$OUT_DIR"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.

NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/mnist
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: $NANDI_DS|" "$CONFIG"

"$PY" -u experiments/task_recovery_pilot/run_recon.py \
    --config "$CONFIG" \
    --n-windows 50 \
    --gain-grid 1.0 \
    --controller gain_search \
    --output-suffix w50 \
    --seed-start "$SEED" --seed-end "$SEED" \
    $EXTRA

echo "[task $ARR] done date=$(date -Iseconds)"

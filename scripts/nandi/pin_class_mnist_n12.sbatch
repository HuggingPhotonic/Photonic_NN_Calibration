#!/bin/bash
# PIN class MNIST §2.3 PriorMode ablation — align n=5 → n=12.
# Submit from: ~/scratch/pin_prior_abl_20260424_1504/
# 3 modes × 12 seeds = 36 tasks; resume guard skips 0-4 → 21 new compute tasks.

#SBATCH --job-name=pin_class_mnist_n12
#SBATCH --partition=nodes
#SBATCH --array=0-35%24
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

export PIN_PAPER_ROOT="$PWD/_remote_data"
export PIN_MNIST_ROOT="$PWD/_remote_data/data_mnist/MNIST/raw"
export PIN_CKPT_PATH="$PWD/_remote_data/ckpt_4/2_nl_layer.pt"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

TASK="$SLURM_ARRAY_TASK_ID"
MODE_IDX=$((TASK / 12))
SEED=$((TASK % 12))

case $MODE_IDX in
  0) PRIOR_MODE=fab;      NAME=fab      ;;
  1) PRIOR_MODE=weak;     NAME=weak     ;;
  2) PRIOR_MODE=no_prior; NAME=no_prior ;;
  *) echo "bad MODE_IDX=$MODE_IDX (TASK=$TASK)"; exit 2 ;;
esac

OUT_DIR="outputs/$NAME/seed_$(printf '%03d' "$SEED")"
OUT_FILE="$OUT_DIR/smoke_10w_cal.json"

if [[ -f "$OUT_FILE" ]]; then
  echo "[task $TASK $NAME seed=$SEED] already done ($OUT_FILE) — skipping"
  exit 0
fi

mkdir -p "$OUT_DIR"
echo "[task $TASK $NAME seed=$SEED] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"
echo "[task $TASK $NAME seed=$SEED] dataset=mnist prior_mode=$PRIOR_MODE regime=transient composite=on windows=50"

"$PY" -u -m experiments.pin_pilot.smoke_10w_cal \
    --output-dir "$OUT_DIR" \
    --regime transient \
    --n-windows 50 \
    --n-seeds 1 \
    --drift-seed-base $((4242 + SEED)) \
    --val-seed-base   $((1717 + SEED)) \
    --vi-seed-base    $((7777 + SEED)) \
    --probe-seed-base $((3131 + SEED)) \
    --probe-obs-seed-base $((5151 + SEED)) \
    --prior-mode "$PRIOR_MODE" \
    --enable-composite \
    --probe-n 64 \
    --probe-sigma 1e-2 \
    --val-n 1024 \
    --vi-max-steps 2000 \
    --vi-nmc 4 \
    --init-log-std -3.5

echo "[task $TASK $NAME seed=$SEED] done date=$(date -Iseconds)"

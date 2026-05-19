#!/bin/bash
# PIN recon Fashion-MNIST 24x24 §2.3 PriorMode ablation — align n=5 → n=12.
# Submit from: ~/scratch/pin_recon_bugfix_20260425_2015/
# 3 modes × 12 seeds = 36 tasks; resume guard skips 0-4 → 21 new compute tasks.
# Outputs land in outputs/fashion_mnist_recon24/<NAME>/seed_<NNN>/smoke_10w_recon.json
# (same layout as the original 5-seed run).

#SBATCH --job-name=pin_recon_fashion24_n12
#SBATCH --partition=nodes
#SBATCH --array=0-35%24
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

DATASET=fashion_mnist
IMAGE_SIZE=24
LABEL_SIGMA=0.2

DATA_ROOT="$PWD/_remote_data/data_fashion/FashionMNIST/raw"
CKPT="$PWD/_remote_data/ckpt_24_fashion_recon/fashion_mnist4_recon_best.pt"

export PIN_FASHION_ROOT="$DATA_ROOT"
export PIN_MNIST_ROOT="$PWD/_remote_data/data_mnist/MNIST/raw"
export PIN_RECON_CKPT_PATH="$CKPT"
export PIN_PAPER_ROOT="$PWD/_remote_data"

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

OUT_DIR="outputs/${DATASET}_recon24/${NAME}/seed_$(printf '%03d' "$SEED")"
OUT_FILE="$OUT_DIR/smoke_10w_recon.json"

if [[ -f "$OUT_FILE" ]]; then
  echo "[task $TASK $DATASET is=24 $NAME seed=$SEED] already done — skipping"
  exit 0
fi

mkdir -p "$OUT_DIR"
echo "[task $TASK] $DATASET image_size=24 prior=$PRIOR_MODE seed=$SEED label_sigma=$LABEL_SIGMA"
echo "[task $TASK] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"

"$PY" -u -m experiments.pin_pilot.smoke_10w_recon \
    --output-dir "$OUT_DIR" \
    --dataset "$DATASET" \
    --ckpt-path "$CKPT" \
    --data-root "$DATA_ROOT" \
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
    --label-sigma "$LABEL_SIGMA" \
    --val-n 1024 \
    --vi-max-steps 2000 \
    --vi-nmc 4 \
    --init-log-std -3.5

echo "[task $TASK] done date=$(date -Iseconds)"

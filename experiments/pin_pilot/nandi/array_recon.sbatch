#!/bin/bash
# Generalized SLURM array for PIN §2.3 PriorMode RECONSTRUCTION ablation.
# Same 3 modes × 5 seeds = 15 tasks layout as array_fashion_recon.sbatch,
# but parameterised so we can launch MNIST and Fashion-MNIST at multiple
# resolutions from the same template.
#
# Usage:
#   # 4×4 Fashion-MNIST  (already covered by array_fashion_recon.sbatch — kept for reference)
#   sbatch --export=ALL,DATASET=fashion_mnist,IMAGE_SIZE=4 \
#       experiments/pin_pilot/nandi/array_recon.sbatch
#
#   # 24×24 Fashion-MNIST
#   sbatch --export=ALL,DATASET=fashion_mnist,IMAGE_SIZE=24 \
#       experiments/pin_pilot/nandi/array_recon.sbatch
#
#   # 4×4 MNIST
#   sbatch --export=ALL,DATASET=mnist,IMAGE_SIZE=4 \
#       experiments/pin_pilot/nandi/array_recon.sbatch
#
#   # 24×24 MNIST
#   sbatch --export=ALL,DATASET=mnist,IMAGE_SIZE=24 \
#       experiments/pin_pilot/nandi/array_recon.sbatch
#
# Per-task: 50 windows × VI_max=2000 × val_n=1024 × composite-likelihood,
# transient regime. Wall ≈ 1-1.5 h on 2 CPU cores; 6 h budget for safety.
# Output dir layout:
#   outputs/<DATASET>_recon<IS_TAG>/<NAME>/seed_<NNN>/smoke_10w_recon.json
# where IS_TAG = "" for image_size=4 (default) or "24" for 24x24.

#SBATCH --job-name=pin_recon_abl
#SBATCH --partition=nodes
#SBATCH --array=0-14%8
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

# -----------------------------------------------------------------------------
# Required env (passed via sbatch --export=ALL,DATASET=...,IMAGE_SIZE=...)
# -----------------------------------------------------------------------------
DATASET="${DATASET:-fashion_mnist}"
IMAGE_SIZE="${IMAGE_SIZE:-4}"
LABEL_SIGMA="${LABEL_SIGMA:-}"

if [[ "$DATASET" != "mnist" && "$DATASET" != "fashion_mnist" ]]; then
  echo "DATASET must be mnist or fashion_mnist, got '$DATASET'" >&2
  exit 2
fi
if [[ "$IMAGE_SIZE" != "4" && "$IMAGE_SIZE" != "24" ]]; then
  echo "IMAGE_SIZE must be 4 or 24, got '$IMAGE_SIZE'" >&2
  exit 2
fi

# Auto-pick label sigma if not explicit:
#   image_size=4  → 0.10 (~1.5× oracle RMSE 0.064)
#   image_size=24 → 0.20 (~1.1× oracle RMSE 0.186)
if [[ -z "$LABEL_SIGMA" ]]; then
  if [[ "$IMAGE_SIZE" == "4" ]]; then LABEL_SIGMA="0.1"; else LABEL_SIGMA="0.2"; fi
fi

IS_TAG="$IMAGE_SIZE"
[[ "$IMAGE_SIZE" == "4" ]] && IS_TAG=""

# -----------------------------------------------------------------------------
# Environment + per-dataset paths
# -----------------------------------------------------------------------------
ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

# Locate the bundled raw IDX dir + ckpt for this (dataset, image_size).
case "$DATASET" in
  fashion_mnist)
    DATA_ROOT="$PWD/_remote_data/data_fashion/FashionMNIST/raw"
    if [[ "$IMAGE_SIZE" == "4" ]]; then
      CKPT="$PWD/_remote_data/ckpt_4_fashion_recon/fashion_mnist4_recon_best.pt"
    else
      CKPT="$PWD/_remote_data/ckpt_24_fashion_recon/fashion_mnist4_recon_best.pt"
    fi
    ;;
  mnist)
    DATA_ROOT="$PWD/_remote_data/data_mnist/MNIST/raw"
    if [[ "$IMAGE_SIZE" == "4" ]]; then
      CKPT="$PWD/_remote_data/ckpt_4_mnist_recon/fashion_mnist4_recon_best.pt"
    else
      CKPT="$PWD/_remote_data/ckpt_24_mnist_recon/fashion_mnist4_recon_best.pt"
    fi
    ;;
esac

# Smoke runner consumes these via env vars.
export PIN_FASHION_ROOT="$PWD/_remote_data/data_fashion/FashionMNIST/raw"
export PIN_MNIST_ROOT="$PWD/_remote_data/data_mnist/MNIST/raw"
export PIN_RECON_CKPT_PATH="$CKPT"
export PIN_PAPER_ROOT="$PWD/_remote_data"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

# -----------------------------------------------------------------------------
# Task → (prior mode, seed) mapping
# -----------------------------------------------------------------------------
TASK="$SLURM_ARRAY_TASK_ID"
MODE_IDX=$((TASK / 5))
SEED=$((TASK % 5))
case $MODE_IDX in
  0) PRIOR_MODE=fab;      NAME=fab      ;;
  1) PRIOR_MODE=weak;     NAME=weak     ;;
  2) PRIOR_MODE=no_prior; NAME=no_prior ;;
  *) echo "bad MODE_IDX=$MODE_IDX (TASK=$TASK)"; exit 2 ;;
esac

OUT_DIR="outputs/${DATASET}_recon${IS_TAG}/${NAME}/seed_$(printf '%03d' "$SEED")"
OUT_FILE="$OUT_DIR/smoke_10w_recon.json"

if [[ -f "$OUT_FILE" ]]; then
  echo "[task $TASK $DATASET is=$IMAGE_SIZE $NAME seed=$SEED] already done — skipping"
  exit 0
fi
mkdir -p "$OUT_DIR"

echo "[task $TASK] $DATASET image_size=$IMAGE_SIZE prior=$PRIOR_MODE seed=$SEED label_sigma=$LABEL_SIGMA"
echo "[task $TASK] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"
echo "[task $TASK] ckpt=$CKPT"
echo "[task $TASK] data_root=$DATA_ROOT"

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

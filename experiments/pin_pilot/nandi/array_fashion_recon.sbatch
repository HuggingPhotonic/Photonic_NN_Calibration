#!/bin/bash
# SLURM array for PIN-FashionMNIST §2.3 PriorMode RECONSTRUCTION ablation.
#
#   3 prior modes × 5 seeds = 15 array tasks
#     TASK / 5 = 0 → fab      (FABRICATION_SCALE — per-block σ, main result)
#     TASK / 5 = 1 → weak     (WEAK_GAUSSIAN — RMS-matched isotropic)
#     TASK / 5 = 2 → no_prior (NO_PRIOR — 4×RMS wide, floor 0.25)
#     TASK % 5      → seed index (0..4)
#
# Dataset: Fashion-MNIST 4-class subset {0,1,5,9}
#   = T-shirt / Trouser / Sandal / Ankle-boot.
#
# Model: PaperPINMNIST4Reconstructor (autoencoder; oracle RMSE 0.064 / PSNR 23.9 dB
#        / SSIM 0.95 from local training).
#
# All tasks: transient regime, composite likelihood ON, 50 windows,
#   val_n=1024, vi_max_steps=2000, nmc=4, σ_init=0.03, label_σ=0.1.
# Wall-clock per task ≈ 1-1.5 h on 2 CPU cores (matches classification array).
# Request 6 h for safety margin.
#
# Usage (from the run directory, after tar-extract):
#   sbatch experiments/pin_pilot/nandi/array_fashion_recon.sbatch

#SBATCH --job-name=pin_fashion_recon_abl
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
# Environment
# -----------------------------------------------------------------------------
ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

# Fashion-MNIST artefacts bundled under _remote_data/.
export PIN_FASHION_ROOT="$PWD/_remote_data/data_fashion/FashionMNIST/raw"
# Recon-specific checkpoint path env var (consumed by smoke_10w_recon.py).
export PIN_RECON_CKPT_PATH="$PWD/_remote_data/ckpt_4_fashion_recon/fashion_mnist4_recon_best.pt"
# Default MNIST roots are not used by this run, but kept for parity.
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

OUT_DIR="outputs/$NAME/seed_$(printf '%03d' "$SEED")"
OUT_FILE="$OUT_DIR/smoke_10w_recon.json"

# Resume guard
if [[ -f "$OUT_FILE" ]]; then
  echo "[task $TASK $NAME seed=$SEED] already done ($OUT_FILE) — skipping"
  exit 0
fi

mkdir -p "$OUT_DIR"

echo "[task $TASK $NAME seed=$SEED] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"
echo "[task $TASK $NAME seed=$SEED] dataset=fashion_mnist task=reconstruction prior_mode=$PRIOR_MODE regime=transient composite=on windows=50"

"$PY" -u -m experiments.pin_pilot.smoke_10w_recon \
    --output-dir "$OUT_DIR" \
    --dataset fashion_mnist \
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
    --label-sigma 0.1 \
    --val-n 1024 \
    --vi-max-steps 2000 \
    --vi-nmc 4 \
    --init-log-std -3.5

echo "[task $TASK $NAME seed=$SEED] done date=$(date -Iseconds)"

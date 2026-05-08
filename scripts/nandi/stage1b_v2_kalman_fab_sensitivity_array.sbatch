#!/bin/bash
# §11.13 PIN motion FAB σ sensitivity — N=5 at the §11.9 winning condition.
#
# Pre-registration §11.13 (to be filed): ε=5, W=5, seeds [10835..10839],
# action=1, with new σ_fab=0.0953 (Clements/Reck FDTD MC pushforward)
# replacing the previous hardcoded 0.05. Verifies that the §11.9 N=20
# om_gain lift (+0.575 mean at σ=0.05) is robust to the σ change.
#
# Outputs to a dedicated directory so the §11.9 N=20 (σ=0.05) data is
# preserved.

#SBATCH --job-name=pin_v2_fab_sens
#SBATCH --partition=nodes
#SBATCH --array=0-4%5
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
SEED=$((10835 + ARR))
EPS=5
W=5
ACT=1

OUT_DIR="outputs/pin_motion_v2_kalman_fab_sensitivity"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED")_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] action=$ACT eps=$EPS W=$W seed=$SEED  (NEW σ=0.0953)"
echo "[task $ARR] expected output: $OUT_FILE"
echo "[task $ARR] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"

if [[ -f "$OUT_FILE" ]]; then
  echo "[task $ARR] already done — skipping"
  exit 0
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

STAMP=$(date +%Y%m%d_%H%M%S)
TAG="v2_fab_sens_s${SEED}_e${EPS}_W${W}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" \
    --seeds "$SEED" \
    --eps-scales "$EPS" \
    --Ws "$W" \
    --probe-batch 16 \
    --test-batch 32 \
    --vi-steps 1000 \
    --lr 5e-3 \
    --tag "$TAG" \
    --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"

echo "[task $ARR] done date=$(date -Iseconds) out=$OUT_FILE"

#!/bin/bash
# §11.13.1 + §11.11 multi-action per-window validation.
#
# Layout: 3 actions × 2 ε × 5 seeds × W=10 = 30 tasks.
# Each task: per-window motion eval over 10 deployment windows.
# Per-task wall: ~80-100 min. Concurrent slots: 30. Total wall: ~80-100 min.
#
# Pre-registered (PREREG §11.11 + §11.13 + §11.13.1):
#   actions ∈ {1, 5, 15}
#   ε ∈ {1, 5}     (Yan baseline 1.5 mrad/win + 5× = 7.5 mrad)
#   W = 10          (deployment timeline length)
#   σ_drift_block = 0.0015 (driver default, Bogaerts 2020 SiN baseline)
#   cal arm: basis_aware_shrinkage_correction(P_T) per window
#   labels: oracle=z_ref pristine, uncal=z_drift_w, cal=z_cal_w

#SBATCH --job-name=pin_v2_ma_perwin
#SBATCH --partition=nodes
#SBATCH --array=0-29%30
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
ACTION_VALUES=(1 5 15)
EPS_VALUES=(1 5)

# 3 actions × 2 ε × 5 seeds = 30
# action_idx = ARR / 10
# rem = ARR % 10
# eps_idx = rem / 5
# seed_idx = rem % 5
action_idx=$((ARR / 10))
rem=$((ARR - action_idx * 10))
eps_idx=$((rem / 5))
seed_idx=$((rem - eps_idx * 5))

ACT=${ACTION_VALUES[$action_idx]}
EPS=${EPS_VALUES[$eps_idx]}
SEED=$((10835 + seed_idx))
W=10

OUT_DIR="outputs/pin_motion_v2_ma_perwin"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED")_act_${ACT}_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] action=$ACT eps=$EPS W=$W seed=$SEED"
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
TAG="v2_ma_pw_a${ACT}_s${SEED}_e${EPS}_W${W}"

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

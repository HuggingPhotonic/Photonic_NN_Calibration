#!/bin/bash
# §11.11 PIN motion multi-action validation, Yan-aligned (UPDATED 2026-04-26).
#
# Pre-registered layout (PREREGISTRATION §11.11 + §11.13 σ-rescale amendment):
#   actions ∈ {1, 5, 15} × W ∈ {1, 5} × ε ∈ {5, 20} × seeds [10835..10839]
#   Total = 3 × 2 × 2 × 5 = 60 tasks.
#   σ_drift_block = 0.0015 (default in driver, PIN MNIST physical baseline).
#   ε=5 = 7.5 mrad/win, ε=20 = 30 mrad/win (cf. Bogaerts 2020 1.5 mrad).
#   cal arm: basis_aware_shrinkage_correction(P_T) (§2.3 PIN recon recipe).
#   Labels: oracle = z_ref pristine, uncal = z_drifted, cal = z_corrected.
#
# Layout (ARR = 0..59):
#   action_idx = ARR / 20      (0=action 1, 1=action 5, 2=action 15)
#   rem        = ARR % 20
#   W_idx      = rem / 10      (0=W 1, 1=W 5)
#   rem2       = rem % 10
#   eps_idx    = rem2 / 5      (0=eps 5, 1=eps 20)
#   seed_idx   = rem2 % 5      → seed = 10835 + seed_idx

#SBATCH --job-name=pin_v2_multiact
#SBATCH --partition=nodes
#SBATCH --array=0-59%60
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
ACTION_VALUES=(1 5 15)
W_VALUES=(1 5)
EPS_VALUES=(5 20)

action_idx=$((ARR / 20))
rem=$((ARR - action_idx * 20))
W_idx=$((rem / 10))
rem2=$((rem - W_idx * 10))
eps_idx=$((rem2 / 5))
seed_idx=$((rem2 - eps_idx * 5))

ACT=${ACTION_VALUES[$action_idx]}
W=${W_VALUES[$W_idx]}
EPS=${EPS_VALUES[$eps_idx]}
SEED=$((10835 + seed_idx))

OUT_DIR="outputs/pin_motion_v2_multiaction"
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
TAG="v2_multiact_a${ACT}_s${SEED}_e${EPS}_W${W}"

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

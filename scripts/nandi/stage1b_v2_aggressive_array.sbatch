#!/bin/bash
# §11.10 PIN motion aggressive-VI full-grid replicate.
#
# Pre-registered layout (PREREGISTRATION §11.10, filed 2026-04-24):
#   ε ∈ {1, 5, 20} × seeds [10835..10839] × aggressive VI config
#   (vi_steps=3000, n_mc=4, probe_batch=128).
#   Total tasks = 3 × 5 = 15.
#
# This script is staged but NOT submitted at filing time. §11.10(c) is a
# decision rule: submit only if the single-seed local B run (seed=10835
# ε=1 aggressive, launched 2026-04-24T20:34 local) returns pred_gain > 0.30
# or 0 < pred_gain ≤ 0.30 (inconclusive → Nandi resolve). If B returns
# pred_gain ≤ 0, §11.8 ε=1 null stands as information-theoretic and
# this sbatch is not submitted.
#
# Layout (ARR = 0..14):
#   eps_idx = ARR / 5,   seed_idx = ARR % 5
#   EPS_VALUES  = (1 5 20)
#   SEED_VALUES = (10835 10836 10837 10838 10839)

#SBATCH --job-name=pin_v2_aggr
#SBATCH --partition=nodes
#SBATCH --array=0-14%15
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
EPS_VALUES=(1 5 20)
SEED_VALUES=(10835 10836 10837 10838 10839)

eps_idx=$((ARR / 5))
seed_idx=$((ARR % 5))

EPS=${EPS_VALUES[$eps_idx]}
SEED=${SEED_VALUES[$seed_idx]}

OUT_DIR="outputs/pin_motion_v2_aggressive"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED")_eps_${EPS}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] eps=$EPS seed=$SEED"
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
TAG="v2_aggr_s${SEED}_e${EPS}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_full_metrics.py \
    --action 1 \
    --seeds "$SEED" \
    --eps-scales "$EPS" \
    --probe-batch 128 \
    --test-batch 32 \
    --vi-steps 3000 \
    --n-mc 4 \
    --lr 5e-3 \
    --tag "$TAG" \
    --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action1_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"

echo "[task $ARR] done date=$(date -Iseconds) out=$OUT_FILE"

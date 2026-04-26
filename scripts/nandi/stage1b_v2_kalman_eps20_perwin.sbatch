#!/bin/bash
# §11.13.1 stress-test ladder addition: ε=20 (30 mrad/win) per-window.
#
# Adds the strong-drift point to the ε ladder. ε=1 was found to sit below
# detectability (1.5 mrad × 10 windows ≈ 0.5 rad total drift, swamped by
# observation noise). ε=5 (7.5 mrad/win) and ε=20 (30 mrad/win) span
# detectable-deployment-relevant regimes.
#
# Layout: ε=20 × W=10 × seeds [10835..10839] = 5 tasks.
# Output: outputs/pin_motion_v2_perwin_eps20/

#SBATCH --job-name=pin_v2_pw_e20
#SBATCH --partition=nodes
#SBATCH --array=0-4%5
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
SEED=$((10835 + ARR))
EPS=20
W=10
ACT=1

OUT_DIR="outputs/pin_motion_v2_perwin_eps20"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED")_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] action=$ACT eps=$EPS W=$W seed=$SEED  (per-window stress test)"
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
TAG="v2_pw_e20_s${SEED}_e${EPS}_W${W}"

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

#!/bin/bash
# §11.13.2 alt: σ=0.05 (old §11.9 N=20 scale) per-window comparison.
#
# Tests whether basis-aware shrinkage works at the strongly-detectable drift
# regime that previously gave digital-twin om_gain +0.575 (§11.9 N=20).
# σ=0.05 ε=5 → 32 mrad/win innov, ||drift||=9.4 at W=5 (per §11.9 data).
#
# Layout: ε=5 × W=10 × seeds [10835..10839] = 5 tasks.
# Output: outputs/pin_motion_v2_perwin_s005/

#SBATCH --job-name=pin_v2_pw_s005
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
EPS=5
W=10
ACT=1

OUT_DIR="outputs/pin_motion_v2_perwin_s005"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED")_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] action=$ACT eps=$EPS W=$W seed=$SEED  σ_drift=0.05 (paper scale)"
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
TAG="v2_pw_s005_s${SEED}_e${EPS}_W${W}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" \
    --seeds "$SEED" \
    --eps-scales "$EPS" \
    --Ws "$W" \
    --probe-batch 16 \
    --test-batch 32 \
    --vi-steps 1000 \
    --lr 5e-3 \
    --drift-sigma-mzi 0.05 \
    --drift-sigma-nl 0.05 \
    --tag "$TAG" \
    --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"

echo "[task $ARR] done date=$(date -Iseconds) out=$OUT_FILE"

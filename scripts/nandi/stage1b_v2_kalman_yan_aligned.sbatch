#!/bin/bash
# §11.13.1 PIN motion per-window calibration trajectory (W=10 deployment windows).
#
# Updated 2026-04-26: driver now does PER-WINDOW motion evaluation (oracle
# constant, uncal + cal at every w in 1..W). Per task ~80-100 min local,
# ~40-50 min on Nandi 8-CPU. Cost: 1 oracle refinement + 2W per-window
# refinements + W VI fits per task.
#
# Pre-registered (PREREG §11.13 + §11.13.1 amendment):
#   σ_drift_block = 0.0015 (Bogaerts 2020 SiN-MZI baseline)
#   ε ∈ {1, 5} × W=10 × seeds [10835..10839] = 10 tasks
#   ε=1 → 1.5 mrad/win, ε=5 → 7.5 mrad/win
#   cal arm: basis_aware_shrinkage_correction(P_T) per window
#   labels: oracle=z_ref pristine, uncal=z_drift_w, cal=z_corrected_w

#SBATCH --job-name=pin_v2_perwin
#SBATCH --partition=nodes
#SBATCH --array=0-9%10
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
EPS_VALUES=(1 5)

eps_idx=$((ARR / 5))
seed_idx=$((ARR - eps_idx * 5))

EPS=${EPS_VALUES[$eps_idx]}
SEED=$((10835 + seed_idx))
W=10
ACT=1

OUT_DIR="outputs/pin_motion_v2_perwin"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED")_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] action=$ACT eps=$EPS W=$W seed=$SEED  (Yan-aligned σ_drift=0.0015)"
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
TAG="v2_yan_s${SEED}_e${EPS}_W${W}"

# Note: --drift-sigma-mzi/-nl use the new default 0.0015 from the driver itself.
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

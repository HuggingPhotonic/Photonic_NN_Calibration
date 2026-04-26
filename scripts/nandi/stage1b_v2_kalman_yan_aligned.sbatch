#!/bin/bash
# §11.13 PIN motion calibration aligned with Yan 2025 physical drift baseline.
#
# Pre-registered changes from §11.9:
#   1. σ_drift_block 0.05 → 0.0015 (PIN MNIST scale = Bogaerts 2020 physical
#      baseline, 1.5 mrad/window for SiN MZI thermal drift).
#   2. ε ladder reinterpreted as multiples of physical baseline:
#      ε=1 → 1.5 mrad/win, ε=5 → 7.5 mrad, ε=20 → 30 mrad.
#   3. cal arm: basis_aware_shrinkage_correction(P_T) instead of μ_post.
#   4. labels flipped: oracle = z_ref pristine, uncal = z_drifted, cal = z_corrected.
#
# Layout: ε ∈ {1, 5, 20} × W=5 × seeds [10835..10839] = 15 tasks.
#
# Output dir: outputs/pin_motion_v2_kalman_yan_aligned/
# (preserves §11.9 N=20 outputs at outputs/pin_motion_v2_kalman/ for legacy.)

#SBATCH --job-name=pin_v2_yan_aligned
#SBATCH --partition=nodes
#SBATCH --array=0-14%15
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
EPS_VALUES=(1 5 20)

eps_idx=$((ARR / 5))
seed_idx=$((ARR - eps_idx * 5))

EPS=${EPS_VALUES[$eps_idx]}
SEED=$((10835 + seed_idx))
W=5
ACT=1

OUT_DIR="outputs/pin_motion_v2_kalman_yan_aligned"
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

#!/bin/bash
# §2.5 panel-prescribed J_probe ≈ J_motion test: motion-aligned probes.
#
# Hypothesis: replacing probe_source=pose_dataset (random Pose samples) with
# probe_source=motion_aligned (s10_e01 + 0.1-σ noise, matching iter-1 of Yan
# refinement) re-aligns the probe-likelihood subspace with the motion-task
# Jacobian subspace. If true, η > 0, motion_mpjpe_cal < motion_mpjpe_uncal,
# and the §2.5 active-correction route is recovered.
#
# Layout: 3 actions × 5 seeds = 15 tasks at canonical ε=20 σ=0.01 W=10.
# Output: outputs/pin_motion_v2_ma_motion_aligned/

#SBATCH --job-name=pin_v2_ma_motion_aligned
#SBATCH --partition=nodes
#SBATCH --array=0-14%15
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
action_idx=$((ARR / 5))
seed_idx=$((ARR - action_idx * 5))

ACT=${ACTION_VALUES[$action_idx]}
SEED=$((10835 + seed_idx))
EPS=20
W=10

OUT_DIR="outputs/pin_motion_v2_ma_motion_aligned"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED")_act_${ACT}_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] action=$ACT eps=$EPS W=$W seed=$SEED  probe_source=motion_aligned"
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

TAG="v2_ma_motion_aligned_a${ACT}_s${SEED}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" \
    --seeds "$SEED" \
    --eps-scales "$EPS" \
    --Ws "$W" \
    --probe-batch 16 \
    --test-batch 32 \
    --vi-steps 1000 \
    --lr 5e-3 \
    --probe-source motion_aligned \
    --probe-noise-sigma 0.1 \
    --tag "$TAG" \
    --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"

echo "[task $ARR] done date=$(date -Iseconds) out=$OUT_FILE"

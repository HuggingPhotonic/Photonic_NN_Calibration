#!/bin/bash
# §2.5 IEKF + LM FULL re-submission of timed-out job 30429.
#
# Job 30429 partials (27 tasks at 3h TIMEOUT) showed LM_TIGHT pooled
# rec_frac=+0.348 (PASS_T1) but no task completed full W=15. Observed
# wall ≈ 50 min/window → W=15 needs ≥ 12.5 h per task. This re-submit
# allocates 18 h to ensure every task completes.
#
# Algorithmic config UNCHANGED from 30429 (K=10, CG=30) so this validates
# the gold-standard +0.348 finding at full W=15.
#
# Cells (× 3 actions × 5 seeds = 30 tasks):
#   LM_TIGHT: K=10, σ_q=0.005, μ_LM=1e-3
#   LM_LOOSE: K=10, σ_q=0.05,  μ_LM=1e-3

#SBATCH --job-name=pin_v2_iekf_lm_full
#SBATCH --partition=nodes
#SBATCH --array=0-29%15
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=36:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
ACTION_VALUES=(1 5 15)
CELLS=(LM_TIGHT LM_LOOSE)

cell_idx=$((ARR / 15))
within_cell=$((ARR - cell_idx * 15))
action_idx=$((within_cell / 5))
seed_idx=$((within_cell - action_idx * 5))
ACT=${ACTION_VALUES[$action_idx]}
SEED=$((10835 + seed_idx))
CELL=${CELLS[$cell_idx]}

EPS=20
W=15

case "$CELL" in
  LM_TIGHT) SIGMA_Q=0.005 ;;
  LM_LOOSE) SIGMA_Q=0.05  ;;
  *) echo "unknown cell $CELL" >&2; exit 1 ;;
esac

OUT_DIR="outputs/pin_motion_v2_iekf_lm_full"
OUT_FILE="$OUT_DIR/cell_${CELL}_seed_$(printf '%03d' "$SEED")_act_${ACT}_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] cell=$CELL action=$ACT eps=$EPS W=$W seed=$SEED  K=10 σ_q=$SIGMA_Q CG=30 μ_LM=1e-3 time=18h"
if [[ -f "$OUT_FILE" ]]; then echo "[task $ARR] done — skipping"; exit 0; fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

TAG="v2_iekflmfull_${CELL}_a${ACT}_s${SEED}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" --seeds "$SEED" --eps-scales "$EPS" --Ws "$W" \
    --probe-batch 16 --test-batch 32 --vi-steps 100 --lr 5e-3 \
    --shrinkage-mode identity_W_tight --shrinkage-sigma-q-tight "$SIGMA_Q" \
    --mu-finder iekf --iekf-K 10 --iekf-cg-iters 30 \
    --iekf-lm --iekf-lm-mu-init 1e-3 \
    --tag "$TAG" --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"
echo "[task $ARR] done out=$OUT_FILE"

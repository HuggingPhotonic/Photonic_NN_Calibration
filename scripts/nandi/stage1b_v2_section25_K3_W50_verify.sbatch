#!/bin/bash
# §2.5 — verify K=3 vs K=5 winner at W=50.
#
# K-sweep at W=15 showed K=3 +0.425 > K=5 +0.386, but bootstrap CIs overlap
# (K=3 [0.357, 0.479], K=5 [0.332, 0.439]). Need W=50 N=10 to settle.
# If K=3 ≥ K=5 at W=50, switch production recipe to K=3.
#
# 3 actions × 5 seeds = 15 tasks, K=3 same other params as 30880.

#SBATCH --job-name=pin_v2_K3_W50_verify
#SBATCH --partition=nodes
#SBATCH --array=0-14%15
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=24:00:00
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
W=50

OUT_DIR="outputs/pin_motion_v2_K3_W50_verify"
OUT_FILE="$OUT_DIR/seed_$(printf '%05d' "$SEED")_act_${ACT}_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] act=$ACT seed=$SEED W=$W K=3 (verify vs K=5 winner)"
if [[ -f "$OUT_FILE" ]]; then echo "[task $ARR] done — skipping"; exit 0; fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

TAG="v2_K3verify_a${ACT}_s${SEED}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" --seeds "$SEED" --eps-scales "$EPS" --Ws "$W" \
    --probe-batch 16 --test-batch 32 --vi-steps 100 --lr 5e-3 \
    --shrinkage-mode identity_W_tight --shrinkage-sigma-q-tight 0.005 \
    --mu-finder iekf --iekf-K 3 --iekf-cg-iters 15 \
    --iekf-lm --iekf-lm-mu-init 1e-3 \
    --tag "$TAG" --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"
echo "[task $ARR] done out=$OUT_FILE"

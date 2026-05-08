#!/bin/bash
# §2.5 closed-loop sensor-fusion μ-finder + identity_W_tight shrinkage at canonical ε=20.
# Cross-domain inspired (AO focal-plane sharpening / ORBIT QOC / ILC output projection):
# combined likelihood log p(z|y_probe, y_motion) — motion task observed as second sensor.
# Single-seed: rec_frac=+0.472, FID=6.11 (≈oracle 6.71), Diversity 3.5 (recovery 80%).
# Multi-seed test: cross-seed × cross-action consistency check.

#SBATCH --job-name=pin_v2_closed_loop
#SBATCH --partition=nodes
#SBATCH --array=0-14%15
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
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

OUT_DIR="outputs/pin_motion_v2_closed_loop"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED")_act_${ACT}_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] action=$ACT eps=$EPS W=$W seed=$SEED  μ=closed_loop shrinkage=identity_W_tight"
if [[ -f "$OUT_FILE" ]]; then echo "[task $ARR] done — skipping"; exit 0; fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

TAG="v2_cl_a${ACT}_s${SEED}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" --seeds "$SEED" --eps-scales "$EPS" --Ws "$W" \
    --probe-batch 16 --test-batch 32 --vi-steps 100 --lr 5e-3 \
    --shrinkage-mode identity_W_tight --shrinkage-sigma-q-tight 0.005 \
    --mu-finder closed_loop \
    --cl-K 30 --cl-lr 5e-3 --cl-lambda-motion 1.0 --cl-sigma-motion 0.05 \
    --cl-refine-length 30 --cl-refine-iter 1 \
    --tag "$TAG" --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"
echo "[task $ARR] done out=$OUT_FILE"

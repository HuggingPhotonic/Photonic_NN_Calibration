#!/bin/bash
# §2.5 NCS rigor patch — K-sweep ablation at canonical ε=20, W=15.
#
# Closes "K=5 vs K=10 is just two points, why not K=3 or K=7?" attack.
# Hold CG=15, σ_q=0.005, LM_TIGHT fixed; only K varies.
# K=5 already in 30567 (15 runs). Add K∈{3, 7, 10} same protocol.
#
# 3 K × 3 actions × 5 seeds = 45 tasks. K=10 with CG=15 (cheaper than 30526's
# CG=30) → ≈100 min/task estimate.

#SBATCH --job-name=pin_v2_K_sweep
#SBATCH --partition=nodes
#SBATCH --array=0-44%20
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
K_VALUES=(3 7 10)
ACTION_VALUES=(1 5 15)

k_idx=$((ARR / 15))
within_k=$((ARR - k_idx * 15))
action_idx=$((within_k / 5))
seed_idx=$((within_k - action_idx * 5))
K=${K_VALUES[$k_idx]}
ACT=${ACTION_VALUES[$action_idx]}
SEED=$((10835 + seed_idx))
EPS=20
W=15

OUT_DIR="outputs/pin_motion_v2_K_sweep"
OUT_FILE="$OUT_DIR/K_${K}_seed_$(printf '%05d' "$SEED")_act_${ACT}_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] K=$K act=$ACT seed=$SEED W=$W  CG=15 σ_q=0.005 LM_TIGHT"
if [[ -f "$OUT_FILE" ]]; then echo "[task $ARR] done — skipping"; exit 0; fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

TAG="v2_K${K}_a${ACT}_s${SEED}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" --seeds "$SEED" --eps-scales "$EPS" --Ws "$W" \
    --probe-batch 16 --test-batch 32 --vi-steps 100 --lr 5e-3 \
    --shrinkage-mode identity_W_tight --shrinkage-sigma-q-tight 0.005 \
    --mu-finder iekf --iekf-K "$K" --iekf-cg-iters 15 \
    --iekf-lm --iekf-lm-mu-init 1e-3 \
    --tag "$TAG" --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"
echo "[task $ARR] done out=$OUT_FILE"

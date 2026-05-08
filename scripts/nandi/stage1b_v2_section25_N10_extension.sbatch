#!/bin/bash
# §2.5 NCS rigor patch — N=10 seeds extension at canonical (ε=20, W=50, K=5).
#
# Closes Wilcoxon Holm-3 power floor: N=5 hits min p=1/2^5=0.0312 which
# fails Holm-3 (needs p<0.0167). N=10 gives min p≈0.001, clears Holm-3.
# t-test Holm-3 also benefits from added df (currently 1/3 rejects at N=5).
#
# Adds 5 more seeds (10840-10844) × 3 actions = 15 tasks. Combined with
# existing 30880 (seeds 10835-10839 × 3 acts = 15 tasks), gives N=10.

#SBATCH --job-name=pin_v2_N10_ext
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
# NEW seed range 10840..10844, disjoint from existing 30880's 10835..10839.
SEED=$((10840 + seed_idx))
EPS=20
W=50

OUT_DIR="outputs/pin_motion_v2_section25_W50"   # SAME dir as 30880 — pooled by analysis
OUT_FILE="$OUT_DIR/seed_$(printf '%05d' "$SEED")_act_${ACT}_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] act=$ACT seed=$SEED W=$W  K=5 LM_TIGHT (N=10 extension)"
if [[ -f "$OUT_FILE" ]]; then echo "[task $ARR] done — skipping"; exit 0; fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

TAG="v2_n10ext_a${ACT}_s${SEED}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" --seeds "$SEED" --eps-scales "$EPS" --Ws "$W" \
    --probe-batch 16 --test-batch 32 --vi-steps 100 --lr 5e-3 \
    --shrinkage-mode identity_W_tight --shrinkage-sigma-q-tight 0.005 \
    --mu-finder iekf --iekf-K 5 --iekf-cg-iters 15 \
    --iekf-lm --iekf-lm-mu-init 1e-3 \
    --tag "$TAG" --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"
echo "[task $ARR] done out=$OUT_FILE"

#!/bin/bash
# §2.5 multi-action multi-seed at canonical ε=20 σ=0.01 W=10 with the
# CORRECTED shrinkage (--shrinkage-mode identity_W).
#
# Oracle-μ data (2026-04-26): identity_W gives rec_frac +0.67 at ε=20 vs
# legacy basis_zero -0.45. This sweep tests whether the shrinkage fix
# transfers from oracle-μ to VI's actual μ across 3 actions × 5 seeds.
#
# Layout: 15 tasks (act ∈ {1, 5, 15} × seed ∈ [10835..10839]).

#SBATCH --job-name=pin_v2_idW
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

OUT_DIR="outputs/pin_motion_v2_idW"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED")_act_${ACT}_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] action=$ACT eps=$EPS W=$W seed=$SEED  shrinkage=identity_W"
if [[ -f "$OUT_FILE" ]]; then echo "[task $ARR] done — skipping"; exit 0; fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

TAG="v2_idW_a${ACT}_s${SEED}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" --seeds "$SEED" --eps-scales "$EPS" --Ws "$W" \
    --probe-batch 16 --test-batch 32 --vi-steps 1000 --lr 5e-3 \
    --shrinkage-mode identity_W \
    --tag "$TAG" --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"
echo "[task $ARR] done out=$OUT_FILE"

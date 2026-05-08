#!/bin/bash
# §2.5 NCS rigor patch — ε robustness sweep at W=15.
#
# Closes "ε=20 cherry-pick" reviewer attack. Locked recipe (K=5 GN /
# CG=15 / σ_q=0.005 LM_TIGHT) tested across ε ∈ {5, 10, 30}.
# Combined with existing 30567 ε=20 result, gives 4-point ε sweep.
#
# 3 ε × 3 actions × 5 seeds = 45 tasks, ≈70 min/task at W=15.

#SBATCH --job-name=pin_v2_eps_scan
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
EPS_VALUES=(5 10 30)
ACTION_VALUES=(1 5 15)

eps_idx=$((ARR / 15))
within_eps=$((ARR - eps_idx * 15))
action_idx=$((within_eps / 5))
seed_idx=$((within_eps - action_idx * 5))
EPS=${EPS_VALUES[$eps_idx]}
ACT=${ACTION_VALUES[$action_idx]}
SEED=$((10835 + seed_idx))
W=15

OUT_DIR="outputs/pin_motion_v2_eps_scan"
OUT_FILE="$OUT_DIR/eps_${EPS}_seed_$(printf '%05d' "$SEED")_act_${ACT}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] eps=$EPS act=$ACT seed=$SEED W=$W  K=5 CG=15 LM_TIGHT σ_q=0.005"
if [[ -f "$OUT_FILE" ]]; then echo "[task $ARR] done — skipping"; exit 0; fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

TAG="v2_eps${EPS}_a${ACT}_s${SEED}"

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

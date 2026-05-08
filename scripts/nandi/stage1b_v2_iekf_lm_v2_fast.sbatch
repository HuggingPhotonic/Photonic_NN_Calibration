#!/bin/bash
# §2.5 IEKF + LM v2: speedup pass on the WINNER cell from job 30429.
#
# Job 30429 partials showed LM_TIGHT (σ_q=0.005, K=10, CG=30) pooled
# rec_frac=+0.348 across 95 windows — PASSES PASS_T1 (≥0.30). But all 27
# completed tasks TIMED OUT at the 3h limit (~10min/window dominated by
# K_outer=10 × CG_inner=30 = 2400 forwards/window).
#
# v2 fast cuts compute ~4×: K=5 outer × CG=15 inner = 600 forwards/window
# (≈250s/window expected, ≈63 min for W=15 — well within 3h). Drops the
# LM_LOOSE cell (lost on partials).
#
# Cells (× 3 actions × 5 seeds = 15 tasks):
#   LM_TIGHT only: K=5, σ_q=0.005, CG=15, μ_LM=1e-3
#
# Action set kept at {1,5,15} — only these three have pretrained Yan motion
# checkpoints; actions 10/20 require re-pretraining (out-of-scope, see audit
# memory 2026-04-26 "no re-pretraining base PIN model"). Earlier expansion to
# 5 actions in this sbatch produced 10/25 FAILED tasks in job 30525.

#SBATCH --job-name=pin_v2_iekf_lm_v2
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
# PIN motion has pretrained Yan motion checkpoints ONLY for actions 1, 5, 15
# (`~/PIN_code/pose_generate/logs/ckpt_action{1,5,15}/99.pt`). Actions 10, 20
# fail with FileNotFoundError. Cross-action expansion would require re-pretraining,
# which is out-of-scope (audit memory 2026-04-26).
ACTION_VALUES=(1 5 15)
action_idx=$((ARR / 5))
seed_idx=$((ARR - action_idx * 5))
ACT=${ACTION_VALUES[$action_idx]}
SEED=$((10835 + seed_idx))

EPS=20
W=15

OUT_DIR="outputs/pin_motion_v2_iekf_lm_v2"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED")_act_${ACT}_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] action=$ACT eps=$EPS W=$W seed=$SEED  IEKF+LM K=5 CG=15 σ_q=0.005 μ_LM=1e-3"
if [[ -f "$OUT_FILE" ]]; then echo "[task $ARR] done — skipping"; exit 0; fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

TAG="v2_iekflm2_a${ACT}_s${SEED}"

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

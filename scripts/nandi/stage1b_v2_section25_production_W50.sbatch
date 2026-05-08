#!/bin/bash
# §2.5 PRODUCTION sweep — W=50 × 5 seeds × 3 actions = 15 tasks.
#
# WINNER from 2026-04-27/28 ablations: K=5 GN iter / CG=15 / σ_q=0.005 LM_TIGHT
# (job 30567: pred_rec=+0.386±0.11, beats K=10 +0.295±0.16 by 30% on mean and
#  30% lower variance; K=10 over-iterates in cos/sin nonlinear regime).
#
# Time budget: K=5 W=15 = 63-77 min/task observed. W=50 expects ≈ 4.2h/task.
# Per Nandi resource-sizing rule (4× iterative + 2-3× safety): allocate 24h.
#
# Action set: {1, 5, 15} only (Yan pretrained checkpoints; see audit memory).

#SBATCH --job-name=pin_v2_prod_W50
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

# 3 actions × 5 seeds = 15 conditions.
# IMPORTANT: PIN motion has pretrained Yan checkpoints ONLY for actions {1,5,15};
# expanding to {10,20} fails with FileNotFoundError (project memory 2026-04-27).
ARR=$SLURM_ARRAY_TASK_ID
ACTION_VALUES=(1 5 15)
action_idx=$((ARR / 5))
seed_idx=$((ARR - action_idx * 5))
ACT=${ACTION_VALUES[$action_idx]}
SEED=$((10835 + seed_idx))

EPS=20
W=50

OUT_DIR="outputs/pin_motion_v2_section25_W50"
OUT_FILE="$OUT_DIR/seed_$(printf '%05d' "$SEED")_act_${ACT}_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

# ====================================================================
# WINNER RECIPE — locked in 2026-04-28 from ablation 30567 vs 30526.
# K=5 CG=15 LM_TIGHT beats K=10 by +0.094 abs / 30% lower variance.
# ====================================================================
RECIPE="${PIN_RECIPE:-iekf_lm_tight_K5}"

case "$RECIPE" in
  iekf_lm_tight_K5)
    MU_FINDER=iekf
    EXTRA_ARGS=(--iekf-K 5 --iekf-cg-iters 15 --iekf-lm --iekf-lm-mu-init 1e-3
                --shrinkage-mode identity_W_tight --shrinkage-sigma-q-tight 0.005)
    ;;
  iekf_lm_loose)
    MU_FINDER=iekf
    EXTRA_ARGS=(--iekf-K 10 --iekf-cg-iters 30 --iekf-lm --iekf-lm-mu-init 1e-3
                --shrinkage-mode identity_W_tight --shrinkage-sigma-q-tight 0.05)
    ;;
  closed_loop_bma_full)
    MU_FINDER=closed_loop
    EXTRA_ARGS=(--cl-K 10 --cl-lr 5e-3 --cl-lambda-motion 0.1 --cl-sigma-motion 0.05
                --cl-refine-length 30 --cl-refine-iter 1 --cl-bma-n 4
                --shrinkage-mode identity_W_tight --shrinkage-sigma-q-tight 0.05)
    ;;
  *) echo "unknown PIN_RECIPE=$RECIPE" >&2; exit 1 ;;
esac

echo "[task $ARR] act=$ACT eps=$EPS W=$W seed=$SEED  recipe=$RECIPE  μ-finder=$MU_FINDER"
if [[ -f "$OUT_FILE" ]]; then echo "[task $ARR] done — skipping"; exit 0; fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

TAG="v2_prod_${RECIPE}_a${ACT}_s${SEED}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" --seeds "$SEED" --eps-scales "$EPS" --Ws "$W" \
    --probe-batch 16 --test-batch 32 --vi-steps 100 --lr 5e-3 \
    --mu-finder "$MU_FINDER" \
    "${EXTRA_ARGS[@]}" \
    --tag "$TAG" --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"
echo "[task $ARR] done out=$OUT_FILE"

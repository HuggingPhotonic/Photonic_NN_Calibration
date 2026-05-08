#!/bin/bash
# §2.5 closed-loop estimator-side ablation at canonical ε=20, W=15.
#
# Audit 2026-04-27: closed_loop baseline (30399) shows monotonic cal-oracle
# mpjpe gap growth (+0.029→+0.054 across w=0..9), FID +0.5/win, diversity
# below oracle from w=0. Three-lens audit isolates THREE candidate causes:
#   1. K=30 GN over-iterates in cos/sin nonlinear regime
#   2. σ_q_tight=0.005 << σ_obs ≈ 0.05 → information-theoretic suicide
#   3. Plug-in MAP estimator + λ_motion=1.0 → mode collapse, diversity loss
#
# This array isolates each via 3 cells (× 3 actions × 5 seeds = 45 tasks):
#   C1  K↓ only        : K=10  σ_q=0.005  λ=1.0   BMA=1
#   C2  σ_q↑ only      : K=10  σ_q=0.05   λ=1.0   BMA=1
#   C3  full estim fix : K=10  σ_q=0.05   λ=0.1   BMA=4   (SWA-Gaussian)
#
# C0 baseline already in 30399 (K=30 σ_q=0.005 λ=1.0 BMA=1) — do NOT re-run.
#
# PASS criterion (W=15 trajectory):
#   - cal-oracle mpjpe gap slope < +0.001/win (vs baseline +0.003)
#   - diversity_cal/diversity_oracle ≥ 0.85 in w=0..10
#   - pred_rec ≥ +0.30 pooled
#
# Cost estimate: cl_K=10 × cl_refine_length=30 ≈ 50s/win for fit, 60s for ev_uncal,
# 60-240s for ev_cal (BMA=1→1×, BMA=4→4×). Per task ≈ 30min (BMA=1) / 90min (BMA=4).

#SBATCH --job-name=pin_v2_cl_estim_abl
#SBATCH --partition=nodes
#SBATCH --array=0-44%20
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
# 3 cells × 3 actions × 5 seeds = 45.  Layout (cell,action,seed):
#   ARR = cell*15 + action_idx*5 + seed_idx
ACTION_VALUES=(1 5 15)
CELLS=(K10 SIGMA FULL)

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
  K10)
    CL_K=10;  SIGMA_Q=0.005; LAMBDA=1.0; BMA=1
    ;;
  SIGMA)
    CL_K=10;  SIGMA_Q=0.05;  LAMBDA=1.0; BMA=1
    ;;
  FULL)
    CL_K=10;  SIGMA_Q=0.05;  LAMBDA=0.1; BMA=4
    ;;
  *) echo "unknown cell $CELL" >&2; exit 1 ;;
esac

OUT_DIR="outputs/pin_motion_v2_cl_estim_abl"
OUT_FILE="$OUT_DIR/cell_${CELL}_seed_$(printf '%03d' "$SEED")_act_${ACT}_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] cell=$CELL action=$ACT eps=$EPS W=$W seed=$SEED  K=$CL_K σ_q=$SIGMA_Q λ=$LAMBDA BMA=$BMA"
if [[ -f "$OUT_FILE" ]]; then echo "[task $ARR] done — skipping"; exit 0; fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONUNBUFFERED=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

TAG="v2_cl_${CELL}_a${ACT}_s${SEED}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" --seeds "$SEED" --eps-scales "$EPS" --Ws "$W" \
    --probe-batch 16 --test-batch 32 --vi-steps 100 --lr 5e-3 \
    --shrinkage-mode identity_W_tight --shrinkage-sigma-q-tight "$SIGMA_Q" \
    --mu-finder closed_loop \
    --cl-K "$CL_K" --cl-lr 5e-3 --cl-lambda-motion "$LAMBDA" --cl-sigma-motion 0.05 \
    --cl-refine-length 30 --cl-refine-iter 1 \
    --cl-bma-n "$BMA" \
    --tag "$TAG" --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"
echo "[task $ARR] done out=$OUT_FILE"

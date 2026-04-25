#!/bin/bash
# §11.9 PIN motion multi-window Kalman ablation array (POST-BUGFIX).
#
# Pre-registered layout (PREREGISTRATION §11.9, filed 2026-04-24;
# §11.9 W=1 chain bug fixed 2026-04-25 in stage1b_v2_kalman.py):
#   ε ∈ {5, 20} × W ∈ {2, 5} × seeds [10835..10854] (N=20 extension).
#   Total tasks = 2 × 2 × 20 = 80.
#   W=1 is OMITTED — PREREG §11.9(c) explicitly says "W=1 reuses §11.8
#   ladder verbatim — no re-run". Earlier (pre-bugfix) sbatch had W=1
#   tasks; those outputs are discarded along with the W=2/W=5 ones,
#   which were misinterpreted by the buggy chain (first window observed
#   at z_ref instead of at z_1, halving the effective pooling depth).
#
# Layout (ARR = 0..79):
#   Block = ε bucket (0..1) × W bucket (0..1), each has 20 seed tasks.
#     base = eps_idx * 40 + W_idx * 20, seed = 10835 + (ARR - base)
#
# Concurrency %60: up to 60 parallel tasks on the nodes partition.
# Timing: W=5 × full VI ≈ 1.5 h per seed worst case; 8h pad.
#
# Yan repo: $HOME/PIN_code/pose_generate must be present on Nandi (rsync
# from local before submission — see scripts/nandi/setup_pin_motion.sh).

#SBATCH --job-name=pin_v2_kalman
#SBATCH --partition=nodes
#SBATCH --array=0-79%60
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
EPS_VALUES=(5 20)
W_VALUES=(2 5)

eps_idx=$((ARR / 40))
rem=$((ARR - eps_idx * 40))
W_idx=$((rem / 20))
seed_idx=$((rem - W_idx * 20))

EPS=${EPS_VALUES[$eps_idx]}
W=${W_VALUES[$W_idx]}
SEED=$((10835 + seed_idx))

OUT_DIR="outputs/pin_motion_v2_kalman"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED")_eps_${EPS}_W_${W}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] eps=$EPS W=$W seed=$SEED"
echo "[task $ARR] expected output: $OUT_FILE"
echo "[task $ARR] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"

if [[ -f "$OUT_FILE" ]]; then
  echo "[task $ARR] already done — skipping"
  exit 0
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$HOME/PIN_code/pose_generate:$PWD:${PYTHONPATH:-}"
export YAN_REPO="$HOME/PIN_code/pose_generate"

# The driver writes a ladder JSON covering all seeds×eps×W it was given.
# For Nandi we want one (seed, eps, W) per task; invoke with singletons and
# a per-task tag, then post-hoc merge via scripts/nandi/merge_pin_v2_kalman.py.
STAMP=$(date +%Y%m%d_%H%M%S)
TAG="v2_kalman_s${SEED}_e${EPS}_W${W}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action 1 \
    --seeds "$SEED" \
    --eps-scales "$EPS" \
    --Ws "$W" \
    --probe-batch 16 \
    --test-batch 32 \
    --vi-steps 1000 \
    --lr 5e-3 \
    --tag "$TAG" \
    --device cpu

# Driver writes to logs/pin_motion_pilot/stage1b_${TAG}_action1_${STAMP}.json.
# Move/copy the single-seed result into the flat per-task OUT_FILE so the
# array pattern is usable by downstream scripts.
SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action1_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"

echo "[task $ARR] done date=$(date -Iseconds) out=$OUT_FILE"

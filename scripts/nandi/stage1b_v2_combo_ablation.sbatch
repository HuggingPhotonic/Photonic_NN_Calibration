#!/bin/bash
# §2.5 stronger combo: motion_aligned probes + probe_batch=64 + mle_warm.
#
# Cell E combines every knob in the "right" direction (panel-prescribed):
#   - probe_source = motion_aligned (J_probe ≈ J_motion)
#   - probe_batch = 64 (4× signal vs default)
#   - mle_warm 200 steps @ lr=1e-3 (warm init at likelihood mode)
#   - vi_steps = 2000 (room for VI convergence)
#
# Cell F same as E but vi_steps = 5000 (verify diminishing returns)
# Single seed (10835) × single action (1) × W=1 — direct comparison with 5-cell.
# Output: outputs/pin_motion_v2_w0_abl/

#SBATCH --job-name=pin_v2_w0_combo
#SBATCH --partition=nodes
#SBATCH --array=5,6
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
ACT=1
SEED=10835
EPS=20
W=1

case "$ARR" in
  5) CELL=E_combo;     VI_STEPS=2000; PROBE=64; INIT=mle_warm; WARM_STEPS=200; WARM_LR=1e-3 ;;
  6) CELL=F_combo_vi5; VI_STEPS=5000; PROBE=64; INIT=mle_warm; WARM_STEPS=200; WARM_LR=1e-3 ;;
  *) echo "bad ARR $ARR" >&2; exit 1 ;;
esac

OUT_DIR="outputs/pin_motion_v2_w0_abl"
OUT_FILE="$OUT_DIR/cell_${CELL}_seed_${SEED}_act_${ACT}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] cell=$CELL  vi_steps=$VI_STEPS probe=$PROBE init=$INIT (motion_aligned)"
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

TAG="v2_w0_abl_${CELL}"

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" \
    --seeds "$SEED" \
    --eps-scales "$EPS" \
    --Ws "$W" \
    --probe-batch "$PROBE" \
    --test-batch 32 \
    --vi-steps "$VI_STEPS" \
    --lr 5e-3 \
    --probe-source motion_aligned \
    --probe-noise-sigma 0.1 \
    --w0-init-mode mle_warm \
    --w0-warm-steps "$WARM_STEPS" \
    --w0-warm-lr "$WARM_LR" \
    --tag "$TAG" \
    --device cpu

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"

echo "[task $ARR] done date=$(date -Iseconds) out=$OUT_FILE"

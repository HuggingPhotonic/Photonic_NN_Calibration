#!/bin/bash
# §2.5 panel-prescribed w=0 bottleneck ablation (4 cells × 1 seed × 1 action).
#
# Tests the panel hypothesis: VI in w=0 fails because it starts from prior.mean
# (z_ref) and 1000 Adam steps don't reach the likelihood mode. Three knobs:
#   A — give VI more budget (5000 steps)
#   B — give the likelihood more SNR (probe_batch 16 → 64)
#   C — give VI a better init (mle_warm pretraining)
#
# Cell 0 reproduces the multi-action canonical config at single seed for parity.
# Layout: 4 tasks (cell 0/A/B/C), each W=1 (only the warm-up window matters here).
# Output: outputs/pin_motion_v2_w0_abl/

#SBATCH --job-name=pin_v2_w0_abl_v2
#SBATCH --partition=nodes
#SBATCH --array=3,4
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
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
  0) CELL=baseline; VI_STEPS=1000; PROBE=16; INIT=prior;    WARM_STEPS=0   ; WARM_LR=1e-3 ;;
  1) CELL=A_budget; VI_STEPS=5000; PROBE=16; INIT=prior;    WARM_STEPS=0   ; WARM_LR=1e-3 ;;
  2) CELL=B_signal; VI_STEPS=1000; PROBE=64; INIT=prior;    WARM_STEPS=0   ; WARM_LR=1e-3 ;;
  3) CELL=C_init;   VI_STEPS=1000; PROBE=16; INIT=mle_warm; WARM_STEPS=200 ; WARM_LR=1e-3 ;;
  4) CELL=D_init_aggressive; VI_STEPS=1000; PROBE=16; INIT=mle_warm; WARM_STEPS=500 ; WARM_LR=5e-3 ;;
  *) echo "bad ARR $ARR" >&2; exit 1 ;;
esac

OUT_DIR="outputs/pin_motion_v2_w0_abl"
OUT_FILE="$OUT_DIR/cell_${CELL}_seed_${SEED}_act_${ACT}.json"
mkdir -p "$OUT_DIR"

echo "[task $ARR] cell=$CELL  vi_steps=$VI_STEPS probe=$PROBE init=$INIT warm_steps=$WARM_STEPS"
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

TAG="v2_w0_abl_${CELL}"

EXTRA_FLAGS=()
if [[ "$INIT" == "mle_warm" ]]; then
  EXTRA_FLAGS=(--w0-init-mode mle_warm --w0-warm-steps "$WARM_STEPS" --w0-warm-lr "$WARM_LR")
fi

"$PY" -u experiments/pin_motion_pilot/stage1b_v2_kalman.py \
    --action "$ACT" \
    --seeds "$SEED" \
    --eps-scales "$EPS" \
    --Ws "$W" \
    --probe-batch "$PROBE" \
    --test-batch 32 \
    --vi-steps "$VI_STEPS" \
    --lr 5e-3 \
    --tag "$TAG" \
    --device cpu \
    "${EXTRA_FLAGS[@]}"

SRC=$(ls -t logs/pin_motion_pilot/stage1b_${TAG}_action${ACT}_*.json | head -n 1)
cp "$SRC" "$OUT_FILE"

echo "[task $ARR] done date=$(date -Iseconds) out=$OUT_FILE"

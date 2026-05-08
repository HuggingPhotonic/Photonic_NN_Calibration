#!/bin/bash
# Frozen-task-basis experiment — deployment-feasibility ablation.
#
# Motivation: _compute_task_basis uses val labels (y_true) each window to
# build P_T. In deployment, val labels aren't realistically available per
# window. Factory-calibrated P_T (compute once at w=0, freeze) is cheap.
# If frozen ≥ dynamic at w=50, label dependency collapses to one-shot.
#
# Arms (ARR = ARM_ID * 5 + SEED):
#   0: Clements adapt     FROZEN   (meanfield  VI)          [NEW pair]
#   1: Clements adapt     DYNAMIC  (meanfield  VI)          [NEW pair;
#       no existing Clements adapt-meanfield dynamic on Nandi]
#   2: Clements composite FROZEN   (blockdiag  VI)          [pairs existing
#       composite dynamic: tr_w50 s23sidecar fab composite]
#   3: Reck     adapt     FROZEN   (meanfield  VI)          [pairs existing
#       adapt dynamic: tr_reck_sidecar s23sidecar fab composite]
#
# (Reck composite collapses to meanfield == adapt — no separate arm.)
# No rollback on any arm (matches existing sidecar composite, also no-RB).
#
# Timing: existing Reck sidecar composite w/o RB ≈ 2h15m per task.
# TimeLimit 8h = ~3.5× pad (TimeLimit cannot be extended on running jobs).
# Concurrency %20 = all 20 in parallel on nodes partition.

#SBATCH --job-name=tr_freezebasis
#SBATCH --partition=nodes
#SBATCH --array=0-19%20
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
ARM_ID=$((ARR / 5))
SEED=$((ARR % 5))

ADAPT="--adaptive-probes --probe-pool-size 500 --probe-selector greedy"

case $ARM_ID in
  0)
    ARCH=clem; METHOD=adapt;     MODE=frozen
    CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fab.yaml
    EXTRA="$ADAPT --vi-family meanfield --freeze-task-basis"
    ;;
  1)
    ARCH=clem; METHOD=adapt;     MODE=dynamic
    CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fab.yaml
    EXTRA="$ADAPT --vi-family meanfield"
    ;;
  2)
    ARCH=clem; METHOD=composite; MODE=frozen
    CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fab.yaml
    EXTRA="$ADAPT --vi-family blockdiag --freeze-task-basis"
    ;;
  3)
    ARCH=reck; METHOD=adapt;     MODE=frozen
    CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_fab.yaml
    EXTRA="$ADAPT --vi-family meanfield --freeze-task-basis"
    ;;
  *)
    echo "bad ARM_ID=$ARM_ID"; exit 1
    ;;
esac

# Mirror run.py out_dir construction for the resume guard.
if [[ $ARCH == clem ]]; then
  BASE=outputs/task_recovery_s23sidecar/fab/gaingrid_1p0
else
  BASE=outputs/task_recovery_reck_s23sidecar/fab/gaingrid_1p0
fi
VI_SEG=""
[[ $METHOD == composite ]] && VI_SEG="/vifamily_blockdiag"
FREEZE_SEG=""
[[ $MODE == frozen ]] && FREEZE_SEG="/frozen_task_basis"

OUT_DIR="${BASE}${VI_SEG}/adapt_probes_P500_sel-greedy${FREEZE_SEG}/w50"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] arm=$ARM_ID arch=$ARCH method=$METHOD mode=$MODE seed=$SEED"
echo "[task $ARR] expected output: $OUT_FILE"
echo "[task $ARR] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"

# Resume guard — a complete seed JSON has 50 records.
if [[ -f "$OUT_FILE" ]] && "$PY" -c "import json,sys; d=json.load(open('$OUT_FILE')); sys.exit(0 if isinstance(d,list) and len(d)>=50 else 1)" >/dev/null 2>&1; then
  echo "[task $ARR] already complete (>=50 records) — skipping"
  exit 0
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.

"$PY" -u experiments/task_recovery_pilot/run.py \
    --config "$CONFIG" \
    --n-windows 50 \
    --gain-grid 1.0 \
    --controller gain_search \
    --output-suffix w50 \
    --seed-start "$SEED" --seed-end "$SEED" \
    $EXTRA

echo "[task $ARR] done date=$(date -Iseconds)"

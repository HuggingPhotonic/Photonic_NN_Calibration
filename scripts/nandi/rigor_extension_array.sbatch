#!/bin/bash
# §2.3 rigor extension — two targeted sub-experiments in one array.
#
# Motivation (from expert panel review 2026-04-23):
#   #1  Clements composite × (FAB, NO_PRIOR) is the weakest cell: n=5 gives
#       FAB−UNCAL CI ±0.26, CI still crosses 0 though the point estimate
#       is +0.17. Extending to n=12 is the smallest fix that tightens the
#       SE by ~√(12/5) ≈ 1.55× → projected CI ±0.17, likely excluding 0.
#   #3  gain robustness of the calibration controller. Existing runs all
#       fix g=1.0. Paper would benefit from 2 additional gain points
#       (g=0.5, g=1.5) at FAB × 3 seeds to show the lift is not fragile
#       to gain mis-specification.
#
# Layout (ARR = 0..19, all blockdiag composite with adaptive probes P500):
#   0- 6: FAB      × seeds 5..11    × gain 1.0    [scale-up block A]
#   7-13: NO_PRIOR × seeds 5..11    × gain 1.0    [scale-up block B]
#  14-16: FAB      × seeds 0..2     × gain 0.5    [robustness block]
#  17-19: FAB      × seeds 0..2     × gain 1.5    [robustness block]
#
# Concurrency %20 = all tasks parallel on the nodes partition (160 cores
# at 8 cpus/task, well inside the nodes cap of 4 × 256 cores).
# Timing: existing composite+blockdiag at g=1.0 averages ~2h. TimeLimit
# 8h = 4× pad per the skill's resource-safety defaults. Aston cannot
# extend TimeLimit on running jobs, so we over-ask up front.

#SBATCH --job-name=tr_rigor_ext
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

# Decode layout
if [[ $ARR -lt 7 ]]; then
  BLOCK=scaleup_fab
  PRIOR=fab
  SEED=$((ARR + 5))
  GAIN=1.0
  GAIN_TAG=1p0
  CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fab.yaml
elif [[ $ARR -lt 14 ]]; then
  BLOCK=scaleup_noprior
  PRIOR=noprior
  SEED=$((ARR - 7 + 5))
  GAIN=1.0
  GAIN_TAG=1p0
  CONFIG=experiments/task_recovery_pilot/config_s23sidecar_noprior.yaml
elif [[ $ARR -lt 17 ]]; then
  BLOCK=robust_g05
  PRIOR=fab
  SEED=$((ARR - 14))
  GAIN=0.5
  GAIN_TAG=0p5
  CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fab.yaml
else
  BLOCK=robust_g15
  PRIOR=fab
  SEED=$((ARR - 17))
  GAIN=1.5
  GAIN_TAG=1p5
  CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fab.yaml
fi

# Output path — mirror run.py suffix construction.
# composite arm = blockdiag VI + adaptive probes (P500, greedy).
OUT_DIR="outputs/task_recovery_s23sidecar/$PRIOR/gaingrid_$GAIN_TAG/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] block=$BLOCK prior=$PRIOR seed=$SEED gain=$GAIN"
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
    --gain-grid "$GAIN" \
    --controller gain_search \
    --output-suffix w50 \
    --seed-start "$SEED" --seed-end "$SEED" \
    --adaptive-probes --probe-pool-size 500 --probe-selector greedy \
    --vi-family blockdiag

echo "[task $ARR] done date=$(date -Iseconds)"

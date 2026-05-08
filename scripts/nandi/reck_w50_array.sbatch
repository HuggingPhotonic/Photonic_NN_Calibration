#!/bin/bash
# §2.3 Reck parallel — w=50 × 5 seeds × 2 controller arms = 10 tasks.
# Mirrors the s23sidecar array topology (2 controllers × 5 seeds) but
# fixes the topology to Reck and prior to fabrication_scale. Goal:
# architecture-parity vs. Clements on the same drift/probe/VI settings.
#
# Resource budget: same per-task as the s23sidecar array (8 cpus, 12G,
# 8h) since the Reck unitary's sequential schedule has no extra cost
# beyond the Clements path (both compose N(N-1)/2 MZI blocks). 10 tasks
# concurrent × 8 cpus = 80 cores, comfortable on the nodes partition.

#SBATCH --job-name=tr_reck_w50
#SBATCH --partition=nodes
#SBATCH --array=0-9%10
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

# Layout: ARR = CONTROL_ID * 5 + SEED
# CONTROL_ID ∈ {0,1}  → {baseline, composite}
# SEED       ∈ {0..4}
CONTROL_ID=$((ARR / 5))
SEED=$((ARR % 5))

CONFIG=experiments/task_recovery_pilot/config_reck_w50_anchor46.yaml

case $CONTROL_ID in
  0) CONTROL=baseline;  EXTRA=""; CONTROL_DIR="w50_baseline" ;;
  # Composite arm on Reck = adaptive probes + rollback + meanfield VI.
  # Clements' composite uses --vi-family blockdiag, which indexes the
  # variational Cholesky by Clements column blocks. Reck's sequential
  # schedule has per-MZI layers of size 1, so blockdiag collapses to
  # mean-field; ReckCalibrator raises NotImplementedError rather than
  # silently pretending off-diagonals exist. We therefore run Reck
  # composite with meanfield VI + rollback; the adaptive-probe
  # contribution stays isolated. Flagged in §2.3 methodology note.
  1) CONTROL=composite; EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --rollback-sigma 1.0 --rollback-length 1"; CONTROL_DIR="w50" ;;
  *) echo "bad CONTROL_ID=$CONTROL_ID"; exit 1 ;;
esac

BASE=outputs/task_recovery_reck_w50/gaingrid_1p0
if [[ $CONTROL_ID -eq 0 ]]; then
  OUT_DIR="$BASE/w50_baseline"
  SUFFIX=w50_baseline
else
  OUT_DIR="$BASE/vifamily_meanfield/adapt_probes_P500_sel-greedy_rb1p0L1/w50"
  SUFFIX=w50
fi
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] control=$CONTROL seed=$SEED node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"
echo "[task $ARR] expected output: $OUT_FILE"

# Resume guard — a complete seed JSON has 50 records. We accept any
# pre-existing file that parses as a >=50-record list; otherwise redo.
if [[ -f "$OUT_FILE" ]] && "$PY" -c "import json,sys; d=json.load(open('$OUT_FILE')); sys.exit(0 if isinstance(d,list) and len(d)>=50 else 1)" >/dev/null 2>&1; then
  echo "[task $ARR] already complete ($OUT_FILE has >=50 records) — skipping"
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
    --output-suffix "$SUFFIX" \
    --seed-start "$SEED" --seed-end "$SEED" \
    $EXTRA

echo "[task $ARR] done date=$(date -Iseconds)"

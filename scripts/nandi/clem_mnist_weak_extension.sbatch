#!/bin/bash
# Clements MNIST class WEAK-arm extension — align n=5 to n=12.
#
# Motivation: cross_arch_recovery Table 1 reports MM (code: weak_gaussian)
# at only n=5 for the clem-class-MNIST cell, while FAB and WEAK (code: no_prior)
# already have n=12. This asymmetry was a historical gap in the rigor
# extension of 2026-04-23 (rigor_extension_array.sbatch covered FAB and
# NO_PRIOR but not WEAK on this cell). 7 additional WEAK seeds (5-11) bring
# the MM arm to n=12 matching FAB/NPR.
#
# Layout: 7 tasks, one per seed 5..11, all blockdiag composite gain=1.0.
# Resource budget: existing composite+blockdiag at g=1.0 averages ~2h on
# `nodes` partition; TimeLimit 8h = 4× pad per resource-safety defaults.
# Concurrency %7 = fully parallel; 7 × 8 cpus = 56 cores, comfortably
# inside the nodes-partition cap.

#SBATCH --job-name=tr_clem_mnist_weak_ext
#SBATCH --partition=nodes
#SBATCH --array=0-6%7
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
SEED=$((ARR + 5))
CONFIG=experiments/task_recovery_pilot/config_s23sidecar_weak.yaml

OUT_DIR="outputs/task_recovery_s23sidecar/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] seed=$SEED  out=$OUT_FILE"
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
    --adaptive-probes --probe-pool-size 500 --probe-selector greedy \
    --vi-family blockdiag

echo "[task $ARR] done date=$(date -Iseconds)"

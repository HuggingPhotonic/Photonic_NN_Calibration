#!/bin/bash
# §2.3 Reck parity — RB3 fill. Replaces the RB σ=1.0 composite arm from the
# original reck_w50_array.sbatch (jobid 28422) with the σ=3.0 variant that
# mirrors Clements w50's `rb3.0L1/vifamily_blockdiag/adapt_probes_P500_sel-greedy`
# arm — the intended apples-to-apples parity cell.
#
# Scope: 1 arm × 5 seeds = 5 array tasks. The composite arm uses
# adaptive + meanfield VI + RB3.0L1 (blockdiag→meanfield is topology-forced
# on Reck, same as the §11.7 Reck sidecar). The old rb1.0L1/ outputs under
# task_recovery_reck_w50 are orphaned by this run — leave them on disk for
# now; analysis script will point only at rb3.0L1/.
#
# Resource budget: composite+RB on Reck ran 2h38m under σ=1.0 (jobid 28422).
# σ=3.0 widens the rollback band so fewer commits trigger a revert — if
# anything wall-clock is shorter, not longer. 8h cap = 3× pad.

#SBATCH --job-name=tr_reck_w50_rb3fill
#SBATCH --partition=nodes
#SBATCH --array=0-4%5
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
SEED=$ARR   # 0..4

CONFIG=experiments/task_recovery_pilot/config_reck_w50_anchor46.yaml

# Composite arm — adaptive + meanfield + RB3.0L1. Mirrors Clements
# composite+RB3 modulo the blockdiag→meanfield topology-forced swap.
EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --rollback-sigma 3.0 --rollback-length 1 --vi-family meanfield"
SUFFIX=w50

# Output path from run.py's layout (see run.py ~line 670):
#   {output_dir}/gaingrid_1p0/rb3.0L1/adapt_probes_P500_sel-greedy/w50
# meanfield is the default and emits no `vifamily_*` segment.
OUT_DIR="outputs/task_recovery_reck_w50/gaingrid_1p0/rb3.0L1/adapt_probes_P500_sel-greedy/w50"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] seed=$SEED arm=composite+RB3.0L1 node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"
echo "[task $ARR] expected output: $OUT_FILE"

# Resume guard — accept any pre-existing file that parses as >=50 records.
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

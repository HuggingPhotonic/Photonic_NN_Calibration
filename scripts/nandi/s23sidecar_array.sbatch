#!/bin/bash
# §11.7 sidecar — static-prior ablation × controller arm × 5 seeds × w=50.
# 30 array tasks = 3 priors × 2 controllers × 5 seeds. All concurrent.
#
# Resource budget rationale: previous w=50 sweep (25 tasks, 8 cpus each,
# %25 concurrency) cleared in 3h12m on the `nodes` partition. At 8 cpus
# per task × 30 concurrent = 240 cores, well within the nodes partition
# capacity (4 × 256 cores). Time budget 8h = 2.5× expected per-task
# wall-clock (~3h) to honour the skill's "3-4× expected" pad against
# requeue + noisy neighbour; Aston cannot extend TimeLimit mid-run.
#
# Task index encodes (prior × controller × seed) via a flat arithmetic
# layout so the array can be resumed by re-submitting the same range.

#SBATCH --job-name=tr_s23sidecar
#SBATCH --partition=nodes
#SBATCH --array=0-29%30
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

# Layout: ARR = PRIOR_ID * 10 + CONTROL_ID * 5 + SEED
# PRIOR_ID ∈ {0,1,2}  → {fab, weak, noprior}
# CONTROL_ID ∈ {0,1}  → {baseline, composite}
# SEED      ∈ {0..4}
PRIOR_ID=$((ARR / 10))
CONTROL_ID=$(((ARR % 10) / 5))
SEED=$((ARR % 5))

case $PRIOR_ID in
  0) PRIOR=fab;     CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fab.yaml ;;
  1) PRIOR=weak;    CONFIG=experiments/task_recovery_pilot/config_s23sidecar_weak.yaml ;;
  2) PRIOR=noprior; CONFIG=experiments/task_recovery_pilot/config_s23sidecar_noprior.yaml ;;
  *) echo "bad PRIOR_ID=$PRIOR_ID"; exit 1 ;;
esac

case $CONTROL_ID in
  0) CONTROL=baseline;  EXTRA=""; CONTROL_DIR="w50_baseline" ;;
  1) CONTROL=composite; EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"; CONTROL_DIR="w50" ;;
  *) echo "bad CONTROL_ID=$CONTROL_ID"; exit 1 ;;
esac

# Output path mirrors run.py's suffix construction. For baseline the only
# suffix is w50_baseline; for composite the path is vifamily_blockdiag/
# adapt_probes_P500_sel-greedy/w50 under gaingrid_1p0.
BASE=outputs/task_recovery_s23sidecar/$PRIOR/gaingrid_1p0
if [[ $CONTROL_ID -eq 0 ]]; then
  OUT_DIR="$BASE/w50_baseline"
  SUFFIX=w50_baseline
else
  OUT_DIR="$BASE/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
  SUFFIX=w50
fi
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] prior=$PRIOR control=$CONTROL seed=$SEED node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"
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

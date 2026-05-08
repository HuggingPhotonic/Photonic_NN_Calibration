#!/bin/bash
# §11.7 sidecar — Reck parity: static-prior ablation × controller arm × 5
# seeds × w=50 on a Reck triangular mesh. 30 array tasks = 3 priors × 2
# controllers × 5 seeds. Mirrors scripts/nandi/s23sidecar_array.sbatch
# (Clements) one-to-one on every axis EXCEPT:
#
#   (a) configs: config_reck_s23sidecar_{fab,weak,noprior}.yaml point at
#       the Reck pretrain ckpt (HybridReckClassifier branch in
#       run.py's _TOPOLOGY_REGISTRY dispatch) and outputs/ path;
#   (b) composite-arm VI family: blockdiag → meanfield. Rationale:
#       Clements' composite uses --vi-family blockdiag, which indexes the
#       variational Cholesky by Clements column blocks. Reck's strictly-
#       sequential schedule has per-MZI layers of size 1, so blockdiag
#       collapses to mean-field; ReckCalibrator raises NotImplementedError
#       rather than silently pretending off-diagonals exist. We therefore
#       use --vi-family meanfield for Reck composite. Every other knob
#       (adaptive probes P=500 greedy, anchor_46 bank, seed stream, rng
#       primes, drift parameters, prior-mode YAMLs) is bit-identical to
#       the Clements sidecar. NO rollback — mirroring Clements sidecar
#       composite (which also has no rollback). This keeps the Reck
#       sidecar's six S1..S6 comparisons operationally paired to the
#       Clements sidecar's.
#
# Output layout (for analysis script convenience):
#   outputs/task_recovery_reck_s23sidecar/<prior>/gaingrid_1p0/
#     baseline  → w50_baseline/seed_<SEED>.json
#     composite → adapt_probes_P500_sel-greedy/w50/seed_<SEED>.json
#       (note: no vifamily_* segment, because meanfield is run.py's
#        default and is NOT emitted into the path — see run.py line 675).
#
# Resource budget (matches Clements sidecar): 8 cpus × 12G × 8h per task,
# %30 concurrency. Prior Reck w50 timings: baseline ~1h35m, composite
# (with rollback) ~2h40m. Composite here drops rollback so should land
# near ~2h15m — 3.5× pad under the 8h cap.

#SBATCH --job-name=tr_reck_s23sidecar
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
  0) PRIOR=fab;     CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_fab.yaml ;;
  1) PRIOR=weak;    CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_weak.yaml ;;
  2) PRIOR=noprior; CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_noprior.yaml ;;
  *) echo "bad PRIOR_ID=$PRIOR_ID"; exit 1 ;;
esac

case $CONTROL_ID in
  0) CONTROL=baseline;  EXTRA=""; CONTROL_DIR="w50_baseline" ;;
  # Composite: adaptive + meanfield VI, no rollback (matches Clements
  # sidecar composite modulo the topology-forced blockdiag→meanfield
  # substitution). --vi-family meanfield is run.py's default, passed
  # explicitly here for auditability.
  1) CONTROL=composite; EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family meanfield"; CONTROL_DIR="w50" ;;
  *) echo "bad CONTROL_ID=$CONTROL_ID"; exit 1 ;;
esac

BASE=outputs/task_recovery_reck_s23sidecar/$PRIOR/gaingrid_1p0
if [[ $CONTROL_ID -eq 0 ]]; then
  OUT_DIR="$BASE/w50_baseline"
  SUFFIX=w50_baseline
else
  # Meanfield is run.py's default → no vifamily_* path segment is emitted.
  OUT_DIR="$BASE/adapt_probes_P500_sel-greedy/w50"
  SUFFIX=w50
fi
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] prior=$PRIOR control=$CONTROL seed=$SEED node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"
echo "[task $ARR] expected output: $OUT_FILE"

# Resume guard — a complete seed JSON has 50 records. Accept any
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

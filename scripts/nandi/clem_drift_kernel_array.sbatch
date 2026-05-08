#!/bin/bash
# Held-out drift kernel test — Clem 16-mode Fashion class.
# Replaces the standard Brownian (independent-Gaussian-increments) drift
# with AR(1) (auto-correlated stationary increments) at long correlation
# length. Tests whether the FAB-Weak ordering is robust to the
# stationarity-style drift kernel choice (Bayesian-reviewer concern).
#
# 3 priors × 12 seeds = 36 tasks.

#SBATCH --job-name=clem_drift_kernel
#SBATCH --partition=nodes
#SBATCH --array=0-35%30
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
PRIOR_IDX=$((ARR / 12))
SEED=$((ARR % 12))

case $PRIOR_IDX in
  0) PRIOR=fab;     SRC_CFG=experiments/task_recovery_pilot/config_s23sidecar_fashion_fab.yaml ;;
  1) PRIOR=weak;    SRC_CFG=experiments/task_recovery_pilot/config_s23sidecar_fashion_weak.yaml ;;
  2) PRIOR=noprior; SRC_CFG=experiments/task_recovery_pilot/config_s23sidecar_fashion_noprior.yaml ;;
  *) echo "bad PRIOR_IDX=$PRIOR_IDX"; exit 2 ;;
esac

DST_CFG="/tmp/clem_drift_ar1_${ARR}_${PRIOR}.yaml"
cp "$SRC_CFG" "$DST_CFG"

# Switch from brownian → ar1 (stationary). Keep step σ identical so
# total drift power matches; only the kernel changes.
sed -i "s|mode: brownian|mode: ar1|" "$DST_CFG"
NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/fashion_mnist
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: $NANDI_DS|" "$DST_CFG"
# Patch output_dir to a separate tree for this experiment
sed -i "s|outputs/task_recovery_s23sidecar_fashion/|outputs/clem_drift_kernel_ar1/|" "$DST_CFG"

EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
OUT_DIR="outputs/clem_drift_kernel_ar1/$PRIOR/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] kernel=ar1 prior=$PRIOR seed=$SEED"

if [[ -f "$OUT_FILE" ]] && "$PY" -c "
import json, sys
d = json.load(open('$OUT_FILE'))
sys.exit(0 if isinstance(d, list) and len(d) >= 50 else 1)
" >/dev/null 2>&1; then
  echo "[task $ARR] already complete — skipping"
  exit 0
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.

"$PY" -u experiments/task_recovery_pilot/run.py \
    --config "$DST_CFG" \
    --n-windows 50 \
    --gain-grid 1.0 \
    --controller gain_search \
    --output-suffix w50 \
    --seed-start "$SEED" --seed-end "$SEED" \
    $EXTRA

rm -f "$DST_CFG"
echo "[task $ARR] done date=$(date -Iseconds)"

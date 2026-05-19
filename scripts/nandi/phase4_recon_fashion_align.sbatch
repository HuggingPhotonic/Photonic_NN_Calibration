#!/bin/bash
# Phase 4 — Fashion recon partial-seed re-run (clem+reck × fab/weak/npr).
# Submit from: ~/scratch/tr_fashion_recon/
# 6 array tasks targeting the specific partial seeds that stopped at w=47/48.
#
# Mapping:
#   ARR 0 : clem-FAB seed=1
#   ARR 1 : clem-WEAK seed=0
#   ARR 2 : clem-WEAK seed=3
#   ARR 3 : clem-WEAK seed=7
#   ARR 4 : reck-FAB seed=7
#   ARR 5 : reck-NPR seed=11
#
# --time=16h (4× observed wallclock of 4h22m for typical recon seed).

#SBATCH --job-name=phase4_recon_fashion
#SBATCH --partition=nodes
#SBATCH --array=0-5%6
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR="$SLURM_ARRAY_TASK_ID"

case $ARR in
  0) ARCH=clem; PRIOR=fab;     SEED=1
     CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fashion_recon_fab.yaml
     EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
     OUT_DIR="outputs/task_recovery_s23sidecar_fashion_recon/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
     ;;
  1) ARCH=clem; PRIOR=weak;    SEED=0
     CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fashion_recon_weak.yaml
     EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
     OUT_DIR="outputs/task_recovery_s23sidecar_fashion_recon/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
     ;;
  2) ARCH=clem; PRIOR=weak;    SEED=3
     CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fashion_recon_weak.yaml
     EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
     OUT_DIR="outputs/task_recovery_s23sidecar_fashion_recon/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
     ;;
  3) ARCH=clem; PRIOR=weak;    SEED=7
     CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fashion_recon_weak.yaml
     EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
     OUT_DIR="outputs/task_recovery_s23sidecar_fashion_recon/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
     ;;
  4) ARCH=reck; PRIOR=fab;     SEED=7
     CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_fashion_recon_fab.yaml
     EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family meanfield"
     OUT_DIR="outputs/task_recovery_reck_s23sidecar_fashion_recon/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
     ;;
  5) ARCH=reck; PRIOR=noprior; SEED=11
     CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_fashion_recon_noprior.yaml
     EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family meanfield"
     OUT_DIR="outputs/task_recovery_reck_s23sidecar_fashion_recon/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
     ;;
  *) echo "bad ARR=$ARR"; exit 2 ;;
esac

OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] arch=$ARCH prior=$PRIOR seed=$SEED config=$CONFIG"
echo "[task $ARR] expected output: $OUT_FILE"
echo "[task $ARR] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"

# Resume guard: skip if seed file already has >=50 records with rmse_cal.
if [[ -f "$OUT_FILE" ]] && "$PY" -c "
import json, sys
d = json.load(open('$OUT_FILE'))
ok = isinstance(d, list) and len(d) >= 50 and all('rmse_cal' in r for r in d)
sys.exit(0 if ok else 1)
" >/dev/null 2>&1; then
  echo "[task $ARR] already complete (>=50 records, rmse_cal present) — skipping"
  exit 0
fi

# Delete partial output so the runner starts fresh from window 0.
if [[ -f "$OUT_FILE" ]]; then
  echo "[task $ARR] removing partial output to force fresh start: $OUT_FILE"
  mv "$OUT_FILE" "$OUT_FILE.partial_$(date +%Y%m%d_%H%M%S).bak"
fi

mkdir -p "$OUT_DIR"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.

NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/fashion_mnist
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: $NANDI_DS|" "$CONFIG"
grep -n "dataset_root:" "$CONFIG" || true

"$PY" -u experiments/task_recovery_pilot/run_recon.py \
    --config "$CONFIG" \
    --n-windows 50 \
    --gain-grid 1.0 \
    --controller gain_search \
    --output-suffix w50 \
    --seed-start "$SEED" --seed-end "$SEED" \
    $EXTRA

echo "[task $ARR] done date=$(date -Iseconds)"

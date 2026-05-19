#!/bin/bash
# Phase 4 — MNIST recon partial-seed re-run (clem+reck × fab/weak/npr).
# Submit from: ~/scratch/tr_mnist_recon/
# 15 array tasks targeting the specific partial seeds that stopped at w=47/48.
#
# Mapping:
#   ARR 0  : clem-FAB seed=0
#   ARR 1  : clem-WEAK seed=0
#   ARR 2  : clem-WEAK seed=1
#   ARR 3  : clem-WEAK seed=2
#   ARR 4  : clem-WEAK seed=3
#   ARR 5  : clem-NPR seed=5
#   ARR 6  : reck-FAB seed=1
#   ARR 7  : reck-FAB seed=2
#   ARR 8  : reck-FAB seed=4
#   ARR 9  : reck-FAB seed=5
#   ARR 10 : reck-WEAK seed=2
#   ARR 11 : reck-WEAK seed=4
#   ARR 12 : reck-WEAK seed=10
#   ARR 13 : reck-NPR seed=1
#   ARR 14 : reck-NPR seed=8
#
# --time=16h (4× observed wallclock of 4h22m for typical recon seed).

#SBATCH --job-name=phase4_recon_mnist
#SBATCH --partition=nodes
#SBATCH --array=0-14%15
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

# Defaults
EXTRA_CLEM="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
EXTRA_RECK="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family meanfield"
OUT_CLEM_BASE="outputs/task_recovery_s23sidecar_mnist_recon"
OUT_RECK_BASE="outputs/task_recovery_reck_s23sidecar_mnist_recon"
CFG_CLEM_FAB=experiments/task_recovery_pilot/config_s23sidecar_mnist_recon_fab.yaml
CFG_CLEM_WEAK=experiments/task_recovery_pilot/config_s23sidecar_mnist_recon_weak.yaml
CFG_CLEM_NPR=experiments/task_recovery_pilot/config_s23sidecar_mnist_recon_noprior.yaml
CFG_RECK_FAB=experiments/task_recovery_pilot/config_reck_s23sidecar_mnist_recon_fab.yaml
CFG_RECK_WEAK=experiments/task_recovery_pilot/config_reck_s23sidecar_mnist_recon_weak.yaml
CFG_RECK_NPR=experiments/task_recovery_pilot/config_reck_s23sidecar_mnist_recon_noprior.yaml

case $ARR in
  0)  ARCH=clem; PRIOR=fab;     SEED=0;  CONFIG=$CFG_CLEM_FAB;  EXTRA="$EXTRA_CLEM"; OUT_DIR="$OUT_CLEM_BASE/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50";;
  1)  ARCH=clem; PRIOR=weak;    SEED=0;  CONFIG=$CFG_CLEM_WEAK; EXTRA="$EXTRA_CLEM"; OUT_DIR="$OUT_CLEM_BASE/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50";;
  2)  ARCH=clem; PRIOR=weak;    SEED=1;  CONFIG=$CFG_CLEM_WEAK; EXTRA="$EXTRA_CLEM"; OUT_DIR="$OUT_CLEM_BASE/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50";;
  3)  ARCH=clem; PRIOR=weak;    SEED=2;  CONFIG=$CFG_CLEM_WEAK; EXTRA="$EXTRA_CLEM"; OUT_DIR="$OUT_CLEM_BASE/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50";;
  4)  ARCH=clem; PRIOR=weak;    SEED=3;  CONFIG=$CFG_CLEM_WEAK; EXTRA="$EXTRA_CLEM"; OUT_DIR="$OUT_CLEM_BASE/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50";;
  5)  ARCH=clem; PRIOR=noprior; SEED=5;  CONFIG=$CFG_CLEM_NPR;  EXTRA="$EXTRA_CLEM"; OUT_DIR="$OUT_CLEM_BASE/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50";;
  6)  ARCH=reck; PRIOR=fab;     SEED=1;  CONFIG=$CFG_RECK_FAB;  EXTRA="$EXTRA_RECK"; OUT_DIR="$OUT_RECK_BASE/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50";;
  7)  ARCH=reck; PRIOR=fab;     SEED=2;  CONFIG=$CFG_RECK_FAB;  EXTRA="$EXTRA_RECK"; OUT_DIR="$OUT_RECK_BASE/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50";;
  8)  ARCH=reck; PRIOR=fab;     SEED=4;  CONFIG=$CFG_RECK_FAB;  EXTRA="$EXTRA_RECK"; OUT_DIR="$OUT_RECK_BASE/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50";;
  9)  ARCH=reck; PRIOR=fab;     SEED=5;  CONFIG=$CFG_RECK_FAB;  EXTRA="$EXTRA_RECK"; OUT_DIR="$OUT_RECK_BASE/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50";;
  10) ARCH=reck; PRIOR=weak;    SEED=2;  CONFIG=$CFG_RECK_WEAK; EXTRA="$EXTRA_RECK"; OUT_DIR="$OUT_RECK_BASE/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50";;
  11) ARCH=reck; PRIOR=weak;    SEED=4;  CONFIG=$CFG_RECK_WEAK; EXTRA="$EXTRA_RECK"; OUT_DIR="$OUT_RECK_BASE/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50";;
  12) ARCH=reck; PRIOR=weak;    SEED=10; CONFIG=$CFG_RECK_WEAK; EXTRA="$EXTRA_RECK"; OUT_DIR="$OUT_RECK_BASE/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50";;
  13) ARCH=reck; PRIOR=noprior; SEED=1;  CONFIG=$CFG_RECK_NPR;  EXTRA="$EXTRA_RECK"; OUT_DIR="$OUT_RECK_BASE/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50";;
  14) ARCH=reck; PRIOR=noprior; SEED=8;  CONFIG=$CFG_RECK_NPR;  EXTRA="$EXTRA_RECK"; OUT_DIR="$OUT_RECK_BASE/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50";;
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

NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/mnist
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

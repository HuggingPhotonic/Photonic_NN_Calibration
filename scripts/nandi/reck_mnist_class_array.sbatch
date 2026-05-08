#!/bin/bash
# Reck MNIST classification 3-arm ablation: fills the last missing cell of
# §2.3 figure (Reck × class × MNIST). Mirror of the Reck Fashion class
# array but with dataset=mnist + Reck MNIST classifier checkpoint.
#
# Layout (36 tasks, 3 priors × 12 seeds):
#   ARR  0-11 : fab     seeds 0..11
#   ARR 12-23 : weak    seeds 0..11
#   ARR 24-35 : noprior seeds 0..11

#SBATCH --job-name=tr_reck_mnist_class
#SBATCH --partition=nodes
#SBATCH --array=0-35%40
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

# Layout decode
if   [[ $ARR -lt 12 ]]; then
  PRIOR=fab;     SEED=$ARR
  CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_mnist_fab.yaml
elif [[ $ARR -lt 24 ]]; then
  PRIOR=weak;    SEED=$((ARR - 12))
  CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_mnist_weak.yaml
else
  PRIOR=noprior; SEED=$((ARR - 24))
  CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_mnist_noprior.yaml
fi

# Reck refuses blockdiag — meanfield VI matches the Fashion ablation arm.
EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family meanfield"
OUT_DIR="outputs/task_recovery_reck_s23sidecar_mnist/$PRIOR/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] arch=reck kind=class dataset=mnist prior=$PRIOR seed=$SEED"
echo "[task $ARR] expected output: $OUT_FILE"
echo "[task $ARR] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"

# Resume guard — complete seed JSON has 50 records.
if [[ -f "$OUT_FILE" ]] && "$PY" -c "
import json, sys
d = json.load(open('$OUT_FILE'))
ok = isinstance(d, list) and len(d) >= 50
sys.exit(0 if ok else 1)
" >/dev/null 2>&1; then
  echo "[task $ARR] already complete — skipping"
  exit 0
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.

NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/mnist
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: $NANDI_DS|" "$CONFIG"
grep -n "dataset_root:" "$CONFIG" || true

"$PY" -u experiments/task_recovery_pilot/run.py \
    --config "$CONFIG" \
    --n-windows 50 \
    --gain-grid 1.0 \
    --controller gain_search \
    --output-suffix w50 \
    --seed-start "$SEED" --seed-end "$SEED" \
    $EXTRA

echo "[task $ARR] done date=$(date -Iseconds)"

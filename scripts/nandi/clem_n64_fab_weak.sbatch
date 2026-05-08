#!/bin/bash
# Clements 64-mode Fashion-MNIST FAB-vs-Weak calibration sweep.
# §2.4 N-scaling extension; depends on outputs/clem_n64_fashion/classifier.pt
# from clem_n64_pretrain.sbatch.
#
# Layout: 2 priors (fab / weak) × 8 seeds = 16 array tasks.
# NoPrior is omitted (already timed out at N=25 36h budget; expected to
# blow past 48h at N=64). The N-scaling claim only requires FAB and Weak.
# Standard drift σ_θ_step=0.020 rad/window, P=500 probes, 50 windows.
#
# Wall budget: 48h per task. N=64 forward cost is ~6.5× N=25 (where FAB
# took ~7h/seed); FAB at N=64 estimated ~16h/seed wall. 3× safety margin.

#SBATCH --job-name=clem_n64_fab_weak
#SBATCH --partition=nodes
#SBATCH --array=0-15%16
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
PRIOR_IDX=$((ARR / 8))
SEED=$((ARR % 8))

case $PRIOR_IDX in
  0) PRIOR=fab;  SRC_CFG=experiments/task_recovery_pilot/config_n64_fashion_fab.yaml ;;
  1) PRIOR=weak; SRC_CFG=experiments/task_recovery_pilot/config_n64_fashion_weak.yaml ;;
  *) echo "bad PRIOR_IDX=$PRIOR_IDX"; exit 2 ;;
esac

DST_CFG="/tmp/clem_n64_${ARR}_${PRIOR}.yaml"
cp "$SRC_CFG" "$DST_CFG"
NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/fashion_mnist
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: ${NANDI_DS}|" "$DST_CFG"
grep -nE "n_modes|pretrain_output|output_dir|dataset_root" "$DST_CFG" || true

EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
OUT_DIR="outputs/clem_n64_fashion_s23/${PRIOR}/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] N=64 prior=$PRIOR seed=$SEED partition=nodes"
echo "[task $ARR] expected output: $OUT_FILE"

# Verify pretrain checkpoint exists before starting
if [[ ! -f outputs/clem_n64_fashion/classifier.pt ]]; then
  echo "[task $ARR] FATAL: pretrain checkpoint missing"
  echo "[task $ARR]        run clem_n64_pretrain.sbatch first"
  exit 1
fi

# Resume guard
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

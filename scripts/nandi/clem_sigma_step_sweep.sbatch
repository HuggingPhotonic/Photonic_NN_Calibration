#!/bin/bash
# Clements 16-mode classification (Fashion-MNIST) — σ_step regime sweep:
# fix probe-pool P=500, vary drift step σ_θ_step ∈ {0.005, 0.01, 0.02, 0.04, 0.08},
# 3 priors (fab/weak/no_prior) × 8 seeds = 120 tasks. The other axis of the
# regime hypothesis: more drift severity → bigger Λ_lik / Λ_prior tension →
# bigger or smaller FAB-Weak gap?
#
# Layout (120 tasks, 5 σ × 3 priors × 8 seeds):
#   ARR // 24 = sigma-index (0..4)
#   (ARR % 24) // 8 = prior-index (0..2)
#   ARR % 8 = seed (0..7)

#SBATCH --job-name=clem_sigma_sweep
#SBATCH --partition=nodes
#SBATCH --array=0-119%50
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
SIG_IDX=$((ARR / 24))
WITHIN_SIG=$((ARR % 24))
PRIOR_IDX=$((WITHIN_SIG / 8))
SEED=$((ARR % 8))

case $SIG_IDX in
  0) SIG_THETA=0.005; SIG_PHI=0.025; TAG="sig005" ;;
  1) SIG_THETA=0.010; SIG_PHI=0.050; TAG="sig010" ;;
  2) SIG_THETA=0.020; SIG_PHI=0.100; TAG="sig020" ;;
  3) SIG_THETA=0.040; SIG_PHI=0.200; TAG="sig040" ;;
  4) SIG_THETA=0.080; SIG_PHI=0.400; TAG="sig080" ;;
  *) echo "bad SIG_IDX=$SIG_IDX"; exit 2 ;;
esac

case $PRIOR_IDX in
  0) PRIOR=fab;     SRC_CFG=experiments/task_recovery_pilot/config_s23sidecar_fashion_fab.yaml ;;
  1) PRIOR=weak;    SRC_CFG=experiments/task_recovery_pilot/config_s23sidecar_fashion_weak.yaml ;;
  2) PRIOR=noprior; SRC_CFG=experiments/task_recovery_pilot/config_s23sidecar_fashion_noprior.yaml ;;
  *) echo "bad PRIOR_IDX=$PRIOR_IDX"; exit 2 ;;
esac

# Make a per-task cfg copy and patch the σ values.
DST_CFG="/tmp/clem_sigma_sweep_${ARR}_${TAG}_${PRIOR}.yaml"
cp "$SRC_CFG" "$DST_CFG"
sed -i "s|theta_step_std_rad: 0.02|theta_step_std_rad: ${SIG_THETA}|" "$DST_CFG"
sed -i "s|phi_step_std_rad:   0.10|phi_step_std_rad:   ${SIG_PHI}|" "$DST_CFG"
NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/fashion_mnist
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: ${NANDI_DS}|" "$DST_CFG"
# Patch output_dir for the new sweep tree
sed -i "s|outputs/task_recovery_s23sidecar_fashion/|outputs/clem_sigma_sweep/${TAG}/|" "$DST_CFG"
grep -nE "output_dir|theta_step|phi_step" "$DST_CFG" || true

EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
OUT_DIR="outputs/clem_sigma_sweep/${TAG}/${PRIOR}/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] σ_θ=$SIG_THETA σ_φ=$SIG_PHI prior=$PRIOR seed=$SEED"
echo "[task $ARR] expected output: $OUT_FILE"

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

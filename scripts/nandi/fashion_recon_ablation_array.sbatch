#!/bin/bash
# Fashion-MNIST §2.3 reconstruction-task ablation array.
#
# Purpose: replicate the §2.3 FAB-prior-vs-NO_PRIOR cells on the
# pixel-reconstruction task (MSE loss; RMSE/PSNR/SSIM metrics). The
# physics/mesh/drift/prior/probes pipeline is identical to the
# classification array (`fashion_ablation_array.sbatch`); only the
# pretrained head + loss + evaluator differ — run_recon.py swaps those
# in via a thin shim.
#
# Layout (48 tasks, 2 arch × 2 priors × 12 seeds):
#   ARR  0-11 : Clem  FAB        seeds 0..11
#   ARR 12-23 : Clem  NO_PRIOR   seeds 0..11
#   ARR 24-35 : Reck  FAB        seeds 0..11
#   ARR 36-47 : Reck  NO_PRIOR   seeds 0..11
#
# Output suffixes:
#   outputs/task_recovery_s23sidecar_fashion_recon/<prior>/gaingrid_1p0/
#       vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50/seed_NNN.json
#   outputs/task_recovery_reck_s23sidecar_fashion_recon/<prior>/gaingrid_1p0/
#       adapt_probes_P500_sel-greedy/w50/seed_NNN.json
#
# Concurrency %40 → 40 tasks parallel on nodes partition (320 cores at
# 8 cpus/task). Timing: expected ~2h per seed (same as classification).
# TimeLimit 8h per Aston safety rule.

#SBATCH --job-name=tr_fashion_recon
#SBATCH --partition=nodes
#SBATCH --array=0-47%40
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
if [[ $ARR -lt 12 ]]; then
  ARCH=clem;  PRIOR=fab;     SEED=$ARR
  CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fashion_recon_fab.yaml
elif [[ $ARR -lt 24 ]]; then
  ARCH=clem;  PRIOR=noprior; SEED=$((ARR - 12))
  CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fashion_recon_noprior.yaml
elif [[ $ARR -lt 36 ]]; then
  ARCH=reck;  PRIOR=fab;     SEED=$((ARR - 24))
  CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_fashion_recon_fab.yaml
else
  ARCH=reck;  PRIOR=noprior; SEED=$((ARR - 36))
  CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_fashion_recon_noprior.yaml
fi

# Per-arch composite arm flags (same recipe as classification ablation).
if [[ "$ARCH" == "clem" ]]; then
  EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
  OUT_DIR="outputs/task_recovery_s23sidecar_fashion_recon/$PRIOR/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
else
  # Reck composite = meanfield VI (ReckCalibrator refuses blockdiag).
  EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family meanfield"
  OUT_DIR="outputs/task_recovery_reck_s23sidecar_fashion_recon/$PRIOR/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
fi

OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] arch=$ARCH prior=$PRIOR seed=$SEED"
echo "[task $ARR] expected output: $OUT_FILE"
echo "[task $ARR] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"

# Resume guard — a complete seed JSON has 50 records and will have
# rmse_cal in every record (post-processing ran).
if [[ -f "$OUT_FILE" ]] && "$PY" -c "
import json, sys
d = json.load(open('$OUT_FILE'))
ok = isinstance(d, list) and len(d) >= 50 and all('rmse_cal' in r for r in d)
sys.exit(0 if ok else 1)
" >/dev/null 2>&1; then
  echo "[task $ARR] already complete (>=50 records, rmse_cal present) — skipping"
  exit 0
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.

# Swap local Mac dataset_root to Nandi remote path (configs are authored
# with local path for laptop smoke tests; Nandi is the only place the full
# array runs).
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

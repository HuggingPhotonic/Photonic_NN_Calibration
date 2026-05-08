#!/bin/bash
# Weak-prior 6-cell ablation: fills the missing arm of §2.3 figure so
# every (Clem/Reck × class/recon × Fashion/MNIST) cell has the canonical
# 3-arm prior comparison fab / weak / no_prior.
#
# Layout (72 tasks, 6 cells × 12 seeds):
#   ARR  0-11 : Clem  class  fashion   seeds 0..11
#   ARR 12-23 : Clem  recon  fashion   seeds 0..11
#   ARR 24-35 : Clem  recon  mnist     seeds 0..11
#   ARR 36-47 : Reck  class  fashion   seeds 0..11
#   ARR 48-59 : Reck  recon  fashion   seeds 0..11
#   ARR 60-71 : Reck  recon  mnist     seeds 0..11
#
# Output suffixes mirror the existing fab/no_prior runs:
#   outputs/task_recovery_<clem|reck>_s23sidecar_<dataset><_recon?>/weak/
#       gaingrid_1p0/[vifamily_blockdiag/]adapt_probes_P500_sel-greedy/w50/seed_NNN.json

#SBATCH --job-name=tr_weak_abl
#SBATCH --partition=nodes
#SBATCH --array=0-71%40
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

# Layout decode → ARCH / TASK_KIND / DATASET / CONFIG / RUNNER / OUT_DIR / EXTRA
if   [[ $ARR -lt 12 ]]; then
  ARCH=clem; KIND=class; DATASET=fashion; SEED=$ARR
  CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fashion_weak.yaml
  RUNNER=experiments/task_recovery_pilot/run.py
  EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
  OUT_DIR="outputs/task_recovery_s23sidecar_fashion/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
elif [[ $ARR -lt 24 ]]; then
  ARCH=clem; KIND=recon; DATASET=fashion; SEED=$((ARR - 12))
  CONFIG=experiments/task_recovery_pilot/config_s23sidecar_fashion_recon_weak.yaml
  RUNNER=experiments/task_recovery_pilot/run_recon.py
  EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
  OUT_DIR="outputs/task_recovery_s23sidecar_fashion_recon/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
elif [[ $ARR -lt 36 ]]; then
  ARCH=clem; KIND=recon; DATASET=mnist;   SEED=$((ARR - 24))
  CONFIG=experiments/task_recovery_pilot/config_s23sidecar_mnist_recon_weak.yaml
  RUNNER=experiments/task_recovery_pilot/run_recon.py
  EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family blockdiag"
  OUT_DIR="outputs/task_recovery_s23sidecar_mnist_recon/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
elif [[ $ARR -lt 48 ]]; then
  ARCH=reck; KIND=class; DATASET=fashion; SEED=$((ARR - 36))
  CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_fashion_weak.yaml
  RUNNER=experiments/task_recovery_pilot/run.py
  # Reck refuses blockdiag; use meanfield (matches existing reck FAB arm).
  EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family meanfield"
  OUT_DIR="outputs/task_recovery_reck_s23sidecar_fashion/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
elif [[ $ARR -lt 60 ]]; then
  ARCH=reck; KIND=recon; DATASET=fashion; SEED=$((ARR - 48))
  CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_fashion_recon_weak.yaml
  RUNNER=experiments/task_recovery_pilot/run_recon.py
  EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family meanfield"
  OUT_DIR="outputs/task_recovery_reck_s23sidecar_fashion_recon/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
else
  ARCH=reck; KIND=recon; DATASET=mnist;   SEED=$((ARR - 60))
  CONFIG=experiments/task_recovery_pilot/config_reck_s23sidecar_mnist_recon_weak.yaml
  RUNNER=experiments/task_recovery_pilot/run_recon.py
  EXTRA="--adaptive-probes --probe-pool-size 500 --probe-selector greedy --vi-family meanfield"
  OUT_DIR="outputs/task_recovery_reck_s23sidecar_mnist_recon/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
fi

OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] arch=$ARCH kind=$KIND dataset=$DATASET seed=$SEED"
echo "[task $ARR] expected output: $OUT_FILE"
echo "[task $ARR] node=$(hostname) cpus=$SLURM_CPUS_PER_TASK date=$(date -Iseconds)"

# Resume guard — a complete seed JSON has 50 records. For recon we further
# require psnr_cal in every record (post-processing ran).
RESUME_GUARD_OK=0
if [[ -f "$OUT_FILE" ]]; then
  if [[ "$KIND" == "recon" ]]; then
    if "$PY" -c "
import json, sys
d = json.load(open('$OUT_FILE'))
ok = isinstance(d, list) and len(d) >= 50 and all('rmse_cal' in r for r in d)
sys.exit(0 if ok else 1)
" >/dev/null 2>&1; then RESUME_GUARD_OK=1; fi
  else
    if "$PY" -c "
import json, sys
d = json.load(open('$OUT_FILE'))
ok = isinstance(d, list) and len(d) >= 50
sys.exit(0 if ok else 1)
" >/dev/null 2>&1; then RESUME_GUARD_OK=1; fi
  fi
fi
if [[ "$RESUME_GUARD_OK" == "1" ]]; then
  echo "[task $ARR] already complete — skipping"
  exit 0
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.

# Swap local Mac dataset_root to Nandi remote path (configs are authored
# with local path; Nandi is the only place the full array runs).
if [[ "$DATASET" == "mnist" ]]; then
  NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/mnist
else
  NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/fashion_mnist
fi
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: $NANDI_DS|" "$CONFIG"
grep -n "dataset_root:" "$CONFIG" || true

"$PY" -u "$RUNNER" \
    --config "$CONFIG" \
    --n-windows 50 \
    --gain-grid 1.0 \
    --controller gain_search \
    --output-suffix w50 \
    --seed-start "$SEED" --seed-end "$SEED" \
    $EXTRA

echo "[task $ARR] done date=$(date -Iseconds)"

#!/bin/bash
# Smoke: 1 seed × M1_fab_scale on Nandi. Verifies env, paths, recon ckpt.

#SBATCH --job-name=mrr_recon_smoke
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

echo "[smoke] node=$(hostname) date=$(date -Iseconds) cpus=$SLURM_CPUS_PER_TASK"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

"$PY" --version
"$PY" -u -c "import torch, numpy, scipy, yaml, h5py; print('imports ok')"
"$PY" -u -c "from src.tasks.mnist_reconstruction import HybridSignedMRRReconstructor, evaluate_reconstruction; print('recon imports ok')"

CFG="experiments/mrr_pilot/nandi_recon_abl/M1_fab_scale.yaml"
OUT_DIR="outputs/mrr_recon_abl_smoke"
mkdir -p "$OUT_DIR"

# Override output_dir so smoke doesn't pollute the array dir
TMP_CFG="${OUT_DIR}/cfg.yaml"
sed "s|outputs/mrr_recon_abl/M1_fab_scale|${OUT_DIR}|g" "$CFG" > "$TMP_CFG"

"$PY" -u -m experiments.mrr_pilot.run_recon \
  --config "$TMP_CFG" \
  --seed-start 0 --seed-end 1

echo "[smoke] done date=$(date -Iseconds)"
ls -la "$OUT_DIR"

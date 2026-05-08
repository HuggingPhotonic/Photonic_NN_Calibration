#!/bin/bash
# Smoke test: 1 seed × C2 (PHY w=30 σ=0.05). Verifies env, paths, classifier load.

#SBATCH --job-name=mrr_abl_smoke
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

# Tell BLAS to use all allocated CPUs (default in some installs is 1).
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

"$PY" --version
"$PY" -u -c "import torch; print('torch threads:', torch.get_num_threads()); torch.set_num_threads($SLURM_CPUS_PER_TASK); print('torch threads (after set):', torch.get_num_threads())"
"$PY" -u -c "import torch, numpy, scipy, yaml, h5py; print('imports ok')"

CFG="experiments/mrr_pilot/nandi_abl/C2_phy_w30_s050.yaml"
OUT_DIR="outputs/mrr_nandi_abl_smoke"
mkdir -p "$OUT_DIR"

# Override output_dir via a temp config so we don't pollute the main array dir
TMP_CFG="${OUT_DIR}/cfg.yaml"
sed "s|outputs/mrr_nandi_abl/C2_phy_w30_s050|${OUT_DIR}|g" "$CFG" > "$TMP_CFG"

"$PY" -u -m experiments.mrr_pilot.run \
  --config "$TMP_CFG" \
  --seed-start 0 --seed-end 1

echo "[smoke] done date=$(date -Iseconds)"
ls -la "$OUT_DIR"

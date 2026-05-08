#!/bin/bash
# Pretrain Clements 64-mode (8×8 DCT-2D) Fashion-MNIST classifier.
# §2.4 N-scaling extension to support the §3.4 "scale-up: a posterior-
# approximation problem, not an engineering one" Discussion claim with an
# actual N=64 data point.
#
# Param count: N(N-1) = 4032 splitting angles + 4032 external phases = 8064
# total photonic parameters. Pretrain forward cost ~6.5× N=25 (forward is
# O(N²)), so 600 epochs at lr=3e-3 ≈ 8-12h on cpu. Wall budget 24h is 2-3×
# safety margin.

#SBATCH --job-name=clem_n64_pretrain
#SBATCH --partition=nodes
#SBATCH --array=0
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

SRC_CFG=experiments/task_recovery_pilot/config_n64_fashion_fab.yaml
DST_CFG=/tmp/clem_n64_pretrain.yaml
cp "$SRC_CFG" "$DST_CFG"

# Patch dataset path for Nandi
NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/fashion_mnist
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: ${NANDI_DS}|" "$DST_CFG"

OUT_PATH="outputs/clem_n64_fashion/classifier.pt"

# Resume guard — if pretrain already done, skip
if [[ -f "$OUT_PATH" ]]; then
  echo "[pretrain] $OUT_PATH already exists — skipping"
  exit 0
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.

echo "[pretrain] starting Clements N=64 Fashion-MNIST pretrain"
echo "[pretrain] expected output: $OUT_PATH"

# Use pretrain_hybrid.py (matches existing N=25 Fashion classifier
# pretrain path). pretrain_pure.py omits dataset_kind plumbing and defaults
# to MNIST, which fails on Fashion-MNIST datasets layout.
"$PY" -u experiments/task_recovery_pilot/pretrain_hybrid.py \
    --config "$DST_CFG"

rm -f "$DST_CFG"
echo "[pretrain] done date=$(date -Iseconds)"
ls -la "$OUT_PATH" || echo "[pretrain] WARNING: output not found"

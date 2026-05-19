#!/bin/bash
# Sprint2 MNIST LUT-bias re-run of noprior/seed_002 (was 44/50 windows).
# Writes to existing dir: outputs/clem_mnist_mm_v3_32226/lut_bias_2sigma/noprior/

#SBATCH --job-name=sp2_mnist_lutb_s2
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1

SEED=2
OUT_ROOT="outputs/clem_mnist_mm_v3_32226/lut_bias_2sigma/noprior"
OUT_FILE="${OUT_ROOT}/seed_$(printf '%03d' "$SEED").json"

echo "[$(date)] sprint2 MNIST LUT-bias re-run noprior/seed_002 (existing was 44/50)"
echo "[$(date)] node=$(hostname) out=$OUT_FILE"

mkdir -p "$OUT_ROOT"
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.

# Build per-task config (same as sweep_mnist_v3.sbatch logic, no_prior arm).
NANDI_DATA=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/mnist
PRETRAIN_CKPT=/users/fengf1/projects/clean_methodology/outputs/task_recovery_hybrid_dr/classifier.pt
CANONICAL=experiments/task_recovery_pilot/config_s23sidecar_fab.yaml
TMP_CFG="/users/fengf1/projects/clean_methodology/configs_sp2_lutb_s2_${SLURM_JOB_ID}.yaml"
cp "$CANONICAL" "$TMP_CFG"
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: $NANDI_DATA|" "$TMP_CFG"
sed -i "s|output_dir:.*|output_dir: $OUT_ROOT|" "$TMP_CFG"
sed -i "s|pretrain_output:.*|pretrain_output: $PRETRAIN_CKPT|" "$TMP_CFG"
sed -i "s|mode: fabrication_scale|mode: no_prior|" "$TMP_CFG"

"$PY" -u experiments/task_recovery_pilot/run.py \
    --config "$TMP_CFG" \
    --n-windows 50 \
    --gain-grid 1.0 \
    --controller gain_search \
    --output-suffix w50 \
    --seed-start "$SEED" --seed-end "$SEED" \
    --adaptive-probes --probe-pool-size 500 --probe-selector greedy \
    --vi-family blockdiag \
    --deployment-lut-bias 2.0

rm -f "$TMP_CFG"
echo "[$(date)] done"

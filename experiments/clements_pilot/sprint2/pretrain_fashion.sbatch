#!/bin/bash
# Sprint 2 — Track 2: pretrain Fashion-MNIST classifier on Nandi.
# Required before sweep_fashion_mismatch.sh can run.

#SBATCH --job-name=clem-fashion-pretrain
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --exclude=node002,node003,node005
#SBATCH --requeue
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

echo "[$(date)] starting Fashion classifier pretrain on $(hostname)"
export PYTHONPATH=/users/fengf1/projects/clean_methodology:${PYTHONPATH:-}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

$PY -u experiments/task_recovery_pilot/pretrain_hybrid.py \
  --config /users/fengf1/projects/clean_methodology/configs_sprint2_fashion_pretrain.yaml

echo "[$(date)] pretrain complete"
ls -la /users/fengf1/projects/clean_methodology/outputs/task_recovery_fashion_hybrid_dr/classifier.pt

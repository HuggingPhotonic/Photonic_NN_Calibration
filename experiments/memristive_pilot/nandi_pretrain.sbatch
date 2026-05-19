#!/bin/bash
#SBATCH --job-name=mem_pretrain
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-mem_pretrain-%j.out

set -euo pipefail
PROJ=/users/fengf1/projects/photonic_neural_network_deployment_reliability
PYBIN=$PROJ/.conda/pnn311/bin/python
cd "$PROJ"
export MNIST_ROOT="$PROJ/data"

CKPT="$PROJ/outputs/pcm_sweep_2026-05-12/W_ref.pt"
mkdir -p "$(dirname "$CKPT")"

echo "=== pretrain start $(date) on $(hostname) ==="
# Run a 1-window 1-seed config purely to pretrain and save the checkpoint.
$PYBIN experiments/memristive_pilot/run_demo.py \
    --n_windows 1 --n_seeds 1 --K 16 --n_hidden 16 --epochs 5 \
    --drift_scale 3.0 --prog_noise_scale 5.0 --read_noise_scale 2.0 \
    --pretrain_seed 42 --device cpu \
    --save_ckpt "$CKPT" \
    --out "$PROJ/outputs/pcm_sweep_2026-05-12/pretrain_throwaway"

echo "=== pretrain done $(date); checkpoint at $CKPT ==="
ls -la "$CKPT"

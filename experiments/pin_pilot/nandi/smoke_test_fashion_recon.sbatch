#!/bin/bash
# Nandi env pre-flight for the FashionMNIST RECON pipeline:
# 5-window × 1-seed transient composite. <30 min on 2 CPUs.
# Use this to verify env/paths before launching the 15-task recon array.
#
#   sbatch experiments/pin_pilot/nandi/smoke_test_fashion_recon.sbatch

#SBATCH --job-name=pin_recon_smoke
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out
#SBATCH --error=logs/%x.%j.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

export PIN_FASHION_ROOT="$PWD/_remote_data/data_fashion/FashionMNIST/raw"
export PIN_RECON_CKPT_PATH="$PWD/_remote_data/ckpt_4_fashion_recon/fashion_mnist4_recon_best.pt"
export PIN_PAPER_ROOT="$PWD/_remote_data"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

echo "[smoke] node=$(hostname) date=$(date -Iseconds)"
echo "[smoke] python=$("$PY" --version)"
echo "[smoke] torch=$("$PY" -c 'import torch; print(torch.__version__)')"

OUT_DIR="outputs/smoke_fashion_recon/seed_000"
mkdir -p "$OUT_DIR"

"$PY" -u -m experiments.pin_pilot.smoke_10w_recon \
    --output-dir "$OUT_DIR" \
    --dataset fashion_mnist \
    --regime transient \
    --n-windows 5 \
    --n-seeds 1 \
    --prior-mode fab \
    --enable-composite \
    --probe-n 64 \
    --probe-sigma 1e-2 \
    --label-sigma 0.1 \
    --val-n 1024 \
    --vi-max-steps 2000 \
    --vi-nmc 4 \
    --init-log-std -3.5

echo "[smoke] done $(date -Iseconds)"
ls -la "$OUT_DIR"

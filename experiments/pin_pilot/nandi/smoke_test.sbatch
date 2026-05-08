#!/bin/bash
# Nandi env smoke: 5-window × 1-seed transient composite.
# Runs in <30 min on 2 CPUs. Use this to verify env/paths before
# launching the 20-task array.
#
#   sbatch experiments/pin_pilot/nandi/smoke_test.sbatch

#SBATCH --job-name=pin_numhard_smoke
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

export PIN_PAPER_ROOT="$PWD/_remote_data"
export PIN_MNIST_ROOT="$PWD/_remote_data/data_mnist/MNIST/raw"
export PIN_CKPT_PATH="$PWD/_remote_data/ckpt_4/2_nl_layer.pt"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

echo "[smoke] node=$(hostname) date=$(date -Iseconds)"
echo "[smoke] python=$("$PY" --version)"
echo "[smoke] torch=$("$PY" -c 'import torch; print(torch.__version__)')"

OUT_DIR="outputs/smoke/seed_000"
mkdir -p "$OUT_DIR"

"$PY" -u -m experiments.pin_pilot.smoke_10w_cal \
    --output-dir "$OUT_DIR" \
    --regime transient \
    --n-windows 5 \
    --n-seeds 1 \
    --prior-mode fab \
    --enable-composite \
    --probe-n 64 \
    --probe-sigma 1e-2 \
    --val-n 1024 \
    --vi-max-steps 2000 \
    --vi-nmc 4 \
    --init-log-std -3.5

echo "[smoke] done $(date -Iseconds)"
ls -la "$OUT_DIR"

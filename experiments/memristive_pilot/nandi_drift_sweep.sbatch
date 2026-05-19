#!/bin/bash
#SBATCH --job-name=mem_drift_sweep
#SBATCH --partition=nodes
#SBATCH --array=0-5
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-mem_drift_sweep-%A_%a.out

set -euo pipefail
PROJ=/users/fengf1/projects/photonic_neural_network_deployment_reliability
PYBIN=$PROJ/.conda/pnn311/bin/python
cd "$PROJ"
export MNIST_ROOT="$PROJ/data"

# Drift-scale envelope sweep. Vary only `drift_scale`; hold prog/read constant
# at the published 5x/2x stress regime so the new sweep replaces the existing
# 3x point on the same prog/read baseline.
DRIFT_SCALES=(1.0 2.0 3.0 5.0 7.0 10.0)
DS=${DRIFT_SCALES[$SLURM_ARRAY_TASK_ID]}

CKPT="$PROJ/outputs/pcm_sweep_2026-05-12/W_ref.pt"
OUT="$PROJ/outputs/pcm_sweep_2026-05-12/drift_${DS}x"

echo "=== task $SLURM_ARRAY_TASK_ID drift=${DS}x start $(date) on $(hostname) ==="
$PYBIN experiments/memristive_pilot/run_demo.py \
    --n_windows 50 --n_seeds 8 --K 64 --n_hidden 16 \
    --drift_scale "$DS" --prog_noise_scale 5.0 --read_noise_scale 2.0 \
    --device cpu \
    --pretrained_ckpt "$CKPT" \
    --out "$OUT"

echo "=== task $SLURM_ARRAY_TASK_ID done $(date) ==="
ls -la "$OUT/trajectories.json"

#!/bin/bash
#SBATCH --job-name=mem_smoke
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-mem_smoke-%j.out

set -euo pipefail
echo "=== smoke start $(date) on $(hostname) ==="

PROJ=/users/fengf1/projects/photonic_neural_network_deployment_reliability
PYBIN=$PROJ/.conda/pnn311/bin/python
cd "$PROJ"

export MNIST_ROOT="$PROJ/data"

CKPT="$PROJ/outputs/mem_smoke_ckpt.pt"
SMOKE_A="$PROJ/outputs/mem_smoke_save"
SMOKE_B="$PROJ/outputs/mem_smoke_load"

# --- Step A: pretrain + save ckpt, tiny run -----------------------------
echo "--- A: pretrain + save_ckpt ---"
$PYBIN experiments/memristive_pilot/run_demo.py \
    --n_windows 3 --n_seeds 2 --K 16 --n_hidden 16 --epochs 1 \
    --drift_scale 3.0 --prog_noise_scale 5.0 --read_noise_scale 2.0 \
    --pretrain_seed 42 --device cpu \
    --save_ckpt "$CKPT" \
    --out "$SMOKE_A"

# --- Step B: load ckpt, same config -------------------------------------
echo "--- B: load_ckpt (no pretrain) ---"
$PYBIN experiments/memristive_pilot/run_demo.py \
    --n_windows 3 --n_seeds 2 --K 16 --n_hidden 16 \
    --drift_scale 3.0 --prog_noise_scale 5.0 --read_noise_scale 2.0 \
    --device cpu \
    --pretrained_ckpt "$CKPT" \
    --out "$SMOKE_B"

# --- compare digital_acc ------------------------------------------------
echo "--- verify digital_acc match ---"
$PYBIN -c "
import json
a = json.load(open('$SMOKE_A/trajectories.json'))['config']['digital_acc']
b = json.load(open('$SMOKE_B/trajectories.json'))['config']['digital_acc']
print(f'A (with pretrain + save):   digital_acc = {a}')
print(f'B (load_ckpt, no pretrain): digital_acc = {b}')
assert abs(a - b) < 1e-6, f'CHECKPOINT FAITHFULNESS FAILED: A={a} B={b}'
print('OK: checkpoint roundtrip is bit-faithful')
"
echo "=== smoke done $(date) ==="

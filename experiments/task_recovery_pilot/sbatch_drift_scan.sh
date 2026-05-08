#!/bin/bash
#SBATCH --job-name=driftscan
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=1:30:00
#SBATCH --array=0-5
#SBATCH --output=outputs/_logs/drift_%a.log
#SBATCH --error=outputs/_logs/drift_%a.err

set -euo pipefail
cd ~/projects/clean_methodology

# Array 0-2 : low-drift anchor-46, seeds 0..2
# Array 3-5 : high-drift anchor-46, seeds 0..2
IDX=${SLURM_ARRAY_TASK_ID}
if [ "$IDX" -lt 3 ]; then
    CFG=experiments/task_recovery_pilot/config_clements_mnist_drift_low.yaml
    SEED=$IDX
else
    CFG=experiments/task_recovery_pilot/config_clements_mnist_drift_high.yaml
    SEED=$((IDX - 3))
fi

echo "[sbatch] drift array=$IDX cfg=$CFG seed=$SEED host=$(hostname)"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader || true

PYBIN=~/projects/photonic_neural_network_deployment_reliability/.conda/pnn311/bin/python
PYTHONUNBUFFERED=1 $PYBIN -u -m experiments.task_recovery_pilot.run \
    --config "$CFG" --seed-start $SEED --seed-end $SEED
echo "[sbatch] done drift array=$IDX"

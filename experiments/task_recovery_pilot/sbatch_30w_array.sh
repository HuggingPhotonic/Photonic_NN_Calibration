#!/bin/bash
#SBATCH --job-name=clean30w
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --array=0-9
#SBATCH --output=outputs/_logs/30w_%a.log
#SBATCH --error=outputs/_logs/30w_%a.err

set -euo pipefail
cd ~/projects/clean_methodology

# Array index 0-4 : anchor-46 seeds 0-4
# Array index 5-9 : identity   seeds 0-4
IDX=${SLURM_ARRAY_TASK_ID}
if [ "$IDX" -lt 5 ]; then
    CFG=experiments/task_recovery_pilot/config_clements_mnist_30w_anchor46.yaml
    SEED=$IDX
else
    CFG=experiments/task_recovery_pilot/config_clements_mnist_30w_identity.yaml
    SEED=$((IDX - 5))
fi

echo "[sbatch] array=$IDX cfg=$CFG seed=$SEED host=$(hostname)"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader || true

PYBIN=~/projects/photonic_neural_network_deployment_reliability/.conda/pnn311/bin/python
PYTHONUNBUFFERED=1 $PYBIN -u -m experiments.task_recovery_pilot.run \
    --config "$CFG" --seed-start $SEED --seed-end $SEED
echo "[sbatch] done array=$IDX"

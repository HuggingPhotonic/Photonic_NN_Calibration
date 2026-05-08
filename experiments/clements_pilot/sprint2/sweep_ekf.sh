#!/bin/bash
# Sprint 2 — Vanilla EKF baseline matrix.
#
# Two cells: EKF-MM (moment-matched isotropic) and EKF-NO (weakly informative).
# Same drift seeds + same probe budget as the canonical FAB run on
# 16-mode Clements Fashion-MNIST. Paired comparison against the existing
# FAB results yields the "FAB on top of state-space inference" ablation.

#SBATCH --job-name=clem-ekf
#SBATCH --partition=nodes
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=24
#SBATCH --time=8:00:00
#SBATCH --output=outputs/clem_ekf_%j.log

set -euo pipefail

ROOT="${ROOT:-$(pwd)}"
cd "$ROOT"

ENV_NAME="${ENV_NAME:-pnn311}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"

CONFIG="${CONFIG:-experiments/clements_pilot/config.yaml}"
DRIVER="experiments/clements_pilot/sprint2/run_vanilla_ekf.py"
OUT_ROOT="outputs/clem_ekf_$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT_ROOT"

for prior_mode in mm no; do
  echo "=================================================="
  echo "[ekf_$prior_mode] $(date)"
  echo "=================================================="
  out_dir="$OUT_ROOT/ekf_$prior_mode"
  srun --exclusive -n1 -c "$SLURM_CPUS_PER_TASK" python "$DRIVER" \
    --config "$CONFIG" \
    --out "$out_dir" \
    --n-seeds 8 \
    --seed-start 10900 \
    --n-windows 50 \
    --prior-mode "$prior_mode" \
    > "$out_dir.log" 2>&1 &
done
wait

echo
echo "EKF baseline complete. Outputs in: $OUT_ROOT"
ls -la "$OUT_ROOT"

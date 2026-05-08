#!/bin/bash
# Sprint 2 — Model-mismatch matrix on Aston Nandi.
#
# Each axis tests an independent reviewer-Issue-1 mismatch hypothesis.
# All cells share canonical mesh / probe / VI / drift-correlation settings;
# only the labelled axis is perturbed. Baseline cell is the canonical
# pipeline (no mismatch active) for paired comparison.
#
# Resource estimate per cell: ~7 h × 8 seeds × 3 prior modes
#   ≈ 168 CPU-h on the canonical 16-mode Clements Fashion-MNIST configuration.
# Six cells therefore consume ~1000 CPU-h ≈ 4–6 wall hours on a 256-core node.

#SBATCH --job-name=clem-mismatch
#SBATCH --partition=nodes
#SBATCH --nodes=1
#SBATCH --ntasks=6
#SBATCH --cpus-per-task=24
#SBATCH --time=24:00:00
#SBATCH --output=outputs/clem_mismatch_%j.log

set -euo pipefail

ROOT="${ROOT:-$(pwd)}"
cd "$ROOT"

ENV_NAME="${ENV_NAME:-pnn311}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"

# NOTE: defaults to the canonical 8-mode identifiability config; for the
# headline 16-mode classification accuracy story, adapt --config to point
# at the task_recovery_pilot config and swap the runner imports accordingly.
CONFIG="${CONFIG:-experiments/clements_pilot/config.yaml}"
DRIVER="experiments/clements_pilot/sprint2/run_model_mismatch.py"
OUT_ROOT="outputs/clem_mismatch_$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT_ROOT"

# --- 6-cell matrix --------------------------------------------------------
# Cell 0 — canonical baseline (no mismatch active).
# Cells 1-4 — single-axis perturbations.
# Cell 5 — combined: all four axes simultaneously (worst-case stress).
declare -a CELLS=(
  "baseline                : --deployment-lut-mc-seed 0     --drift-distribution gaussian   --quantize-bits 0  --readout-corr-length 0.0"
  "lut_mismatch_seed_999   : --deployment-lut-mc-seed 999   --deployment-geometry-bias 2.0  --drift-distribution gaussian   --quantize-bits 0  --readout-corr-length 0.0"
  "drift_studentT3         : --deployment-lut-mc-seed 0     --drift-distribution student_t3 --quantize-bits 0  --readout-corr-length 0.0"
  "quantize_8bit           : --deployment-lut-mc-seed 0     --drift-distribution gaussian   --quantize-bits 8  --readout-corr-length 0.0"
  "readout_AR1_tau2        : --deployment-lut-mc-seed 0     --drift-distribution gaussian   --quantize-bits 0  --readout-corr-length 2.0"
  "combined_worstcase      : --deployment-lut-mc-seed 999   --deployment-geometry-bias 2.0  --drift-distribution student_t3 --quantize-bits 8  --readout-corr-length 2.0"
)

for cell in "${CELLS[@]}"; do
  name="${cell%% :*}"
  flags="${cell#*: }"
  out_dir="$OUT_ROOT/$name"
  echo "=================================================="
  echo "[$name] $(date)"
  echo "  flags: $flags"
  echo "=================================================="
  srun --exclusive -n1 -c "$SLURM_CPUS_PER_TASK" python "$DRIVER" \
    --config "$CONFIG" \
    --out "$out_dir" \
    --n-seeds 8 \
    --seed-start 10900 \
    --n-windows 50 \
    $flags \
    > "$out_dir.log" 2>&1 &
done
wait

echo
echo "All 6 cells complete. Outputs in: $OUT_ROOT"
ls -la "$OUT_ROOT"

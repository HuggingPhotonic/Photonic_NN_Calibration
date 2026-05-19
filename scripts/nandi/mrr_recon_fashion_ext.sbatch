#!/bin/bash
# MRR recon Fashion (M1/M2/M3 modes × seeds 5-11) — align n=5 → n=12, 21 new tasks.
# Bundle dir: ~/scratch/mrr_recon_abl/

#SBATCH --job-name=mrr_recon_fashion_ext
#SBATCH --partition=nodes
#SBATCH --array=0-20%21
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# Decode: 7 seeds × 3 modes (M1/M2/M3)
MODES=(M1_fab_scale M2_weak_gaussian M3_no_prior)
N_SEEDS=7  # seeds 5..11
IDX="$SLURM_ARRAY_TASK_ID"
MODE_IDX=$(( IDX / N_SEEDS ))
SEED=$(( IDX % N_SEEDS + 5 ))
MODE="${MODES[$MODE_IDX]}"

CFG="experiments/mrr_pilot/nandi_recon_abl/${MODE}_pixprojdual50.yaml"
OUT_DIR="outputs/mrr_recon_abl_dual50w/${MODE}"
OUT_FILE="${OUT_DIR}/seed_$(printf '%03d' "$SEED").json"

echo "[task $IDX] mode=$MODE seed=$SEED out=$OUT_FILE node=$(hostname) date=$(date -Iseconds)"

if [[ -f "$OUT_FILE" ]]; then
  echo "[task $IDX] already done — skipping"
  exit 0
fi

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
mkdir -p "$OUT_DIR"

"$PY" -u -m experiments.mrr_pilot.run_recon \
  --config "$CFG" \
  --seed-start "$SEED" --seed-end "$((SEED + 1))"

echo "[task $IDX] done date=$(date -Iseconds)"

#!/bin/bash
# MRR signed-hybrid RECON ablation on Nandi WITH pixel composite + SVD null-space projection.
# 3 prior modes × 5 seeds = 15 tasks. Task index = mode_idx*5 + seed (0..14).
# CPU partition (1024-θ MRR — VI cost ≈ classifier; SVD on (~800,1024) cheap on CPU).

#SBATCH --job-name=mrr_recon_pixproj
#SBATCH --partition=nodes
#SBATCH --array=0-14%15
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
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
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# Mode list (must match config filename order)
MODES=(M1_fab_scale_pixproj M2_weak_gaussian_pixproj M3_no_prior_pixproj)
N_SEEDS=5

IDX="$SLURM_ARRAY_TASK_ID"
MODE_IDX=$(( IDX / N_SEEDS ))
SEED=$(( IDX % N_SEEDS ))
MODE="${MODES[$MODE_IDX]}"
CFG="experiments/mrr_pilot/nandi_recon_abl/${MODE}.yaml"
# Strip "_pixproj" for output dir naming consistency with sister M[1,2,3]
OUT_NAME="${MODE%_pixproj}"
OUT_DIR="outputs/mrr_recon_abl_pixproj/${OUT_NAME}"
OUT_FILE="${OUT_DIR}/seed_$(printf '%03d' "$SEED").json"

echo "[task $IDX] mode=$MODE seed=$SEED node=$(hostname) date=$(date -Iseconds)"

if [[ -f "$OUT_FILE" ]]; then
  echo "[task $IDX] already done ($OUT_FILE) — skipping"
  exit 0
fi

mkdir -p "$OUT_DIR"
"$PY" -u -m experiments.mrr_pilot.run_recon \
  --config "$CFG" \
  --seed-start "$SEED" --seed-end "$((SEED + 1))"

echo "[task $IDX] done date=$(date -Iseconds)"

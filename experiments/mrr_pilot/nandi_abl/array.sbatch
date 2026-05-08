#!/bin/bash
# MRR ablation array on Nandi.
# 6 conditions × 5 seeds = 30 tasks. Task index = cond_idx*5 + seed (0..29).
# CPU partition (MRR run = 1024 params, no GPU advantage).

#SBATCH --job-name=mrr_abl
#SBATCH --partition=nodes
#SBATCH --array=0-29%16
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

# BLAS threads — default in some installs is 1; force to allocated CPUs.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# Condition list (must match _make_configs.py order)
CONDS=(C1_phy_w10_s050 C2_phy_w30_s050 C3_froz_w30_s050 C4_phy_w50_s050 C5_phy_w30_s030 C6_phy_w30_s080)
N_SEEDS=5

IDX="$SLURM_ARRAY_TASK_ID"
COND_IDX=$(( IDX / N_SEEDS ))
SEED=$(( IDX % N_SEEDS ))
COND="${CONDS[$COND_IDX]}"
CFG="experiments/mrr_pilot/nandi_abl/${COND}.yaml"
OUT_DIR="outputs/mrr_nandi_abl/${COND}"
OUT_FILE="${OUT_DIR}/seed_$(printf '%03d' "$SEED").json"

echo "[task $IDX] cond=$COND seed=$SEED node=$(hostname) date=$(date -Iseconds)"

if [[ -f "$OUT_FILE" ]]; then
  echo "[task $IDX] already done ($OUT_FILE) — skipping"
  exit 0
fi

mkdir -p "$OUT_DIR"
"$PY" -u -m experiments.mrr_pilot.run \
  --config "$CFG" \
  --seed-start "$SEED" --seed-end "$((SEED + 1))"

echo "[task $IDX] done date=$(date -Iseconds)"

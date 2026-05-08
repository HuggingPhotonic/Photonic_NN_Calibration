#!/bin/bash
# MRR w=50 ablation array on Nandi (6 conditions × 5 seeds = 30 tasks).
# Complements the w=30 array (28745) with long-horizon 2×3 factorial.

#SBATCH --job-name=mrr_abl_w50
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

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

CONDS=(D1_phy_w50_s030 D2_phy_w50_s050 D3_phy_w50_s080 D4_froz_w50_s030 D5_froz_w50_s050 D6_froz_w50_s080)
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

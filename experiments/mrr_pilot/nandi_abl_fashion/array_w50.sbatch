#!/bin/bash
# MRR w=50 ablation array on Nandi (FASHION-MNIST mirror of nandi_abl/array_w50.sbatch).
# 6 conditions × 5 seeds = 30 tasks. Mirrors the MNIST D1..D6 grid against the
# Fashion-MNIST signed hybrid checkpoint produced by
# experiments/mrr_pilot/config_mrr_signed_hybrid_n16_fashion.yaml.

#SBATCH --job-name=mrr_abl_fashion_w50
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

CONDS=(F1_phy_w50_s030 F2_phy_w50_s050 F3_phy_w50_s080 F4_froz_w50_s030 F5_froz_w50_s050 F6_froz_w50_s080)
N_SEEDS=5

IDX="$SLURM_ARRAY_TASK_ID"
COND_IDX=$(( IDX / N_SEEDS ))
SEED=$(( IDX % N_SEEDS ))
COND="${CONDS[$COND_IDX]}"
CFG="experiments/mrr_pilot/nandi_abl_fashion/${COND}.yaml"
OUT_DIR="outputs/mrr_nandi_abl_fashion/${COND}"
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

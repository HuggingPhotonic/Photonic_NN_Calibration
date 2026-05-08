#!/bin/bash
# §2.3 ablation — Bayesian (adaptive probes) vs MAP-style (fixed anchor probes)
# at the canonical Clements Fashion-MNIST classification cell.
#
# Goal: isolate whether the posterior std (the only variance-aware feature
# in the canonical pipeline — it drives adaptive probe selection) actually
# helps recovery, vs a pure point-estimate baseline that ignores σ_post.
#
# Both arms:
#   - same FAB prior, same VI, same blockdiag variational family,
#   - same probe budget K=46 (anchor_46 bank size = adaptive selection size),
#   - same controller (gain_search), same drift kernel, same seeds.
# Only difference: --adaptive-probes flag ON (β / Bayesian) vs OFF (γ / MAP-style).
#
# Layout: 8 paired drift seeds = 8 array tasks.
# Output dir: outputs/clem_fashion_bayes_vs_map/{ablation}/seed_NNN.json
# Comparison: this run vs existing β data in
#   outputs/clem_sigma_sweep/sig020/fab/.../seed_NNN.json (already on disk).

#SBATCH --job-name=clem_bayesvsmap
#SBATCH --partition=nodes
#SBATCH --array=0-7%8
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

set -euo pipefail
mkdir -p logs

ENV=/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311
PY="$ENV/bin/python"

ARR=$SLURM_ARRAY_TASK_ID
SEED=$ARR

SRC_CFG=experiments/task_recovery_pilot/config_s23sidecar_fashion_fab.yaml
DST_CFG="/tmp/clem_bayesvsmap_${ARR}.yaml"
cp "$SRC_CFG" "$DST_CFG"

# Patch dataset path for Nandi (same as canonical sweep)
NANDI_DS=/users/fengf1/projects/photonic_neural_network_deployment_reliability/datasets/fashion_mnist
sed -i "s|dataset_root: /Users/fans/code/dataset|dataset_root: ${NANDI_DS}|" "$DST_CFG"
# Patch output dir to a fresh tree so we don't collide with sigma_sweep
sed -i "s|outputs/task_recovery_s23sidecar_fashion/|outputs/clem_fashion_bayes_vs_map/map_fixed/|" "$DST_CFG"
# Use σ_θ = 0.020 (canonical) — config already has this; no patch needed
grep -nE "output_dir|theta_step|probes:" "$DST_CFG" || true

# γ arm: NO --adaptive-probes flag (fall back to anchor_46 fixed bank).
# Same VI / prior / controller / probe count (K=46) as β.
EXTRA="--vi-family blockdiag"
OUT_DIR="outputs/clem_fashion_bayes_vs_map/map_fixed/fab/gaingrid_1p0/vifamily_blockdiag/anchor_46/w50"
OUT_FILE="$OUT_DIR/seed_$(printf '%03d' "$SEED").json"

echo "[task $ARR] Bayesian-vs-MAP ablation, MAP-style arm (fixed probes), seed=$SEED"
echo "[task $ARR] expected output: $OUT_FILE"

# Resume guard
if [[ -f "$OUT_FILE" ]] && "$PY" -c "
import json, sys
d = json.load(open('$OUT_FILE'))
sys.exit(0 if isinstance(d, list) and len(d) >= 50 else 1)
" >/dev/null 2>&1; then
  echo "[task $ARR] already complete — skipping"
  exit 0
fi

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=.

"$PY" -u experiments/task_recovery_pilot/run.py \
    --config "$DST_CFG" \
    --n-windows 50 \
    --gain-grid 1.0 \
    --controller gain_search \
    --output-suffix w50 \
    --seed-start "$SEED" --seed-end "$SEED" \
    $EXTRA

rm -f "$DST_CFG"
echo "[task $ARR] done date=$(date -Iseconds)"

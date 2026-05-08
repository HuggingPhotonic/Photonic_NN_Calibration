#!/usr/bin/env bash
#SBATCH --job-name=pcnn_50w
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --output=logs/pcnn_50w_%x_%j.out
#SBATCH --error=logs/pcnn_50w_%x_%j.err

# Usage: sbatch --job-name=pcnn_50w_<method> run_method.sbatch <method>
# <method> ∈ {baseline, kalman-pool, adaptive-probes, sign-breaking}

set -euo pipefail

METHOD="${1:?usage: sbatch run_method.sbatch <method>}"
CASE_DIRS=(baseline kalman-pool adaptive-probes sign-breaking)
ok=false
for c in "${CASE_DIRS[@]}"; do [[ "$c" == "$METHOD" ]] && ok=true; done
if ! $ok; then
  echo "unknown method '$METHOD'" >&2; exit 2
fi

CONDA_ENV="/users/fengf1/projects/photonic_neural_network_deployment_reliability/.conda/pnn311"
RUN_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
OUT_DIR="$RUN_ROOT/outputs/pcnn_pilot_hybrid/smoke_50w_methods/$METHOD"
FINAL_JSON="$OUT_DIR/smoke_50w_${METHOD}.json"

mkdir -p "$RUN_ROOT/logs" "$OUT_DIR"

echo "=== pcnn_50w_methods: $METHOD ==="
echo "host: $(hostname)"
echo "jobid: ${SLURM_JOB_ID:-none}   array: ${SLURM_ARRAY_TASK_ID:-none}"
echo "run_root: $RUN_ROOT"
echo "out_dir: $OUT_DIR"
echo "conda_env: $CONDA_ENV"
nvidia-smi -L || true

# Resume guard: if final JSON exists, consider done.
if [[ -f "$FINAL_JSON" ]]; then
  echo "final JSON already present at $FINAL_JSON — exiting OK (requeue idempotent)"
  exit 0
fi

source "$CONDA_ENV/etc/profile.d/conda.sh" 2>/dev/null || true
export PATH="$CONDA_ENV/bin:$PATH"
export PYTHONUNBUFFERED=1

cd "$RUN_ROOT"
export PYTHONPATH="$RUN_ROOT:${PYTHONPATH:-}"

# Method-specific flags
EXTRA_FLAGS=()
case "$METHOD" in
  baseline)         ;;
  kalman-pool)      EXTRA_FLAGS+=(--kalman-floor-mult 1.0) ;;
  adaptive-probes)  EXTRA_FLAGS+=(--probe-count 500 --probe-candidates 2000) ;;
  sign-breaking)    EXTRA_FLAGS+=(--lambda-offset-nm 0.5) ;;
esac

python -u -m experiments.pcnn_pilot.smoke_50w_methods \
  --checkpoint "$RUN_ROOT/outputs/pcnn_pilot_hybrid/classifier.pt" \
  --dataset-root "$RUN_ROOT/dataset_tmp" \
  --output-dir "$OUT_DIR" \
  --method "$METHOD" \
  --device cuda \
  --n-windows 50 --n-seeds 1 \
  --vi-max-steps 2000 \
  --test-n 2000 --val-n 512 \
  --composite-batch 256 --task-basis-batch 128 \
  --task-basis-tau 0.95 \
  "${EXTRA_FLAGS[@]}"

echo "=== done: $METHOD ==="
ls -la "$OUT_DIR"

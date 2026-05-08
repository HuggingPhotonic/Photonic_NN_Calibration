#!/usr/bin/env bash
# Bundle for the Clem 16-mode probe-count regime sweep (180-task).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

OUT=clem_probe_sweep_bundle.tar.gz

REQUIRED=(
  src/
  data/
  experiments/__init__.py
  experiments/task_recovery_pilot/
  scripts/nandi/clem_probe_sweep_array.sbatch
)

for path in "${REQUIRED[@]}"; do
  if [[ ! -e "$path" ]]; then echo "missing: $path" >&2; exit 1; fi
done

tar --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
    --exclude='.git' --exclude='outputs' \
    -czf "$OUT" "${REQUIRED[@]}"

SIZE=$(du -h "$OUT" | cut -f1)
echo "wrote $OUT ($SIZE)"

#!/usr/bin/env bash
# Bundle Reck MNIST classification 3-arm ablation array on Nandi.
# Produces reck_mnist_class_bundle.tar.gz.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

OUT=reck_mnist_class_bundle.tar.gz

REQUIRED=(
  src/
  data/
  experiments/__init__.py
  experiments/task_recovery_pilot/
  experiments/figures/section23_unified_recovery.py
  scripts/nandi/reck_mnist_class_array.sbatch
  scripts/nandi/reck_mnist_class_post.sh
)

for path in "${REQUIRED[@]}"; do
  if [[ ! -e "$path" ]]; then
    echo "missing: $path" >&2; exit 1
  fi
done

tar --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
    --exclude='.git' --exclude='outputs' \
    -czf "$OUT" "${REQUIRED[@]}"

SIZE=$(du -h "$OUT" | cut -f1)
echo "wrote $OUT ($SIZE)"
echo
echo "Next (run from repo root):"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'mkdir -p ~/scratch/tr_reck_mnist_class'"
echo "  scp $OUT fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_reck_mnist_class/"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'cd ~/scratch/tr_reck_mnist_class && tar xzf $OUT'"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'mkdir -p ~/scratch/tr_reck_mnist_class/outputs/task_recovery_reck_hybrid_dr_anchor46'"
echo "  scp outputs/task_recovery_reck_hybrid_dr_anchor46/classifier.pt \\"
echo "      fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_reck_mnist_class/outputs/task_recovery_reck_hybrid_dr_anchor46/"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'cd ~/scratch/tr_reck_mnist_class && sbatch scripts/nandi/reck_mnist_class_array.sbatch'"

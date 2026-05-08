#!/usr/bin/env bash
# Bundle the minimum repo files for the Fashion-MNIST §2.3 ablation array
# on Nandi. Produces fashion_ablation_bundle.tar.gz in the repo root.
#
# Usage (from repo root):
#   bash scripts/nandi/bundle_fashion_ablation.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

OUT=fashion_ablation_bundle.tar.gz

REQUIRED=(
  src/
  data/
  experiments/__init__.py
  experiments/task_recovery_pilot/
  scripts/nandi/fashion_ablation_array.sbatch
  scripts/nandi/fashion_ablation_status.sh
  scripts/nandi/fashion_ablation_post.sh
)

for path in "${REQUIRED[@]}"; do
  if [[ ! -e "$path" ]]; then
    echo "missing: $path" >&2
    exit 1
  fi
done

tar --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='.DS_Store' \
    --exclude='.git' \
    --exclude='outputs' \
    -czf "$OUT" "${REQUIRED[@]}"

SIZE=$(du -h "$OUT" | cut -f1)
echo "wrote $OUT ($SIZE)"
echo
echo "Next:"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'mkdir -p ~/scratch/tr_fashion_abl'"
echo "  scp $OUT fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_fashion_abl/"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'cd ~/scratch/tr_fashion_abl && tar xzf $OUT'"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'cd ~/scratch/tr_fashion_abl && cp outputs/task_recovery_fashion_hybrid_dr/classifier.pt NOT_INCLUDED'  # manually upload ckpts"

#!/usr/bin/env bash
# Bundle the minimum repo files for the 6-cell weak-prior §2.3 ablation
# array on Nandi. Produces weak_abl_bundle.tar.gz.
#
# Usage (from repo root):
#   bash scripts/nandi/bundle_weak_abl.sh
#
# Bundle is code-only. The 2 classifier checkpoints and 4 reconstructor
# checkpoints (Fashion+MNIST × Clem+Reck) are uploaded separately — see
# the 'Next' section printed at the end.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

OUT=weak_abl_bundle.tar.gz

REQUIRED=(
  src/
  data/
  experiments/__init__.py
  experiments/task_recovery_pilot/
  experiments/figures/section23_unified_recovery.py
  scripts/nandi/weak_abl_array.sbatch
  scripts/nandi/weak_abl_post.sh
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
echo "Next (run from repo root):"
echo "  # 1. Upload the code bundle"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'mkdir -p ~/scratch/tr_weak_abl'"
echo "  scp $OUT fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_weak_abl/"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'cd ~/scratch/tr_weak_abl && tar xzf $OUT'"
echo ""
echo "  # 2. Upload the 6 pretrained checkpoints (2 classifiers + 4 reconstructors)"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'mkdir -p \\"
echo "      ~/scratch/tr_weak_abl/outputs/task_recovery_fashion_hybrid_dr \\"
echo "      ~/scratch/tr_weak_abl/outputs/task_recovery_reck_fashion_hybrid_dr_anchor46 \\"
echo "      ~/scratch/tr_weak_abl/outputs/task_recovery_fashion_recon_clem \\"
echo "      ~/scratch/tr_weak_abl/outputs/task_recovery_fashion_recon_reck \\"
echo "      ~/scratch/tr_weak_abl/outputs/task_recovery_mnist_recon_clem \\"
echo "      ~/scratch/tr_weak_abl/outputs/task_recovery_mnist_recon_reck'"
echo "  scp outputs/task_recovery_fashion_hybrid_dr/classifier.pt \\"
echo "      fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_weak_abl/outputs/task_recovery_fashion_hybrid_dr/"
echo "  scp outputs/task_recovery_reck_fashion_hybrid_dr_anchor46/classifier.pt \\"
echo "      fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_weak_abl/outputs/task_recovery_reck_fashion_hybrid_dr_anchor46/"
echo "  scp outputs/task_recovery_fashion_recon_clem/reconstructor.pt \\"
echo "      fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_weak_abl/outputs/task_recovery_fashion_recon_clem/"
echo "  scp outputs/task_recovery_fashion_recon_reck/reconstructor.pt \\"
echo "      fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_weak_abl/outputs/task_recovery_fashion_recon_reck/"
echo "  scp outputs/task_recovery_mnist_recon_clem/reconstructor.pt \\"
echo "      fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_weak_abl/outputs/task_recovery_mnist_recon_clem/"
echo "  scp outputs/task_recovery_mnist_recon_reck/reconstructor.pt \\"
echo "      fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_weak_abl/outputs/task_recovery_mnist_recon_reck/"
echo ""
echo "  # 3. Submit the 72-task array"
echo "  ssh fengf1@nandi.campus.aston.ac.uk \\"
echo "    'cd ~/scratch/tr_weak_abl && sbatch scripts/nandi/weak_abl_array.sbatch'"

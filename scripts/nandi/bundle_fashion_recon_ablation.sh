#!/usr/bin/env bash
# Bundle the minimum repo files for the Fashion-MNIST reconstruction
# §2.3 ablation array on Nandi. Produces fashion_recon_ablation_bundle.tar.gz.
#
# Usage (from repo root):
#   bash scripts/nandi/bundle_fashion_recon_ablation.sh
#
# The bundle carries code only. Pretrained checkpoints
# (outputs/task_recovery_fashion_recon_{clem,reck}/reconstructor.pt)
# must be uploaded separately — see the 'Next' section printed at
# the end.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

OUT=fashion_recon_ablation_bundle.tar.gz

REQUIRED=(
  src/
  data/
  experiments/__init__.py
  experiments/task_recovery_pilot/
  scripts/nandi/fashion_recon_ablation_array.sbatch
  scripts/nandi/fashion_recon_ablation_status.sh
  scripts/nandi/fashion_recon_ablation_post.sh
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
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'mkdir -p ~/scratch/tr_fashion_recon'"
echo "  scp $OUT fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_fashion_recon/"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'cd ~/scratch/tr_fashion_recon && tar xzf $OUT'"
echo ""
echo "  # 2. Upload the 2 pretrained reconstructor checkpoints"
echo "  ssh fengf1@nandi.campus.aston.ac.uk 'mkdir -p \\"
echo "      ~/scratch/tr_fashion_recon/outputs/task_recovery_fashion_recon_clem \\"
echo "      ~/scratch/tr_fashion_recon/outputs/task_recovery_fashion_recon_reck'"
echo "  scp outputs/task_recovery_fashion_recon_clem/reconstructor.pt \\"
echo "      fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_fashion_recon/outputs/task_recovery_fashion_recon_clem/"
echo "  scp outputs/task_recovery_fashion_recon_reck/reconstructor.pt \\"
echo "      fengf1@nandi.campus.aston.ac.uk:~/scratch/tr_fashion_recon/outputs/task_recovery_fashion_recon_reck/"
echo ""
echo "  # 3. Submit the 48-task array"
echo "  ssh fengf1@nandi.campus.aston.ac.uk \\"
echo "    'cd ~/scratch/tr_fashion_recon && sbatch scripts/nandi/fashion_recon_ablation_array.sbatch'"

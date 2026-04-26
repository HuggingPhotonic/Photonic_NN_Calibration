#!/bin/bash
# Pull §11.13 Yan-aligned Nandi outputs + analyze automatically.
# Idempotent: re-running is safe.

set -euo pipefail
cd "$(dirname "$0")/../.."  # repo root

REMOTE="fengf1@nandi.campus.aston.ac.uk"
REMOTE_REPO="~/clean-methodology"

echo "=== rsync §11.13 single-action outputs (job 30155) ==="
mkdir -p outputs/pin_motion_v2_kalman_yan_aligned
rsync -az "${REMOTE}:${REMOTE_REPO}/outputs/pin_motion_v2_kalman_yan_aligned/" \
    outputs/pin_motion_v2_kalman_yan_aligned/ 2>&1 | tail -3
n_yan=$(ls outputs/pin_motion_v2_kalman_yan_aligned/ 2>/dev/null | wc -l)
echo "  ${n_yan}/15 outputs"

echo ""
echo "=== rsync §11.11 multi-action outputs (job 30170) ==="
mkdir -p outputs/pin_motion_v2_multiaction
rsync -az "${REMOTE}:${REMOTE_REPO}/outputs/pin_motion_v2_multiaction/" \
    outputs/pin_motion_v2_multiaction/ 2>&1 | tail -3
n_ma=$(ls outputs/pin_motion_v2_multiaction/ 2>/dev/null | wc -l)
echo "  ${n_ma}/60 outputs"

# Merge §11.13 outputs into ladder JSON for analyzer
if [ "${n_yan}" -gt 0 ]; then
  echo ""
  echo "=== merge §11.13 ladder ==="
  STAMP=$(date +%Y%m%d_%H%M%S)
  python scripts/nandi/merge_pin_v2_kalman.py \
    --in-dir outputs/pin_motion_v2_kalman_yan_aligned \
    --out logs/pin_motion_pilot/stage1b_v2_yan_aligned_${STAMP}.json 2>&1 | tail -3
  echo ""
  echo "=== analyze §11.13 (single-action ε ladder) ==="
  python experiments/pin_motion_pilot/analyse_yan_aligned.py \
    --in logs/pin_motion_pilot/stage1b_v2_yan_aligned_${STAMP}.json
fi

if [ "${n_ma}" -gt 0 ]; then
  echo ""
  echo "=== analyze §11.11 multi-action ==="
  python experiments/pin_motion_pilot/analyse_multi_action.py \
    --in-dir outputs/pin_motion_v2_multiaction
fi

echo ""
echo "=== render figures (where data permits) ==="
ls logs/pin_motion_pilot/stage1b_v2_yan_aligned_*.json 2>/dev/null | tail -1 | while read latest; do
  python experiments/figures/pin_motion_section25_yan_aligned_ladder.py --in "${latest}"
done
if [ "${n_ma}" -gt 0 ]; then
  python experiments/figures/pin_motion_section25_multiaction_yan.py
fi

echo ""
echo "[DONE] pull+analyse complete"

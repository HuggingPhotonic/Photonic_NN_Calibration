#!/usr/bin/env bash
# Bundle the PIN-MNIST numhard ablation for Nandi.
#
# Usage (from repo root):
#   experiments/pin_pilot/nandi/bundle.sh
#
# Produces: pin_numhard_bundle.tar.gz in repo root.
# External deps (MNIST raw + paper checkpoint) get copied under
# _remote_data/ inside the bundle so the sbatch can point PIN_PAPER_ROOT
# at that subdirectory.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

EXT_ROOT="/Users/fans/code/Photonic neural network deployment reliability/baseline_architectures/pin_source_code/mnist_recognition"
STAGING="_remote_data"

rm -rf "$STAGING"
mkdir -p "$STAGING/ckpt_4" "$STAGING/data_mnist/MNIST/raw"

cp "$EXT_ROOT/ckpt_4/2_nl_layer.pt" "$STAGING/ckpt_4/"
# Raw MNIST — uncompressed + .gz for torchvision flexibility
for f in t10k-images-idx3-ubyte t10k-labels-idx1-ubyte train-images-idx3-ubyte train-labels-idx1-ubyte; do
  cp "$EXT_ROOT/data_mnist/MNIST/raw/$f" "$STAGING/data_mnist/MNIST/raw/"
  [[ -f "$EXT_ROOT/data_mnist/MNIST/raw/$f.gz" ]] && cp "$EXT_ROOT/data_mnist/MNIST/raw/$f.gz" "$STAGING/data_mnist/MNIST/raw/"
done

OUT="pin_numhard_bundle.tar.gz"

REQUIRED=(
  src/
  data/pin/coefficient.mat
  experiments/__init__.py
  experiments/pin_pilot/__init__.py
  experiments/pin_pilot/smoke_10w_cal.py
  experiments/pin_pilot/nandi/
  _remote_data/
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
    --exclude='artifacts' \
    -czf "$OUT" "${REQUIRED[@]}"

SIZE=$(du -h "$OUT" | cut -f1)
echo "wrote $OUT ($SIZE)"
echo
echo "Next steps:"
echo "  RUN=pin_numhard_\$(date -u +%Y%m%d_%H%M)"
echo "  ssh fengf1@nandi.campus.aston.ac.uk \"mkdir -p ~/scratch/\$RUN\""
echo "  scp $OUT fengf1@nandi.campus.aston.ac.uk:~/scratch/\$RUN/"
echo "  ssh fengf1@nandi.campus.aston.ac.uk \"cd ~/scratch/\$RUN && tar xzf $OUT && sbatch experiments/pin_pilot/nandi/array.sbatch\""

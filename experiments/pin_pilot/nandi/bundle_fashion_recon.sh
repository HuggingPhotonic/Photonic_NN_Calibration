#!/usr/bin/env bash
# Bundle the PIN-FashionMNIST §2.3 RECONSTRUCTION ablation for Nandi.
#
# Usage (from repo root):
#   experiments/pin_pilot/nandi/bundle_fashion_recon.sh
#
# Produces: pin_fashion_recon_bundle.tar.gz in repo root.
#
# External deps inside the bundle:
#   _remote_data/data_fashion/FashionMNIST/raw/   -- raw IDX files
#   _remote_data/ckpt_4_fashion_recon/            -- locally trained
#                                                    PaperPINMNIST4Reconstructor ckpt
#                                                    (`fashion_mnist4_recon_best.pt`)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

EXT_FASHION_ROOT="/Users/fans/code/Photonic neural network deployment reliability/datasets/FashionMNIST/raw"
LOCAL_CKPT_DIR="data/pin/ckpt_fashion_mnist4_recon"
LOCAL_CKPT_FILE="$LOCAL_CKPT_DIR/fashion_mnist4_recon_best.pt"

STAGING="_remote_data"

if [[ ! -d "$EXT_FASHION_ROOT" ]]; then
  echo "missing: $EXT_FASHION_ROOT" >&2
  exit 1
fi
if [[ ! -f "$LOCAL_CKPT_FILE" ]]; then
  echo "missing: $LOCAL_CKPT_FILE" >&2
  echo "Train it first via experiments/pin_pilot/train_fashion_mnist4_recon.py" >&2
  exit 1
fi

# Reset only the recon-specific staging dirs (preserve classification staging).
rm -rf "$STAGING/ckpt_4_fashion_recon"
mkdir -p "$STAGING/data_fashion/FashionMNIST/raw" "$STAGING/ckpt_4_fashion_recon"

cp "$LOCAL_CKPT_FILE" "$STAGING/ckpt_4_fashion_recon/"
# Stage data only if not already there from a prior classification bundle.
for f in t10k-images-idx3-ubyte t10k-labels-idx1-ubyte train-images-idx3-ubyte train-labels-idx1-ubyte; do
  if [[ ! -f "$STAGING/data_fashion/FashionMNIST/raw/$f" ]]; then
    cp "$EXT_FASHION_ROOT/$f" "$STAGING/data_fashion/FashionMNIST/raw/"
    [[ -f "$EXT_FASHION_ROOT/$f.gz" ]] && cp "$EXT_FASHION_ROOT/$f.gz" "$STAGING/data_fashion/FashionMNIST/raw/"
  fi
done

OUT="pin_fashion_recon_bundle.tar.gz"

REQUIRED=(
  src/
  data/pin/coefficient.mat
  data/pin/ckpt_fashion_mnist4_recon/
  experiments/__init__.py
  experiments/pin_pilot/__init__.py
  experiments/pin_pilot/smoke_10w_recon.py
  experiments/pin_pilot/train_fashion_mnist4_recon.py
  experiments/pin_pilot/nandi/
  _remote_data/data_fashion/
  _remote_data/ckpt_4_fashion_recon/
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
echo "  RUN=pin_fashion_recon_\$(date -u +%Y%m%d_%H%M)"
echo "  ssh fengf1@nandi.campus.aston.ac.uk \"mkdir -p ~/scratch/\$RUN\""
echo "  scp $OUT fengf1@nandi.campus.aston.ac.uk:~/scratch/\$RUN/"
echo "  ssh fengf1@nandi.campus.aston.ac.uk \"cd ~/scratch/\$RUN && tar xzf $OUT && sbatch experiments/pin_pilot/nandi/array_fashion_recon.sbatch\""

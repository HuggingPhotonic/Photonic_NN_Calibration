#!/usr/bin/env bash
# Bundle PIN-RECON ablation for Nandi: MNIST + Fashion-MNIST × {4, 24} resolutions.
#
# Usage (from repo root):
#   experiments/pin_pilot/nandi/bundle_recon_full.sh
#
# Produces: pin_recon_full_bundle.tar.gz in repo root (~150 MB).
#
# External deps inside the bundle:
#   _remote_data/data_fashion/FashionMNIST/raw/  -- raw IDX (Fashion-MNIST)
#   _remote_data/data_mnist/MNIST/raw/           -- raw IDX (MNIST)
#   _remote_data/ckpt_4_fashion_recon/           -- 4×4  Fashion ckpt
#   _remote_data/ckpt_24_fashion_recon/          -- 24×24 Fashion ckpt
#   _remote_data/ckpt_4_mnist_recon/             -- 4×4  MNIST ckpt
#   _remote_data/ckpt_24_mnist_recon/            -- 24×24 MNIST ckpt

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

EXT_FASHION_ROOT="/Users/fans/code/Photonic neural network deployment reliability/datasets/FashionMNIST/raw"
EXT_MNIST_ROOT="/Users/fans/code/Photonic neural network deployment reliability/baseline_architectures/pin_source_code/mnist_recognition/data_mnist/MNIST/raw"

# Local trained ckpt locations (recon-best per dataset/resolution).
# Format: "<staging_subdir>:<local_dir>". macOS default bash 3.2 has no
# associative arrays, so use a parallel array of "key:value" strings.
CKPT_PAIRS=(
  "ckpt_4_fashion_recon:data/pin/ckpt_fashion_mnist4_recon"
  "ckpt_24_fashion_recon:data/pin/ckpt_fashion_mnist4_recon24"
  "ckpt_4_mnist_recon:data/pin/ckpt_mnist4_recon"
  "ckpt_24_mnist_recon:data/pin/ckpt_mnist4_recon24"
)
# All four of these directories must contain `fashion_mnist4_recon_best.pt`
# (the trainer always writes this filename — name matches the smoke loader).

STAGING="_remote_data"
mkdir -p "$STAGING/data_fashion/FashionMNIST/raw" "$STAGING/data_mnist/MNIST/raw"

# Fashion-MNIST raw.
if [[ ! -d "$EXT_FASHION_ROOT" ]]; then
  echo "missing: $EXT_FASHION_ROOT" >&2
  exit 1
fi
for f in t10k-images-idx3-ubyte t10k-labels-idx1-ubyte train-images-idx3-ubyte train-labels-idx1-ubyte; do
  if [[ ! -f "$STAGING/data_fashion/FashionMNIST/raw/$f" ]]; then
    cp "$EXT_FASHION_ROOT/$f" "$STAGING/data_fashion/FashionMNIST/raw/"
    [[ -f "$EXT_FASHION_ROOT/$f.gz" ]] && cp "$EXT_FASHION_ROOT/$f.gz" "$STAGING/data_fashion/FashionMNIST/raw/"
  fi
done

# MNIST raw.
if [[ ! -d "$EXT_MNIST_ROOT" ]]; then
  echo "missing: $EXT_MNIST_ROOT" >&2
  exit 1
fi
for f in t10k-images-idx3-ubyte t10k-labels-idx1-ubyte train-images-idx3-ubyte train-labels-idx1-ubyte; do
  if [[ ! -f "$STAGING/data_mnist/MNIST/raw/$f" ]]; then
    cp "$EXT_MNIST_ROOT/$f" "$STAGING/data_mnist/MNIST/raw/"
    [[ -f "$EXT_MNIST_ROOT/$f.gz" ]] && cp "$EXT_MNIST_ROOT/$f.gz" "$STAGING/data_mnist/MNIST/raw/"
  fi
done

# Stage all 4 ckpts.
for pair in "${CKPT_PAIRS[@]}"; do
  staging_name="${pair%%:*}"
  local_dir="${pair#*:}"
  src="$local_dir/fashion_mnist4_recon_best.pt"
  if [[ ! -f "$src" ]]; then
    echo "missing: $src — train this ckpt first" >&2
    exit 1
  fi
  rm -rf "$STAGING/$staging_name"
  mkdir -p "$STAGING/$staging_name"
  cp "$src" "$STAGING/$staging_name/"
done

OUT="pin_recon_full_bundle.tar.gz"

REQUIRED=(
  src/
  data/pin/coefficient.mat
  experiments/__init__.py
  experiments/pin_pilot/__init__.py
  experiments/pin_pilot/smoke_10w_recon.py
  experiments/pin_pilot/train_fashion_mnist4_recon.py
  experiments/pin_pilot/nandi/
  _remote_data/data_fashion/
  _remote_data/data_mnist/
  _remote_data/ckpt_4_fashion_recon/
  _remote_data/ckpt_24_fashion_recon/
  _remote_data/ckpt_4_mnist_recon/
  _remote_data/ckpt_24_mnist_recon/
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
echo "  RUN=pin_recon_full_\$(date -u +%Y%m%d_%H%M)"
echo "  ssh fengf1@nandi.campus.aston.ac.uk \"mkdir -p ~/scratch/\$RUN\""
echo "  scp $OUT fengf1@nandi.campus.aston.ac.uk:~/scratch/\$RUN/"
echo "  ssh fengf1@nandi.campus.aston.ac.uk \"cd ~/scratch/\$RUN && tar xzf $OUT\""
echo "  ssh fengf1@nandi.campus.aston.ac.uk \"cd ~/scratch/\$RUN && \\"
echo "    sbatch --export=ALL,DATASET=fashion_mnist,IMAGE_SIZE=24 experiments/pin_pilot/nandi/array_recon.sbatch && \\"
echo "    sbatch --export=ALL,DATASET=mnist,IMAGE_SIZE=4         experiments/pin_pilot/nandi/array_recon.sbatch && \\"
echo "    sbatch --export=ALL,DATASET=mnist,IMAGE_SIZE=24        experiments/pin_pilot/nandi/array_recon.sbatch\""

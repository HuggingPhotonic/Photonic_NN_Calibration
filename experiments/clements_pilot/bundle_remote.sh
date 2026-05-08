#!/usr/bin/env bash
# bundle_remote.sh — pack the minimum set of files needed to run
# run_fullrank_cuda.py on a remote GPU server.
#
# Produces: fullrank_cuda_bundle.tar.gz (in the repo root).
#
# Contents: src/, data/lumerical_fdtd/, and just the four
# experiments/clements_pilot/ files fullrank_cuda needs. outputs/,
# .git/, __pycache__/ and other local state are excluded.
#
# Usage (from repo root):
#   ./experiments/clements_pilot/bundle_remote.sh
#   scp fullrank_cuda_bundle.tar.gz user@server:/path/to/work/
#   ssh user@server 'cd /path/to/work && tar xzf fullrank_cuda_bundle.tar.gz'

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

OUT="fullrank_cuda_bundle.tar.gz"

# Verify all required files exist before tarring — fail loudly if a
# dependency got renamed so the remote doesn't silently fail 10 minutes in.
REQUIRED=(
  src/
  data/lumerical_fdtd/
  experiments/__init__.py
  experiments/clements_pilot/__init__.py
  experiments/clements_pilot/run.py
  experiments/clements_pilot/run_fullrank.py
  experiments/clements_pilot/f3_fullrank.py
  experiments/clements_pilot/run_fullrank_cuda.py
  experiments/clements_pilot/config_c4_n60_fullrank.yaml
)

for path in "${REQUIRED[@]}"; do
  if [[ ! -e "$path" ]]; then
    echo "missing: $path" >&2
    exit 1
  fi
done

tar --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
    -czf "$OUT" "${REQUIRED[@]}"

SIZE=$(du -h "$OUT" | cut -f1)
echo "wrote $OUT ($SIZE)"
echo ""
echo "Next steps:"
echo "  scp $OUT user@server:/path/to/work/"
echo "  ssh user@server 'cd /path/to/work && tar xzf $OUT && pip install torch scipy pyyaml numpy'"
echo "  ssh user@server 'cd /path/to/work && python -m experiments.clements_pilot.run_fullrank_cuda \\"
echo "       --config experiments/clements_pilot/config_c4_n60_fullrank.yaml'"

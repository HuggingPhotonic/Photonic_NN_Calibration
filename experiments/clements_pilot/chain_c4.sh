#!/usr/bin/env zsh
# chain_c4.sh — watch diag C.4 to completion, then launch fullrank C.4.
#
# Polls outputs/clements_c4_n60 for 60 seed_*.json files every 5 min. When
# that count is reached, the diag pre-registered primary analysis is
# complete; we then launch the fullrank supplementary run with the same
# 12-worker parallelism. Both runs write to DIFFERENT output dirs so they
# cannot collide; chaining (rather than parallelism) keeps total CPU
# pressure at 12 workers throughout.
#
# Usage:
#   nohup ./chain_c4.sh > outputs/clements_c4_n60_fullrank/chain.log 2>&1 &

set -euo pipefail

WORKTREE=/Users/fans/code/.claude/worktrees/clean-methodology
DIAG_OUT="$WORKTREE/outputs/clements_c4_n60"
FR_OUT="$WORKTREE/outputs/clements_c4_n60_fullrank"
FR_LOG="$FR_OUT/c4_fullrank_master.log"
N_EXPECTED=60

cd "$WORKTREE"
mkdir -p "$FR_OUT"

echo "[$(date '+%F %H:%M:%S')] chain_c4: waiting for diag C.4 ($N_EXPECTED seeds)..."

while true; do
  n_done=$(find "$DIAG_OUT" -maxdepth 1 -name 'seed_*.json' 2>/dev/null | wc -l | tr -d ' ')
  if [[ "$n_done" -ge "$N_EXPECTED" ]]; then
    echo "[$(date '+%F %H:%M:%S')] diag C.4 complete ($n_done/$N_EXPECTED)."
    break
  fi
  echo "[$(date '+%F %H:%M:%S')] diag progress: $n_done/$N_EXPECTED — sleeping 5min"
  sleep 300
done

# Safety gap: let any still-writing worker flush before we saturate CPU
# with 12 fresh fullrank workers.
echo "[$(date '+%F %H:%M:%S')] waiting 30s for final seed flushes..."
sleep 30

echo "[$(date '+%F %H:%M:%S')] launching fullrank C.4 (12 workers)..."
./experiments/clements_pilot/run_parallel.sh \
  experiments/clements_pilot/config_c4_n60_fullrank.yaml 12 run_fullrank \
  > "$FR_LOG" 2>&1

echo "[$(date '+%F %H:%M:%S')] fullrank C.4 dispatcher exited."

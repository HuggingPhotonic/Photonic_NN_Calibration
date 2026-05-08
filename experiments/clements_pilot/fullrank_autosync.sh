#!/usr/bin/env bash
# fullrank_autosync.sh — poll Nandi SLURM + seed count, auto-rsync on completion.
#
# Designed to be wrapped in Claude's Monitor tool. Each stdout line is a
# notification; the script exits after the terminal state is observed and
# (if ALL_SEEDS_DONE) after rsync completes.

set -u

JOB="${JOB:-27984}"
REMOTE="fengf1@nandi.campus.aston.ac.uk"
REMOTE_OUT="\$HOME/scratch/fullrank_cuda_run/outputs/clements_c4_n60_fullrank"
LOCAL_OUT="/Users/fans/code/.claude/worktrees/clean-methodology/outputs/clements_c4_n60_fullrank"
EXPECT="${EXPECT:-60}"
POLL_S="${POLL_S:-120}"

mkdir -p "$LOCAL_OUT"

prev=""
while true; do
  q=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" \
        "squeue -h -j $JOB -o '%T' 2>/dev/null | sort | uniq -c | awk '{print \$2\"=\"\$1}' | paste -sd, -" \
        2>/dev/null || echo "ssh_err")
  [[ -z "$q" ]] && q="none"

  done_n=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" \
        "ls -1 $REMOTE_OUT/seed_*.json 2>/dev/null | wc -l" \
        2>/dev/null | tr -d ' ')
  done_n="${done_n:-?}"

  line="Q=$q|done=${done_n}/${EXPECT}"
  if [[ "$line" != "$prev" ]]; then
    echo "$(date '+%H:%M:%S') $line"
    prev="$line"
  fi

  if [[ "$q" == "none" ]]; then
    if [[ "$done_n" == "$EXPECT" ]]; then
      echo "$(date '+%H:%M:%S') TERMINAL ALL_SEEDS_DONE — starting rsync"
      rsync -avz --stats "$REMOTE:$REMOTE_OUT/" "$LOCAL_OUT/" 2>&1 \
          | grep -E "(Number of (regular )?files|Total transferred|receiving incremental|seed_[0-9]+\.json|error|failed)" \
          | head -20 \
          | while IFS= read -r L; do echo "  rsync: $L"; done
      local_n=$(find "$LOCAL_OUT" -maxdepth 1 -name 'seed_*.json' | wc -l | tr -d ' ')
      prov_ok="missing"
      [[ -f "$LOCAL_OUT/run_provenance.json" ]] && prov_ok="ok"
      echo "$(date '+%H:%M:%S') RSYNC_DONE local_seeds=${local_n}/${EXPECT} provenance=${prov_ok}"
    else
      echo "$(date '+%H:%M:%S') TERMINAL QUEUE_EMPTY_INCOMPLETE done=${done_n}/${EXPECT} — NOT rsyncing"
    fi
    break
  fi

  sleep "$POLL_S"
done

#!/usr/bin/env bash
# nandi_status.sh — compact progress dashboard for a Nandi run.
#
# Usage:
#   ./nandi_status.sh <JOBID> <REMOTE_OUT_DIR> [EXPECTED_N_SEEDS]
#
# Live refresh — macOS default zsh/bash loop (no install):
#   while true; do clear; ./nandi_status.sh 27984 \
#     '~/scratch/fullrank_cuda_run/outputs/clements_c4_n60_fullrank' 60; sleep 30; done

set -u

JOB="${1:?jobid required}"
OUT_DIR="${2:?remote output dir required}"
EXPECT="${3:-60}"
REMOTE="fengf1@nandi.campus.aston.ac.uk"

# VPN sanity check first.
if ! host -W 3 nandi.campus.aston.ac.uk >/dev/null 2>&1; then
  printf '\033[31m[VPN DOWN]\033[0m host nandi.campus.aston.ac.uk does not resolve.\n'
  printf 'Reconnect Aston VPN via FortiClient, then re-run.\n'
  exit 2
fi

ts=$(date '+%Y-%m-%d %H:%M:%S')
echo "=== Nandi job $JOB @ $ts ==="

ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "bash -s" <<REMOTE_EOF
JOB="$JOB"
OUT_DIR="$OUT_DIR"
EXPECT=$EXPECT

# --- SLURM queue summary ---
q=\$(squeue -h -j "\$JOB" -o '%T' 2>/dev/null | sort | uniq -c | awk '{printf "%s=%s ",\$2,\$1}')
if [[ -z "\$q" ]]; then
  q="(queue empty)"
fi
printf 'queue     : %s\n' "\$q"
squeue -h -j "\$JOB" -o '%.12i %.8T %.10M %.8R' 2>/dev/null | head -6
echo

# --- Output progress ---
n=\$(ls -1 "\$OUT_DIR"/seed_*.json 2>/dev/null | grep -v partial | wc -l | tr -d ' ')
n_partial=\$(ls -1 "\$OUT_DIR"/seed_*.partial.jsonl 2>/dev/null | wc -l | tr -d ' ')
last=\$(ls -1t "\$OUT_DIR"/seed_*.json 2>/dev/null | grep -v partial | head -1 | xargs -r basename)
pct=0
if [[ "\$EXPECT" -gt 0 ]]; then pct=\$((n * 100 / EXPECT)); fi
printf 'seeds final  : %d/%d (%d%%)  last=%s\n' "\$n" "\$EXPECT" "\$pct" "\${last:-none}"
printf 'seeds partial: %d (cells persisted via checkpoint)\n' "\$n_partial"

cells_done=\$(cat "\$OUT_DIR"/seed_*.partial.jsonl 2>/dev/null | wc -l | tr -d ' ')
total_cells_expected=\$((EXPECT * 216))
total_cells_now=\$(( n * 216 + cells_done ))
cell_pct=0
if [[ "\$total_cells_expected" -gt 0 ]]; then
  cell_pct=\$((total_cells_now * 100 / total_cells_expected))
fi
printf 'cells        : %d/%d (%d%%)\n' \
  "\$total_cells_now" "\$total_cells_expected" "\$cell_pct"

# Progress bar (seeds)
bar=""
filled=\$((n * 40 / EXPECT))
for ((i=0;i<40;i++)); do if (( i < filled )); then bar="\${bar}#"; else bar="\${bar}-"; fi; done
printf 'seed-bar  : [%s]\n' "\$bar"

# Progress bar (cells)
cbar=""
cfilled=\$((total_cells_now * 40 / total_cells_expected))
for ((i=0;i<40;i++)); do if (( i < cfilled )); then cbar="\${cbar}#"; else cbar="\${cbar}-"; fi; done
printf 'cell-bar  : [%s]\n' "\$cbar"
echo

# --- Recent task-log tails (3 most-recent running tasks) ---
echo "recent task tails:"
logs=\$(squeue -h -j "\$JOB" -t RUNNING -o '%i' 2>/dev/null | head -3)
if [[ -z "\$logs" ]]; then
  echo "  (no running tasks)"
else
  for task in \$logs; do
    run_dir=\$(dirname "\$OUT_DIR")
    run_dir=\$(dirname "\$run_dir")
    log=\$(ls -t "\$run_dir"/logs/*\${task//_/_}*.out 2>/dev/null | head -1)
    printf '  --- task %s (%s) ---\n' "\$task" "\$(basename "\${log:-<no-log>}")"
    if [[ -f "\$log" ]]; then
      tail -3 "\$log" | sed 's/^/    /'
    fi
  done
fi
echo

# --- Any failed tasks in this job ---
failed=\$(sacct -X -j "\$JOB" --format=JobID,State -n 2>/dev/null | awk '/FAILED|TIMEOUT|CANCELLED/{print \$1" "\$2}')
if [[ -n "\$failed" ]]; then
  printf 'WARN failed: \n%s\n' "\$failed" | head -12
fi
REMOTE_EOF

#!/usr/bin/env bash
# user_status.sh — Fashion MRR w=50 σ=0.03 Nandi job dashboard.
#
# Usage:    ./user_status.sh [JOBID]                  (defaults to 29474)
# Live:     while true; do clear; ./user_status.sh; sleep 30; done

set -u

JOB="${1:-29474}"
REMOTE="fengf1@nandi.campus.aston.ac.uk"
SCRATCH="~/scratch/mrr_fashion_w50_s030"

if ! host -W 3 nandi.campus.aston.ac.uk >/dev/null 2>&1; then
  printf '\033[31m[VPN DOWN]\033[0m reconnect Aston VPN.\n'; exit 2
fi

ts=$(date '+%Y-%m-%d %H:%M:%S')
echo "=== Nandi job $JOB (Fashion MRR w=50 σ=0.03) @ $ts ==="

ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "bash -s" <<REMOTE_EOF
JOB="$JOB"
SCRATCH="$SCRATCH"

# Queue snapshot
q=\$(squeue -h -j "\$JOB" -o '%T' 2>/dev/null | sort | uniq -c | awk '{printf "%s=%s ",\$2,\$1}')
[[ -z "\$q" ]] && q="(queue empty)"
printf 'queue     : %s\n' "\$q"
squeue -h -j "\$JOB" -o '%.12i %.8T %.10M %.8R' 2>/dev/null | head -10
echo

# Per-condition seed count
for cond in F1_phy_w50_s030 F4_froz_w50_s030; do
  out_dir="\$SCRATCH/outputs/mrr_nandi_abl_fashion/\$cond"
  n=\$(ls -1 "\$out_dir"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
  last=\$(ls -1t "\$out_dir"/seed_*.json 2>/dev/null | head -1 | xargs -r basename)
  printf '%-20s : %d/5 seeds  last=%s\n' "\$cond" "\$n" "\${last:-none}"
done
echo

# sacct rollup
sacct -j "\$JOB" --noheader -X -P -o State 2>/dev/null | sort | uniq -c | sort -rn | sed 's/^/sacct  : /'
echo

# Last log line for one running task (if any)
running=\$(squeue -h -j "\$JOB" -t RUNNING -o '%i' 2>/dev/null | head -1)
if [[ -n "\$running" ]]; then
  log=\$(ls -1t \$SCRATCH/logs/*\${running#*_}*.out 2>/dev/null | head -1)
  if [[ -n "\$log" ]]; then
    echo "tail \$(basename \$log):"
    tail -3 "\$log" | sed 's/^/  /'
  fi
fi
REMOTE_EOF

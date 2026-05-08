#!/usr/bin/env bash
# user_status.sh — local dashboard for Nandi MRR ablation array (6 conditions × 5 seeds).
#
# Usage:
#   ./experiments/mrr_pilot/nandi_abl/user_status.sh [JOBID]
#   default JOBID=28745
#
# Live refresh (macOS, no install):
#   while true; do clear; ./experiments/mrr_pilot/nandi_abl/user_status.sh; sleep 30; done

set -u
JOB="${1:-28745}"
REMOTE="fengf1@nandi.campus.aston.ac.uk"
REMOTE_BASE='~/scratch/mrr_nandi_abl/outputs/mrr_nandi_abl'

if ! host -W 3 nandi.campus.aston.ac.uk >/dev/null 2>&1; then
  printf '\033[31m[VPN DOWN]\033[0m reconnect FortiClient and retry.\n'
  exit 2
fi

ts=$(date '+%Y-%m-%d %H:%M:%S')
echo "=== Nandi job $JOB @ $ts ==="

ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "bash -s" <<REMOTE_EOF
JOB="$JOB"
BASE="$REMOTE_BASE"

# Queue summary
q=\$(squeue -h -j "\$JOB" -o '%T' 2>/dev/null | sort | uniq -c | awk '{printf "%s=%s ",\$2,\$1}')
[ -z "\$q" ] && q="(queue empty)"
printf 'queue     : %s\n' "\$q"

# Per-condition seed counts
echo
printf '%-22s  done/5  last\n' "condition"
echo "----------------------------------------"
for c in C1_phy_w10_s050 C2_phy_w30_s050 C3_froz_w30_s050 C4_phy_w50_s050 C5_phy_w30_s030 C6_phy_w30_s080; do
  d="\$BASE/\$c"
  if [ -d "\$d" ]; then
    n=\$(ls -1 "\$d"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
    last=\$(ls -1t "\$d"/seed_*.json 2>/dev/null | head -1 | xargs -r basename)
  else
    n=0; last="-"
  fi
  printf '%-22s  %d/5    %s\n' "\$c" "\$n" "\${last:-none}"
done

# Recent failures
echo
fails=\$(sacct -j "\$JOB" -P --format=JobID,State -n 2>/dev/null | awk -F'|' '/FAILED|TIMEOUT|CANCELLED/ && \$1 !~ /\\.batch/ {print \$1" "\$2}')
if [ -n "\$fails" ]; then
  echo "FAILED tasks:"
  echo "\$fails"
else
  echo "(no failed tasks)"
fi
REMOTE_EOF

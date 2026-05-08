#!/usr/bin/env bash
# user_status.sh — local dashboard for Nandi MRR signed-hybrid RECON ablation
# (3 prior modes × 5 seeds × 10 windows on Fashion-MNIST).
#
# Usage:
#   ./experiments/mrr_pilot/nandi_recon_abl/user_status.sh [JOBID]
#
# Live refresh (macOS, no install):
#   while true; do clear; ./experiments/mrr_pilot/nandi_recon_abl/user_status.sh JOBID; sleep 30; done

set -u
JOB="${1:?usage: user_status.sh JOBID}"
REMOTE="fengf1@nandi.campus.aston.ac.uk"
REMOTE_BASE='~/scratch/mrr_recon_abl/outputs/mrr_recon_abl'

if ! host -W 3 nandi.campus.aston.ac.uk >/dev/null 2>&1; then
  printf '\033[31m[VPN DOWN]\033[0m reconnect FortiClient and retry.\n'
  exit 2
fi

ts=$(date '+%Y-%m-%d %H:%M:%S')
echo "=== Nandi recon-abl job $JOB @ $ts ==="

ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "bash -s" <<REMOTE_EOF
JOB="$JOB"
BASE="$REMOTE_BASE"

q=\$(squeue -h -j "\$JOB" -o '%T' 2>/dev/null | sort | uniq -c | awk '{printf "%s=%s ",\$2,\$1}')
[ -z "\$q" ] && q="(queue empty)"
printf 'queue     : %s\n' "\$q"

echo
printf '%-22s  done/5  last\n' "mode"
echo "----------------------------------------"
for m in M1_fab_scale M2_weak_gaussian M3_no_prior; do
  d="\$BASE/\$m"
  if [ -d "\$d" ]; then
    n=\$(ls -1 "\$d"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
    last=\$(ls -1t "\$d"/seed_*.json 2>/dev/null | head -1 | xargs -r basename)
  else
    n=0; last="-"
  fi
  printf '%-22s  %d/5    %s\n' "\$m" "\$n" "\${last:-none}"
done

echo
fails=\$(sacct -j "\$JOB" -P --format=JobID,State -n 2>/dev/null | awk -F'|' '/FAILED|TIMEOUT|CANCELLED/ && \$1 !~ /\\.batch/ {print \$1" "\$2}')
if [ -n "\$fails" ]; then
  echo "FAILED tasks:"
  echo "\$fails"
else
  echo "(no failed tasks)"
fi
REMOTE_EOF

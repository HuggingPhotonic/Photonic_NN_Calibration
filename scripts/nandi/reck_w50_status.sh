#!/bin/bash
# User-runnable local status dashboard for the Reck w=50 Nandi submission.
# Usage:
#   bash scripts/nandi/reck_w50_status.sh <JOBID>
# Default jobid (override when you resubmit):
JOBID="${1:-}"

if [[ -z "$JOBID" ]]; then
  echo "usage: bash $0 <JOBID>"
  exit 1
fi

set -u
HOST="fengf1@nandi.campus.aston.ac.uk"
REMOTE_BASE='~/scratch/tr_w50/outputs/task_recovery_reck_w50/gaingrid_1p0'

echo "=== ssh preflight ==="
host nandi.campus.aston.ac.uk | head -1 || true

echo
echo "=== queue (jobid $JOBID) ==="
ssh -o BatchMode=yes "$HOST" "squeue --me --job $JOBID 2>/dev/null | head -20"

echo
echo "=== per-cell progress ==="
ssh -o BatchMode=yes "$HOST" "
for arm in w50_baseline vifamily_meanfield/adapt_probes_P500_sel-greedy_rb1p0L1/w50; do
  echo \"--- \$arm ---\"
  for s in 000 001 002 003 004; do
    fp=\"$REMOTE_BASE/\$arm/seed_\${s}.json\"
    if [[ -f \$fp ]]; then
      n=\$(python -c \"import json; d=json.load(open('\$fp')); print(len(d) if isinstance(d,list) else 0)\" 2>/dev/null || echo 0)
      printf '  seed_%s: %2s / 50\n' \"\$s\" \"\$n\"
    else
      printf '  seed_%s: -- / 50\n' \"\$s\"
    fi
  done
done
"

echo
echo "=== recent log tails (last 2 lines per task) ==="
ssh -o BatchMode=yes "$HOST" "
for f in ~/scratch/tr_w50/logs/tr_reck_w50.${JOBID}_*.out; do
  [[ -f \$f ]] || continue
  echo \"-- \$(basename \$f) --\"
  tail -n 2 \"\$f\" 2>/dev/null
done | head -40
"

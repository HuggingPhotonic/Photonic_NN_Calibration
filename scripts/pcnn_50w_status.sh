#!/usr/bin/env bash
# User dashboard for the PCNN 50w × 3-method Nandi run.
#
# Usage:   bash scripts/pcnn_50w_status.sh
# Live:    while true; do clear; bash scripts/pcnn_50w_status.sh; sleep 30; done
#
# Inspects: squeue (state), sacct (elapsed/exit), and remote per-window logs
# for the 3 jobs submitted 2026-04-23 as 28639/28640/28641.

set -euo pipefail

REMOTE=fengf1@nandi.campus.aston.ac.uk
REMOTE_RUN_DIR='~/scratch/pcnn_50w_methods'
JIDS=(28639 28640 28641)
NAMES=(kalman-pool adaptive-probes sign-breaking)

echo "== PCNN 50w × 3-method Nandi run — $(date -u +'%H:%M:%SZ') =="
echo

# 1) squeue / sacct summary
echo "-- queue / accounting --"
ssh -o BatchMode=yes "$REMOTE" "
    for jid in ${JIDS[*]}; do
      sq=\$(squeue -j \$jid -h -o '%i %T %M %R' 2>/dev/null)
      if [[ -n \"\$sq\" ]]; then
        echo \"  \$sq\"
      else
        sa=\$(sacct -j \$jid --format=JobID,State,Elapsed,ExitCode -P --noheader 2>/dev/null | head -1)
        echo \"  \$jid (finished): \$sa\"
      fi
    done
"
echo

# 2) per-method window progress from the partial.json file
echo "-- window progress (last window seen per method) --"
for i in "${!JIDS[@]}"; do
  jid=${JIDS[$i]}
  method=${NAMES[$i]}
  echo "  [$method] jid=$jid"
  ssh -o BatchMode=yes "$REMOTE" "
    partial=$REMOTE_RUN_DIR/outputs/pcnn_pilot_hybrid/smoke_50w_methods/$method/smoke_50w_$method.partial.json
    final=$REMOTE_RUN_DIR/outputs/pcnn_pilot_hybrid/smoke_50w_methods/$method/smoke_50w_$method.json
    if [[ -f \$final ]]; then
      echo '    FINAL JSON present'
    fi
    if [[ -f \$partial ]]; then
      python3 -c \"
import json, sys
with open('\$partial') as f: d = json.load(f)
if not d.get('seeds'): print('    partial: no windows yet'); sys.exit()
ws = d['seeds'][-1]['windows']
last = ws[-1]
print(f'    partial: {len(ws)}/{d[\\\"n_windows\\\"]} windows  |  last: w={last[\\\"window\\\"]} uncal={last[\\\"accuracy_uncal\\\"]:.4f} cal={last[\\\"accuracy_cal\\\"]:.4f} Δ={last[\\\"delta_cal_vs_uncal\\\"]:+.4f}  vi_steps={last[\\\"vi_steps\\\"]}')
\"
    else
      echo '    no partial yet'
    fi
    tail -2 $REMOTE_RUN_DIR/logs/pcnn_50w_pcnn_50w_${method}_${jid}.out 2>/dev/null | sed 's/^/    log: /'
  "
done
echo
echo "tip: add 'while true; do clear; bash \$0; sleep 30; done' to auto-refresh."

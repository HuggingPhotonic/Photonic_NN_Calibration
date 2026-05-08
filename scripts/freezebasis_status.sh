#!/bin/bash
# Local status for the 4 freeze-task-basis jobs (seeds 1,2 × dynamic,frozen).
# One-shot:   bash scripts/freezebasis_status.sh
# Live loop:  while true; do clear; bash scripts/freezebasis_status.sh; sleep 20; done
set -u
DYN=outputs/task_recovery_hybrid_dr_anchor46/gaingrid_1p0/adapt_probes_P500_sel-greedy/freezebasis_dynamic
FRZ=outputs/task_recovery_hybrid_dr_anchor46/gaingrid_1p0/adapt_probes_P500_sel-greedy/frozen_task_basis/freezebasis_frozen
LOG=logs/freezebasis_test

printf "=== freeze-task-basis (seeds 1,2 × dynamic,frozen) ===\n"
printf "running python procs: %d\n\n" "$(pgrep -f 'run.py.*freezebasis' | wc -l | tr -d ' ')"

printf "%-22s %-10s %-12s\n" "job" "windows" "log_tail"
printf "%-22s %-10s %-12s\n" "----------------------" "----------" "------------"
for spec in \
    "dyn_s1:$DYN/seed_001.json:$LOG/dynamic_s1.log" \
    "frz_s1:$FRZ/seed_001.json:$LOG/frozen_s1.log" \
    "dyn_s2:$DYN/seed_002.json:$LOG/dynamic_s2.log" \
    "frz_s2:$FRZ/seed_002.json:$LOG/frozen_s2.log"; do
  IFS=":" read -r name jp lp <<<"$spec"
  if [[ -f "$jp" ]]; then
    n=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(len(d) if isinstance(d,list) else 0)" "$jp" 2>/dev/null || echo "?")
  else
    n="-"
  fi
  if [[ -f "$lp" ]]; then
    tail_line=$(grep -E "(\[adapt-probes\]|seed=|Traceback|Error|wrote)" "$lp" 2>/dev/null | tail -1 | cut -c1-90)
  else
    tail_line="(no log)"
  fi
  printf "%-22s %-10s %s\n" "$name" "${n}/10" "$tail_line"
done

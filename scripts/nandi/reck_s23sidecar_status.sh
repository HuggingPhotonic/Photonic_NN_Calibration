#!/bin/bash
# Local status dashboard for the Reck §11.7 sidecar (30-task array on Nandi).
# Usage:  bash scripts/nandi/reck_s23sidecar_status.sh <JOBID>
#   or:   while true; do clear; bash $0 <JOBID>; sleep 30; done
set -u
JOBID="${1:-}"
if [[ -z "$JOBID" ]]; then echo "usage: $0 <JOBID>"; exit 2; fi
H=fengf1@nandi.campus.aston.ac.uk
SCRATCH="~/scratch/tr_reck_sidecar"
OUT="$SCRATCH/outputs/task_recovery_reck_s23sidecar"

printf "=== §11.7 sidecar (Reck) — jobid=%s ===\n" "$JOBID"
ssh "$H" "squeue -j $JOBID --format='%.10i %.3a %.12P %.20j %.2t %.10M %.6D %R' | head -20" 2>/dev/null
printf "\n-- completed seeds per cell --\n"
ssh "$H" "
  for p in fab weak noprior; do
    for c in w50_baseline adapt_probes_P500_sel-greedy/w50; do
      label=\$([[ \$c == w50_baseline ]] && echo baseline || echo composite)
      d=$OUT/\$p/gaingrid_1p0/\$c
      if [[ -d \$d ]]; then
        complete=0
        for f in \$d/seed_*.json; do
          [[ -f \$f ]] || continue
          n=\$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(len(d) if isinstance(d,list) else 0)' \"\$f\" 2>/dev/null || echo 0)
          (( n >= 50 )) && ((complete++)) || true
        done
        printf '  %-9s %-9s  %2d/5 complete\n' \$p \$label \$complete
      else
        printf '  %-9s %-9s  -/5  (not started)\n' \$p \$label
      fi
    done
  done
" 2>/dev/null
printf "\n-- recent log activity (last 5 modified) --\n"
ssh "$H" "ls -t $SCRATCH/logs/tr_reck_s23sidecar.${JOBID}_*.out 2>/dev/null | head -5 | while read f; do
  printf '%s\n' \"\$(basename \$f):\"
  tail -n 2 \"\$f\" | sed 's/^/    /'
done"

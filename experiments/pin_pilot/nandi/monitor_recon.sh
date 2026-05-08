#!/usr/bin/env bash
# One-shot status of the 4 PIN-RECON arrays on Nandi.
# Usage:
#   experiments/pin_pilot/nandi/monitor_recon.sh                # one shot
#   watch -n 30 experiments/pin_pilot/nandi/monitor_recon.sh    # live every 30s

ARRAY_INFO=(
  "29486:Fashion-4×4 :pin_fashion_recon_20260425_0226"
  "29595:Fashion-24×24:pin_recon_full_20260425_0341"
  "29596:MNIST-4×4   :pin_recon_full_20260425_0341"
  "29597:MNIST-24×24 :pin_recon_full_20260425_0341"
)

ssh -o ConnectTimeout=10 fengf1@nandi.campus.aston.ac.uk bash <<'REMOTE'
echo "[$(date '+%H:%M:%S')] === PIN-RECON ABLATION STATUS ==="
echo

# Per-array completion table.
# "started" = OK + RUN + FAIL (i.e. anything that has been allocated a node).
# Range entries like [8-14%8] are not in "started" until they launch.
printf '%-15s  %-10s  %-3s %-3s %-3s   %-7s  %s\n' \
       "Array" "JobID" "OK" "RUN" "FAIL" "started" "Last log"
echo "----------------------------------------------------------------------------"

for entry in 29904:Fashion-4x4:pin_recon_bugfix_20260425_2015 \
             29905:Fashion-24x24:pin_recon_bugfix_20260425_2015 \
             29906:MNIST-4x4:pin_recon_bugfix_20260425_2015 \
             29907:MNIST-24x24:pin_recon_bugfix_20260425_2015; do
  ID=$(echo "$entry" | cut -d: -f1)
  NAME=$(echo "$entry" | cut -d: -f2)
  RUN=$(echo "$entry" | cut -d: -f3)
  # `sacct -X` returns one line per allocation (no .batch / .extern phase rows).
  STATES=$(sacct -X -j "$ID" --format=State --noheader 2>/dev/null)
  C=$(echo "$STATES" | grep -c COMPLETED)
  R=$(echo "$STATES" | grep -c RUNNING)
  F=$(echo "$STATES" | grep -cE 'FAILED|TIMEOUT|CANCELLED|NODE_FAIL')
  STARTED=$((C + R + F))

  # Latest progress line from any of this job's log files.
  LOG_DIR="$HOME/scratch/$RUN/logs"
  if [[ -d "$LOG_DIR" ]]; then
    LATEST=$(ls -t "$LOG_DIR"/*${ID}*.out 2>/dev/null | head -1)
    if [[ -n "$LATEST" ]]; then
      LINE=$(tail -1 "$LATEST" 2>/dev/null | sed 's/^.*seed=[0-9]\+ //;s/  */ /g' | cut -c1-60)
    else
      LINE=""
    fi
  else
    LINE="(no $LOG_DIR)"
  fi

  printf '%-15s  %-10s  %3s %3s %3s   %3s/15   %s\n' \
         "$NAME" "$ID" "$C" "$R" "$F" "$STARTED" "$LINE"
done

echo
echo "=== currently RUNNING tasks (mine only) ==="
squeue -u fengf1 -t RUNNING -o '%.10i %.20j %.10M %.6D %R' 2>&1 \
  | grep -E 'pin_(recon|fashion)' \
  | head -20

REMOTE

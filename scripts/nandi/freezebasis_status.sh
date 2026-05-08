#!/bin/bash
# Local dashboard for the Nandi freezebasis_array submission.
# One-shot:   bash scripts/nandi/freezebasis_status.sh [JOBID]
# Live loop:  while true; do clear; bash scripts/nandi/freezebasis_status.sh [JOBID]; sleep 30; done
#
# Prints queue state, per-seed progress, and recent log tails for the
# 4 arms × 5 seeds = 20 tasks in the frozen-task-basis experiment.
set -u

JOBID="${1:-}"

NANDI="fengf1@nandi.campus.aston.ac.uk"
REMOTE_DIR="~/scratch/tr_freezebasis"

ssh -o BatchMode=yes -o ConnectTimeout=5 "$NANDI" "bash -s" <<REMOTE
set -u
cd ${REMOTE_DIR} 2>/dev/null || { echo "remote dir missing: ${REMOTE_DIR}"; exit 1; }

echo "=== SLURM queue (me) ==="
if [ -n "${JOBID}" ]; then
  squeue -j ${JOBID} --me 2>/dev/null | head -30
else
  squeue --me 2>/dev/null | head -30
fi
echo ""

echo "=== Per-seed progress (0-19) ==="
printf "%-4s %-12s %-10s %-10s %-12s %s\n" "ARR" "ARM" "SEED" "WINDOWS" "STATE" "TAIL"
printf "%-4s %-12s %-10s %-10s %-12s %s\n" "----" "------------" "----------" "----------" "------------" "--------------"

ARM_NAMES=("clem_adapt_frz" "clem_adapt_dyn" "clem_comp_frz" "reck_adapt_frz")

for ARR in \$(seq 0 19); do
  ARM_ID=\$(( ARR / 5 ))
  SEED=\$(( ARR % 5 ))
  ARM_NAME="\${ARM_NAMES[\$ARM_ID]}"

  case \$ARM_ID in
    0) OUT=outputs/task_recovery_s23sidecar/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/frozen_task_basis/w50 ;;
    1) OUT=outputs/task_recovery_s23sidecar/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50 ;;
    2) OUT=outputs/task_recovery_s23sidecar/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/frozen_task_basis/w50 ;;
    3) OUT=outputs/task_recovery_reck_s23sidecar/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/frozen_task_basis/w50 ;;
  esac
  JFILE="\$OUT/seed_\$(printf '%03d' \$SEED).json"

  if [ -f "\$JFILE" ]; then
    N=\$(python3 -c "import json,sys; d=json.load(open('\$JFILE')); print(len(d) if isinstance(d,list) else 0)" 2>/dev/null || echo "?")
  else
    N="-"
  fi

  # Find most-recent log for this ARR in logs/
  LOG=\$(ls -t logs/tr_freezebasis.*_\${ARR}.out 2>/dev/null | head -1)
  if [ -n "\$LOG" ]; then
    if grep -q "^\[task \$ARR\] done" "\$LOG" 2>/dev/null; then
      STATE="DONE"
    elif grep -q "Traceback\|Error" "\$LOG" 2>/dev/null; then
      STATE="ERROR"
    elif [ -s "\$LOG" ]; then
      STATE="RUN"
    else
      STATE="PEND"
    fi
    TAIL=\$(grep -E "(\[adapt-probes\]|window|seed=|Traceback|Error|wrote|\[task)" "\$LOG" 2>/dev/null | tail -1 | cut -c1-70)
  else
    STATE="QUEUE"
    TAIL=""
  fi

  printf "%-4s %-12s %-10s %-10s %-12s %s\n" "\$ARR" "\$ARM_NAME" "\$SEED" "\${N}/50" "\$STATE" "\$TAIL"
done
REMOTE

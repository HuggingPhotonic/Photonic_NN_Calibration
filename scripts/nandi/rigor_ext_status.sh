#!/bin/bash
# Local dashboard for the Nandi rigor_extension_array submission (§2.3).
# One-shot:   bash scripts/nandi/rigor_ext_status.sh [JOBID]
# Live loop:  while true; do clear; bash scripts/nandi/rigor_ext_status.sh [JOBID]; sleep 30; done
#
# 20-task layout:
#   ARR 0-6   scaleup_fab      FAB × seeds 5..11 × g=1.0  (gaingrid_1p0)
#   ARR 7-13  scaleup_noprior  NO_PRIOR × seeds 5..11 × g=1.0
#   ARR 14-16 robust_g05       FAB × seeds 0..2  × g=0.5  (gaingrid_0p5)
#   ARR 17-19 robust_g15       FAB × seeds 0..2  × g=1.5  (gaingrid_1p5)
set -u

JOBID="${1:-}"

NANDI="fengf1@nandi.campus.aston.ac.uk"
REMOTE_DIR="~/scratch/tr_rigor_ext"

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

echo "=== Per-task progress (ARR 0-19) ==="
printf "%-4s %-16s %-6s %-6s %-6s %-9s %-6s %s\n" "ARR" "BLOCK" "PRIOR" "SEED" "GAIN" "WINDOWS" "STATE" "TAIL"
printf "%-4s %-16s %-6s %-6s %-6s %-9s %-6s %s\n" "----" "----------------" "------" "------" "------" "---------" "------" "----------------"

for ARR in \$(seq 0 19); do
  if [ \$ARR -lt 7 ]; then
    BLOCK=scaleup_fab;     PRIOR=fab;     SEED=\$(( ARR + 5 ));     GAIN=1.0; TAG=1p0
  elif [ \$ARR -lt 14 ]; then
    BLOCK=scaleup_noprior; PRIOR=noprior; SEED=\$(( ARR - 7 + 5 )); GAIN=1.0; TAG=1p0
  elif [ \$ARR -lt 17 ]; then
    BLOCK=robust_g05;      PRIOR=fab;     SEED=\$(( ARR - 14 ));    GAIN=0.5; TAG=0p5
  else
    BLOCK=robust_g15;      PRIOR=fab;     SEED=\$(( ARR - 17 ));    GAIN=1.5; TAG=1p5
  fi

  OUT=outputs/task_recovery_s23sidecar/\$PRIOR/gaingrid_\$TAG/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50
  JFILE="\$OUT/seed_\$(printf '%03d' \$SEED).json"

  if [ -f "\$JFILE" ]; then
    N=\$(python3 -c "import json,sys; d=json.load(open('\$JFILE')); print(len(d) if isinstance(d,list) else 0)" 2>/dev/null || echo "?")
  else
    N="-"
  fi

  LOG=\$(ls -t logs/tr_rigor_ext.*_\${ARR}.out 2>/dev/null | head -1)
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
    TAIL=\$(grep -E "(\[adapt-probes\]|window|seed=|Traceback|Error|wrote|\[task)" "\$LOG" 2>/dev/null | tail -1 | cut -c1-68)
  else
    STATE="QUEUE"
    TAIL=""
  fi

  printf "%-4s %-16s %-6s %-6s %-6s %-9s %-6s %s\n" "\$ARR" "\$BLOCK" "\$PRIOR" "\$SEED" "\$GAIN" "\${N}/50" "\$STATE" "\$TAIL"
done

echo ""
echo "=== Cell summary (completed / total) ==="
for KEY in "scaleup_fab:fab:gaingrid_1p0:7" "scaleup_noprior:noprior:gaingrid_1p0:7" "robust_g05:fab:gaingrid_0p5:3" "robust_g15:fab:gaingrid_1p5:3"; do
  IFS=: read -r BLOCK PRIOR GTAG EXP <<< "\$KEY"
  D=outputs/task_recovery_s23sidecar/\$PRIOR/\$GTAG/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50
  DONE=0
  if [ -d "\$D" ]; then
    for f in \$D/seed_*.json; do
      [ -f "\$f" ] || continue
      L=\$(python3 -c "import json,sys; d=json.load(open('\$f')); print(len(d) if isinstance(d,list) else 0)" 2>/dev/null || echo 0)
      if [ "\$L" -ge 50 ] 2>/dev/null; then DONE=\$((DONE + 1)); fi
    done
  fi
  printf "  %-16s  %s/%s complete\n" "\$BLOCK" "\$DONE" "\$EXP"
done
REMOTE

#!/bin/bash
# Local dashboard for the Fashion-MNIST §2.3 reconstruction ablation
# array on Nandi. Mirror of fashion_ablation_status.sh but with
# reconstruction output paths.
#
# One-shot:   bash scripts/nandi/fashion_recon_ablation_status.sh [JOBID]
# Live loop:
#   while true; do clear; bash scripts/nandi/fashion_recon_ablation_status.sh [JOBID]; sleep 30; done
#
# Layout (identical to classification ablation):
#   ARR  0-11  Clem FAB      seeds 0..11
#   ARR 12-23  Clem NO_PRIOR seeds 0..11
#   ARR 24-35  Reck FAB      seeds 0..11
#   ARR 36-47  Reck NO_PRIOR seeds 0..11
set -u

JOBID="${1:-}"

NANDI="fengf1@nandi.campus.aston.ac.uk"
REMOTE_DIR="~/scratch/tr_fashion_recon"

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

echo "=== Per-task progress (ARR 0-47) ==="
printf "%-4s %-6s %-8s %-6s %-9s %-6s %s\n" "ARR" "ARCH" "PRIOR" "SEED" "WINDOWS" "STATE" "TAIL"
printf "%-4s %-6s %-8s %-6s %-9s %-6s %s\n" "----" "------" "--------" "------" "---------" "------" "----------------"

for ARR in \$(seq 0 47); do
  if [ \$ARR -lt 12 ]; then
    ARCH=clem; PRIOR=fab;     SEED=\$ARR
    SUB=outputs/task_recovery_s23sidecar_fashion_recon/\$PRIOR/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50
  elif [ \$ARR -lt 24 ]; then
    ARCH=clem; PRIOR=noprior; SEED=\$(( ARR - 12 ))
    SUB=outputs/task_recovery_s23sidecar_fashion_recon/\$PRIOR/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50
  elif [ \$ARR -lt 36 ]; then
    ARCH=reck; PRIOR=fab;     SEED=\$(( ARR - 24 ))
    SUB=outputs/task_recovery_reck_s23sidecar_fashion_recon/\$PRIOR/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50
  else
    ARCH=reck; PRIOR=noprior; SEED=\$(( ARR - 36 ))
    SUB=outputs/task_recovery_reck_s23sidecar_fashion_recon/\$PRIOR/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50
  fi
  JFILE="\$SUB/seed_\$(printf '%03d' \$SEED).json"

  if [ -f "\$JFILE" ]; then
    N=\$(python3 -c "import json,sys; d=json.load(open('\$JFILE')); print(len(d) if isinstance(d,list) else 0)" 2>/dev/null || echo "?")
  else
    N="-"
  fi

  LOG=\$(ls -t logs/tr_fashion_recon.*_\${ARR}.out 2>/dev/null | head -1)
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
    TAIL=\$(grep -E "(\[adapt-probes\]|window|seed=|Traceback|Error|wrote|\[task|rewrote)" "\$LOG" 2>/dev/null | tail -1 | cut -c1-66)
  else
    STATE="QUEUE"
    TAIL=""
  fi

  printf "%-4s %-6s %-8s %-6s %-9s %-6s %s\n" "\$ARR" "\$ARCH" "\$PRIOR" "\$SEED" "\${N}/50" "\$STATE" "\$TAIL"
done

echo ""
echo "=== Cell summary (>=50 records / 12 expected) ==="
for KEY in \
  "clem:fab:outputs/task_recovery_s23sidecar_fashion_recon/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "clem:noprior:outputs/task_recovery_s23sidecar_fashion_recon/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "reck:fab:outputs/task_recovery_reck_s23sidecar_fashion_recon/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50" \
  "reck:noprior:outputs/task_recovery_reck_s23sidecar_fashion_recon/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"; do
  IFS=: read -r A P D <<< "\$KEY"
  DONE=0
  if [ -d "\$D" ]; then
    for f in \$D/seed_*.json; do
      [ -f "\$f" ] || continue
      L=\$(python3 -c "import json,sys; d=json.load(open('\$f')); print(len(d) if isinstance(d,list) else 0)" 2>/dev/null || echo 0)
      if [ "\$L" -ge 50 ] 2>/dev/null; then DONE=\$((DONE + 1)); fi
    done
  fi
  printf "  %-5s %-8s  %s/12 complete\n" "\$A" "\$P" "\$DONE"
done
REMOTE

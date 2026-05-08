#!/usr/bin/env bash
# rigor_ext_post.sh — auto-pipeline invoked when Nandi job 28550 reaches 20/20.
# Run from repo root.  Emits one line per stage so the Monitor can relay it.
#
# Stages:
#   1. rsync 4 remote cells back into outputs/task_recovery_s23sidecar_remote/
#   2. sanity-check merged counts (FAB g=1.0 should show 12 seeds, NO_PRIOR g=1.0 should show 12, g=0.5/1.5 should show 3 each)
#   3. re-run /tmp/prior_method_matrix_v2.py with n=12 → refresh fig1_prior_ablation_with_uncal.png
#   4. run experiments/figures/gain_robustness.py → new supplementary figure
set -u
set -o pipefail

# Ensure a sane PATH when invoked from a stripped-env shell (e.g. Monitor).
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin:${PATH:-}"

REMOTE=fengf1@nandi.campus.aston.ac.uk
REMOTE_ROOT="scratch/tr_rigor_ext/outputs/task_recovery_s23sidecar"
LOCAL_ROOT="outputs/task_recovery_s23sidecar_remote"
REPO=/Users/fans/code/.claude/worktrees/clean-methodology

cd "$REPO" || { echo "post: cd repo failed"; exit 1; }

echo "post:01 rsync start"
for CELL in \
  "fab/gaingrid_1p0" \
  "noprior/gaingrid_1p0" \
  "fab/gaingrid_0p5" \
  "fab/gaingrid_1p5"; do
  SUB="$CELL/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
  mkdir -p "$LOCAL_ROOT/$SUB"
  if rsync -azq \
       "$REMOTE:$REMOTE_ROOT/$SUB/" "$LOCAL_ROOT/$SUB/" 2>/tmp/rsync.err; then
    N=$(ls -1 "$LOCAL_ROOT/$SUB"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
    echo "post:01 rsync $CELL ok  local_seeds=$N"
  else
    echo "post:01 rsync $CELL FAILED"
  fi
done

# Count check per cell
echo "post:02 sanity-check"
for CELL in \
  "fab/gaingrid_1p0:12" \
  "noprior/gaingrid_1p0:12" \
  "fab/gaingrid_0p5:3" \
  "fab/gaingrid_1p5:3"; do
  IFS=: read -r RELPATH EXP <<< "$CELL"
  D="$LOCAL_ROOT/$RELPATH/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
  N=$(ls -1 "$D"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
  echo "post:02 $RELPATH  $N/$EXP seeds"
done

# n=12 paired stats — regenerates fig1_prior_ablation_with_uncal.png
echo "post:03 rerun prior_method_matrix_v2.py"
if [ -f /tmp/prior_method_matrix_v2.py ]; then
  python3 /tmp/prior_method_matrix_v2.py > /tmp/post_prior_matrix.log 2>&1 \
    && echo "post:03 prior_method_matrix ok -> /tmp/post_prior_matrix.log" \
    || echo "post:03 prior_method_matrix FAILED (see /tmp/post_prior_matrix.log)"
else
  echo "post:03 /tmp/prior_method_matrix_v2.py MISSING — skipped"
fi

echo "post:04 gain_robustness figure"
GAINSCRIPT=experiments/figures/gain_robustness.py
if [ -f "$GAINSCRIPT" ]; then
  python3 "$GAINSCRIPT" > /tmp/post_gain_robustness.log 2>&1 \
    && echo "post:04 gain_robustness ok -> experiments/figures/gain_robustness.png" \
    || echo "post:04 gain_robustness FAILED (see /tmp/post_gain_robustness.log)"
else
  echo "post:04 $GAINSCRIPT MISSING — skipped"
fi

echo "post:DONE"

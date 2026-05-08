#!/usr/bin/env bash
# fashion_ablation_post.sh — auto-pipeline invoked when the Fashion-MNIST
# §2.3 ablation array reaches 48/48.
# Run from repo root. Emits one line per stage so the Monitor can relay it.
#
# Stages:
#   1. rsync 4 remote cells back into outputs/<arch>_s23sidecar_fashion_remote/
#   2. sanity-check merged counts (expect 12 seeds per cell)
#   3. run fashion MNIST-vs-FashionMNIST paired stats (Clem composite, Reck)
#   4. produce comparison figure Fashion-MNIST vs MNIST lift
set -u
set -o pipefail

# Keep PATH sane under Monitor (stripped env).
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin:${PATH:-}"

REMOTE=fengf1@nandi.campus.aston.ac.uk
REMOTE_ROOT=scratch/tr_fashion_abl/outputs
REPO=/Users/fans/code/.claude/worktrees/clean-methodology

cd "$REPO" || { echo "post: cd repo failed"; exit 1; }

echo "post:01 rsync start"
for SPEC in \
  "clem:fab:task_recovery_s23sidecar_fashion/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "clem:noprior:task_recovery_s23sidecar_fashion/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "reck:fab:task_recovery_reck_s23sidecar_fashion/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50" \
  "reck:noprior:task_recovery_reck_s23sidecar_fashion/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"; do
  IFS=: read -r A P SUB <<< "$SPEC"
  # Local root differs per arch (matches MNIST pipeline convention).
  if [ "$A" = "clem" ]; then
    LOCAL="outputs/task_recovery_s23sidecar_fashion_remote/$P/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50"
  else
    LOCAL="outputs/task_recovery_reck_s23sidecar_fashion_remote/$P/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
  fi
  mkdir -p "$LOCAL"
  if rsync -azq "$REMOTE:$REMOTE_ROOT/$SUB/" "$LOCAL/" 2>/tmp/rsync.err; then
    N=$(ls -1 "$LOCAL"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
    echo "post:01 rsync $A/$P ok  local_seeds=$N"
  else
    echo "post:01 rsync $A/$P FAILED (see /tmp/rsync.err)"
  fi
done

# Count check per cell
echo "post:02 sanity-check"
for SPEC in \
  "clem/fab:outputs/task_recovery_s23sidecar_fashion_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "clem/noprior:outputs/task_recovery_s23sidecar_fashion_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "reck/fab:outputs/task_recovery_reck_s23sidecar_fashion_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50" \
  "reck/noprior:outputs/task_recovery_reck_s23sidecar_fashion_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"; do
  IFS=: read -r TAG D <<< "$SPEC"
  N=$(ls -1 "$D"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
  echo "post:02 $TAG  $N/12 seeds"
done

# Paired stats + Fashion-vs-MNIST comparison figure
echo "post:03 rerun fashion_vs_mnist stats"
if [ -f experiments/figures/fashion_vs_mnist_paired.py ]; then
  python3 experiments/figures/fashion_vs_mnist_paired.py > /tmp/post_fashion_stats.log 2>&1 \
    && echo "post:03 fashion_vs_mnist ok -> /tmp/post_fashion_stats.log" \
    || echo "post:03 fashion_vs_mnist FAILED (see /tmp/post_fashion_stats.log)"
else
  echo "post:03 experiments/figures/fashion_vs_mnist_paired.py MISSING — skipped"
fi

echo "post:DONE"

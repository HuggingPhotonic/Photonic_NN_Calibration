#!/usr/bin/env bash
# reck_mnist_class_post.sh — auto-pipeline invoked when the Reck MNIST
# classification 3-arm ablation array hits 36/36.
#
# Stages:
#   1. rsync 3 cells back into outputs/task_recovery_reck_s23sidecar_mnist_remote/{fab,weak,noprior}
#   2. sanity-check seed counts (12 expected per arm)
#   3. paired 3-arm stats (FAB vs WEAK vs NPR @ w=50, terminal acc_cal)
#   4. re-render unified figures
set -u
set -o pipefail

export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin:${PATH:-}"

REMOTE=fengf1@nandi.campus.aston.ac.uk
REMOTE_ROOT=scratch/tr_reck_mnist_class/outputs
REPO=/Users/fans/code/.claude/worktrees/clean-methodology

cd "$REPO" || { echo "post: cd repo failed"; exit 1; }

echo "post:01 rsync start"
for ARM in fab weak noprior; do
  SUB="task_recovery_reck_s23sidecar_mnist/$ARM/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
  LOCAL="outputs/task_recovery_reck_s23sidecar_mnist_remote/$ARM/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
  mkdir -p "$LOCAL"
  if rsync -azq "$REMOTE:$REMOTE_ROOT/$SUB/" "$LOCAL/" 2>/tmp/rsync.err; then
    N=$(ls -1 "$LOCAL"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
    echo "post:01 rsync $ARM ok  local_seeds=$N"
  else
    echo "post:01 rsync $ARM FAILED (see /tmp/rsync.err)"
  fi
done

echo "post:02 sanity-check"
for ARM in fab weak noprior; do
  D="outputs/task_recovery_reck_s23sidecar_mnist_remote/$ARM/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"
  N=$(ls -1 "$D"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
  echo "post:02 $ARM  $N/12 seeds"
done

echo "post:03 3-arm paired stats"
python3 - <<'PY' > /tmp/post_reck_mnist_class_stats.log 2>&1
import json, math
from pathlib import Path
import numpy as np

CELLS = {
    "fab":     "outputs/task_recovery_reck_s23sidecar_mnist_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    "weak":    "outputs/task_recovery_reck_s23sidecar_mnist_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
    "noprior": "outputs/task_recovery_reck_s23sidecar_mnist_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
}

def load_terminal(path):
    out = {}
    for f in sorted(Path(path).glob("seed_*.json")):
        try:
            d = json.loads(f.read_text())
            if isinstance(d, list) and len(d) >= 49 and "acc_cal" in d[-1]:
                out[int(f.stem.split("_")[-1])] = float(d[-1]["acc_cal"])
        except Exception:
            pass
    return out

arms = {a: load_terminal(p) for a, p in CELLS.items()}
for a, vals in arms.items():
    print(f"  {a:>8}  n={len(vals)}")

common = sorted(set(arms["fab"]) & set(arms["weak"]) & set(arms["noprior"]))
if common:
    fab = np.array([arms["fab"][s]     for s in common])
    wk  = np.array([arms["weak"][s]    for s in common])
    npr = np.array([arms["noprior"][s] for s in common])
    def _ci(a, b):
        d = a - b
        m = d.mean()
        ci = 1.96 * d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
        return m, ci
    d_fw, c_fw = _ci(fab, wk); d_fn, c_fn = _ci(fab, npr); d_wn, c_wn = _ci(wk, npr)
    print(f"\n=== Reck MNIST class paired @ w=50  (acc_cal) ===")
    print(f"  paired (n={len(common)}): "
          f"FAB-WEAK = {d_fw:+.3f} ± {c_fw:.3f}  "
          f"FAB-NPR = {d_fn:+.3f} ± {c_fn:.3f}  "
          f"WEAK-NPR = {d_wn:+.3f} ± {c_wn:.3f}")
    print(f"  means : FAB={fab.mean():.3f}  WEAK={wk.mean():.3f}  NPR={npr.mean():.3f}")
PY
[ -f /tmp/post_reck_mnist_class_stats.log ] && cat /tmp/post_reck_mnist_class_stats.log
echo "post:03 3-arm stats ok -> /tmp/post_reck_mnist_class_stats.log"

echo "post:04 re-render unified §2.3 figures"
if [ -f experiments/figures/section23_unified_recovery.py ]; then
  python3 experiments/figures/section23_unified_recovery.py > /tmp/post_reck_mnist_class_fig.log 2>&1 \
    && echo "post:04 figures ok" \
    || echo "post:04 figures FAILED (see /tmp/post_reck_mnist_class_fig.log)"
else
  echo "post:04 section23_unified_recovery.py missing — skipped"
fi

echo "post:DONE"

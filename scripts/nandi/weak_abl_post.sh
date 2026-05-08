#!/usr/bin/env bash
# weak_abl_post.sh — auto-pipeline invoked when the weak-prior 6-cell
# ablation array hits 72/72.
#
# Run from repo root. Stages:
#   1. rsync 6 cells back into outputs/<arch>_s23sidecar_<dataset><_recon?>_remote/weak/
#   2. sanity-check seed counts
#   3. paired stats (FAB - WEAK - NO_PRIOR @ w=50)
#   4. re-render unified figures (section23_unified_recovery_*.png)
set -u
set -o pipefail

export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin:${PATH:-}"

REMOTE=fengf1@nandi.campus.aston.ac.uk
REMOTE_ROOT=scratch/tr_weak_abl/outputs
REPO=/Users/fans/code/.claude/worktrees/clean-methodology

cd "$REPO" || { echo "post: cd repo failed"; exit 1; }

echo "post:01 rsync start"
for SPEC in \
  "clem_class_fashion:task_recovery_s23sidecar_fashion/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50:outputs/task_recovery_s23sidecar_fashion_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "clem_recon_fashion:task_recovery_s23sidecar_fashion_recon/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50:outputs/task_recovery_s23sidecar_fashion_recon_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "clem_recon_mnist:task_recovery_s23sidecar_mnist_recon/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50:outputs/task_recovery_s23sidecar_mnist_recon_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "reck_class_fashion:task_recovery_reck_s23sidecar_fashion/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50:outputs/task_recovery_reck_s23sidecar_fashion_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50" \
  "reck_recon_fashion:task_recovery_reck_s23sidecar_fashion_recon/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50:outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50" \
  "reck_recon_mnist:task_recovery_reck_s23sidecar_mnist_recon/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50:outputs/task_recovery_reck_s23sidecar_mnist_recon_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"; do
  IFS=: read -r TAG SUB LOCAL <<< "$SPEC"
  mkdir -p "$LOCAL"
  if rsync -azq "$REMOTE:$REMOTE_ROOT/$SUB/" "$LOCAL/" 2>/tmp/rsync.err; then
    N=$(ls -1 "$LOCAL"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
    echo "post:01 rsync $TAG ok  local_seeds=$N"
  else
    echo "post:01 rsync $TAG FAILED (see /tmp/rsync.err)"
  fi
done

echo "post:02 sanity-check"
for SPEC in \
  "clem_class_fashion:outputs/task_recovery_s23sidecar_fashion_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "clem_recon_fashion:outputs/task_recovery_s23sidecar_fashion_recon_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "clem_recon_mnist:outputs/task_recovery_s23sidecar_mnist_recon_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50" \
  "reck_class_fashion:outputs/task_recovery_reck_s23sidecar_fashion_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50" \
  "reck_recon_fashion:outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50" \
  "reck_recon_mnist:outputs/task_recovery_reck_s23sidecar_mnist_recon_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50"; do
  IFS=: read -r TAG D <<< "$SPEC"
  N=$(ls -1 "$D"/seed_*.json 2>/dev/null | wc -l | tr -d ' ')
  echo "post:02 $TAG  $N/12 seeds"
done

# Paired 3-arm stats (FAB / WEAK / NO_PRIOR @ w=50).
echo "post:03 3-arm paired stats"
python3 - <<'PY' > /tmp/post_weak_abl_stats.log 2>&1
import json, math
from pathlib import Path
import numpy as np

CELLS = {
    "clem_class_fashion": {
        "fab":  "outputs/task_recovery_s23sidecar_fashion_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "weak": "outputs/task_recovery_s23sidecar_fashion_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "npr":  "outputs/task_recovery_s23sidecar_fashion_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "metric": "acc_cal",
    },
    "clem_recon_fashion": {
        "fab":  "outputs/task_recovery_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "weak": "outputs/task_recovery_s23sidecar_fashion_recon_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "npr":  "outputs/task_recovery_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "metric": "psnr_cal",
    },
    "clem_recon_mnist": {
        "fab":  "outputs/task_recovery_s23sidecar_mnist_recon_remote/fab/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "weak": "outputs/task_recovery_s23sidecar_mnist_recon_remote/weak/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "npr":  "outputs/task_recovery_s23sidecar_mnist_recon_remote/noprior/gaingrid_1p0/vifamily_blockdiag/adapt_probes_P500_sel-greedy/w50",
        "metric": "psnr_cal",
    },
    "reck_class_fashion": {
        "fab":  "outputs/task_recovery_reck_s23sidecar_fashion_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "weak": "outputs/task_recovery_reck_s23sidecar_fashion_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "npr":  "outputs/task_recovery_reck_s23sidecar_fashion_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "metric": "acc_cal",
    },
    "reck_recon_fashion": {
        "fab":  "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "weak": "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "npr":  "outputs/task_recovery_reck_s23sidecar_fashion_recon_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "metric": "psnr_cal",
    },
    "reck_recon_mnist": {
        "fab":  "outputs/task_recovery_reck_s23sidecar_mnist_recon_remote/fab/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "weak": "outputs/task_recovery_reck_s23sidecar_mnist_recon_remote/weak/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "npr":  "outputs/task_recovery_reck_s23sidecar_mnist_recon_remote/noprior/gaingrid_1p0/adapt_probes_P500_sel-greedy/w50",
        "metric": "psnr_cal",
    },
}

def load_terminal(path, key):
    out = {}
    for f in sorted(Path(path).glob("seed_*.json")):
        try:
            d = json.loads(f.read_text())
            if isinstance(d, list) and len(d) >= 49 and key in d[-1]:
                out[int(f.stem.split("_")[-1])] = float(d[-1][key])
        except Exception:
            pass
    return out

for name, spec in CELLS.items():
    print(f"\n=== {name}  metric={spec['metric']} ===")
    arms = {arm: load_terminal(spec[arm], spec['metric']) for arm in ("fab","weak","npr")}
    for arm, vals in arms.items():
        print(f"  {arm:>5}  n={len(vals)}")
    common = sorted(set(arms["fab"]) & set(arms["weak"]) & set(arms["npr"]))
    if not common:
        print("  no common seeds across all 3 arms"); continue
    fab = np.array([arms["fab"][s] for s in common])
    wk  = np.array([arms["weak"][s] for s in common])
    npr = np.array([arms["npr"][s]  for s in common])
    def _ci(a,b):
        d = a - b
        m = d.mean()
        ci = 1.96 * d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
        return m, ci
    d_fw, c_fw = _ci(fab, wk)
    d_fn, c_fn = _ci(fab, npr)
    d_wn, c_wn = _ci(wk, npr)
    print(f"  paired (n={len(common)}): "
          f"FAB-WEAK = {d_fw:+.3f} ± {c_fw:.3f}  "
          f"FAB-NPR = {d_fn:+.3f} ± {c_fn:.3f}  "
          f"WEAK-NPR = {d_wn:+.3f} ± {c_wn:.3f}")
    print(f"  means : FAB={fab.mean():.3f}  WEAK={wk.mean():.3f}  NPR={npr.mean():.3f}")
PY
[ -f /tmp/post_weak_abl_stats.log ] && cat /tmp/post_weak_abl_stats.log
echo "post:03 3-arm stats ok -> /tmp/post_weak_abl_stats.log"

# Re-render unified figures (now with weak data filled in everywhere).
echo "post:04 re-render unified §2.3 figures"
if [ -f experiments/figures/section23_unified_recovery.py ]; then
  python3 experiments/figures/section23_unified_recovery.py > /tmp/post_weak_abl_fig.log 2>&1 \
    && echo "post:04 figures ok" \
    || echo "post:04 figures FAILED (see /tmp/post_weak_abl_fig.log)"
else
  echo "post:04 section23_unified_recovery.py missing — skipped"
fi

echo "post:DONE"
